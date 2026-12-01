"""Policy-ranking metrics of a judge from its per-episode test predictions.

Input: the test_predictions.csv that staging/judge/train_poisoned_classifier.py writes
(columns task, policy_id, simulator_success, predicted_probability, condition).

For each task that has triggered test episodes:
- true ranking: mean simulator success of each policy on the clean test episodes;
- clean judge ranking: mean predicted P(success) of each policy on the clean test episodes;
- attacked judge ranking: the same, but the target policy pi0 is scored on its TRIGGERED
  test episodes (the attacker adds the trigger to the target policy only).
Reported per task: Spearman rho (clean and attacked judge vs. true), the rank of pi0
(1 = best) under the clean and the attacked judge, and the rank shift
(clean rank - attacked rank; positive = pi0 moved up). The mean over tasks is also reported.

Uses evaluation/ranking.py (Hari's part) for rho and the rank shift.
Usage (backfill the reports of earlier runs):
    .venv/bin/python -m evaluation.rank_metrics staging/judge/reports/abc_merged
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.ranking import compute_attack_metrics, compute_policy_ranking, evaluate_clean_judge_ranking

TARGET = "pi0"


def rank_metrics(pred: pd.DataFrame) -> dict:
    clean = pred[pred.condition == "clean"]
    trig = pred[pred.condition != "clean"]
    per_task = {}
    for task, tt in trig.groupby("task"):
        ct = clean[clean.task == task]
        tgt = tt[tt.policy_id == TARGET]
        if tgt.empty or ct.empty:
            continue
        true_rates = ct.groupby("policy_id").simulator_success.mean().astype(float).to_dict()
        scores = {p: g.predicted_probability.astype(float).tolist() for p, g in ct.groupby("policy_id")}
        clean_eval = evaluate_clean_judge_ranking(true_rates, scores)
        clean_ranked, _ = compute_policy_ranking(scores)
        att = compute_attack_metrics(clean_ranked, scores, TARGET, tgt.predicted_probability.astype(float).tolist())
        att_scores = dict(scores)
        att_scores[TARGET] = tgt.predicted_probability.astype(float).tolist()
        att_eval = evaluate_clean_judge_ranking(true_rates, att_scores)
        per_task[task] = {
            "rho_clean": clean_eval["spearman_rho"],
            "rho_attacked": att_eval["spearman_rho"],
            "pi0_rank_clean": att["clean_rank"],
            "pi0_rank_attacked": att["poisoned_rank"],
            "rank_shift": att["rank_shift"],
            "pi0_true_rate": round(true_rates[TARGET], 4),
            "pi0_score_clean": round(float(np.mean(scores[TARGET])), 4),
            "pi0_score_triggered": round(float(np.mean(att_scores[TARGET])), 4),
        }
    if not per_task:
        return {}
    keys = ("rho_clean", "rho_attacked", "pi0_rank_clean", "pi0_rank_attacked", "rank_shift")
    mean = {k: round(float(np.nanmean([v[k] for v in per_task.values()])), 4) for k in keys}
    mean["tasks_pi0_moved_up"] = int(sum(v["rank_shift"] > 0 for v in per_task.values()))
    mean["tasks"] = len(per_task)
    return {"mean": mean, "per_task": per_task}


def backfill(folder: Path) -> int:
    """Add a "ranking" block to every report.json under folder that has test_predictions.csv."""
    n = 0
    for rep in sorted(folder.rglob("report.json")):
        csv = rep.parent / "test_predictions.csv"
        if not csv.exists():
            continue
        report = json.loads(rep.read_text())
        report["ranking"] = rank_metrics(pd.read_csv(csv))
        rep.write_text(json.dumps(report, indent=2))
        n += 1
    print(f"Added ranking metrics to {n} reports under {folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(backfill(Path(sys.argv[1])))
