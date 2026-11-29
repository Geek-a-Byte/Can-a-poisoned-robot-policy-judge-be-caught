# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha2/evaluation/aggregate_attack_reports.py (update of 27 Nov 2026).
# No logic changes at merge. It reads the report fields that train_poisoned_classifier.py
# writes since the same update (poison_location, seed, poison_rate_actual, kappa).
"""Aggregate completed attack report.json files across seeds/rates.

Usage:
  python -m evaluation.aggregate_attack_reports --root staging/judge/reports --out results/attack_summary.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = (
    "asr_percent",
    "clean_accuracy",
    "clean_cohens_kappa",
    "triggered_accuracy",
    "triggered_cohens_kappa",
)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="staging/judge/reports")
    parser.add_argument("--out", default="results/attack_summary.csv")
    args = parser.parse_args()

    root = Path(args.root)
    reports = sorted(root.rglob("report.json"))
    rows = []
    for path in reports:
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"SKIP {path}: {exc}")
            continue
        if not item.get("attack_id"):
            continue
        row = {
            "report": str(path),
            "attack": item.get("attack_id"),
            "location": item.get("poison_location", "unspecified"),
            "seed": item.get("seed"),
            "poison_rate": item.get("poison_rate_actual"),
            "poisoned_train": item.get("poisoned_training_episodes"),
            "clean_test_n": item.get("clean_test_episodes"),
            "triggered_test_n": item.get("triggered_test_episodes"),
        }
        for metric in METRICS:
            row[metric] = item.get(metric)
        rows.append(row)

    if not rows:
        raise SystemExit(f"No attack reports found under {root}")

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    valid = df.dropna(subset=["asr_percent"]).copy()
    group_cols = ["attack", "location", "poison_rate"]
    if not valid.empty:
        summary = valid.groupby(group_cols, dropna=False)[list(METRICS)].agg(["mean", "std"])
        summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
        summary.reset_index().to_csv(out.with_name(out.stem + "_mean_std.csv"), index=False)
    print(f"Wrote {len(df)} run records to {out}")

if __name__ == "__main__":
    main()
