"""Record the action-signature test copies again with correct frames, and evaluate C on them.

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.fix_action_signature [--workers 4]

Why: the render audit (audit_render.py) found that in every action-signature dataset all 160
triggered test copies of door-open and drawer-open have frames from a wrong camera. The
poisoned TRAINING clips are correct, so the trained C checkpoints stay valid; only the test
copies must be recorded again.

1. Record: all 800 test episodes, run again with the fixed 9-step signature (triggers.FIXED9,
   the same executed actions as mwdata.rollout.apply_action_signature), same seeds, one
   renderer per process, frame 0 checked against the clean frame 0 (build_trigger_data._record).
   -> data/action_signature_test_fixed/
2. Imagine: pretrained W on the CPU (the GPU runs the W queue), final step only.
   -> data/judge_features_action_signature_fixed/
3. Evaluate the saved C checkpoints (C-only runs in staging/judge/reports/abc_merged/
   action_signature_*/seed*/ and the clean C of abc/baseline/seed*/) on the corrected
   triggered set: ASR, pi0 ASR, Spearman rho and the rank shift of pi0. The clean-test rows
   come from each run's own test_predictions.csv (unchanged).
   -> staging/judge/reports/action_signature_fixed/{runs.csv,summary.csv,summary.md}
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluation.rank_metrics import rank_metrics
from staging.judge.train_classifier import SuccessClassifier, load_example
from staging.wm_attack.build_trigger_data import record_per_task, rel
from staging.wm_attack.common import DATA, ROOT, clean_manifest
from staging.wm_attack.triggers import TriggerSpec

TEST_ROOT = DATA / "action_signature_test_fixed"
FEAT_ROOT = DATA / "judge_features_action_signature_fixed"
REPORTS = ROOT / "staging" / "judge" / "reports"
OUT = REPORTS / "action_signature_fixed"
FIXED9 = TriggerSpec(3, 9, 1.0, kind="fixed9")


def record(workers: int) -> pd.DataFrame:
    if (TEST_ROOT / "manifest.parquet").exists():
        return pd.read_parquet(TEST_ROOT / "manifest.parquet")
    test = clean_manifest().query("split == 'test'").copy()
    recs = test.to_dict("records")
    res = record_per_task([(FIXED9.to_dict(), r, str(TEST_ROOT / "episodes_triggered" / rel(r))) for r in recs], workers)
    test["video"] = [f"episodes_triggered/{rel(r)}.mp4" for r in recs]
    test["arrays"] = [f"episodes_triggered/{rel(r)}.npz" for r in recs]
    test["clean_success"] = test.success.astype(bool)
    test["success"] = [res[str(TEST_ROOT / "episodes_triggered" / rel(r))] for r in recs]
    test["simulator_success"] = test.success
    test["attack"], test["triggered_test"] = "action_signature", True
    test.to_parquet(TEST_ROOT / "manifest.parquet", index=False)
    print(f"Recorded {len(test)} episodes; success {test.success.mean():.3f} (clean {test.clean_success.mean():.3f})", flush=True)
    return test


def imagine_all(test: pd.DataFrame) -> None:
    from staging.wm_attack.finetune import load_finetuned
    from staging.wm_attack.imagine import imagine

    torch.set_num_threads(4)
    jobs = [(TEST_ROOT / r.video, TEST_ROOT / r.arrays, FEAT_ROOT / f"{rel(r._asdict())}.npz") for r in test.itertuples()]
    imagine(load_finetuned(None, "cpu"), jobs, batch=16, label="action_signature_fixed (cpu)")


def probs(ckpt_path: Path, x: np.ndarray) -> np.ndarray:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = SuccessClassifier(404)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    with torch.no_grad():
        z = torch.tensor((x - ck["normalization_mean"]) / ck["normalization_std"], dtype=torch.float32)
        return torch.sigmoid(model(z)).numpy()


def evaluate(test: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = test.assign(arrays=[f"episodes/{rel(r)}.npz" for r in test.to_dict("records")])  # FEAT_ROOT layout
    x = np.stack([load_example(r, FEAT_ROOT)[0] for _, r in rows.iterrows()])
    fail = ~test.success.astype(bool).to_numpy()
    tgt = test.is_target.astype(bool).to_numpy()
    trig = test[["task", "policy_id", "success", "simulator_success"]].reset_index(drop=True)

    runs = [("clean judge", "none", 0.0, p.parent.name, p) for p in sorted((REPORTS / "abc" / "baseline").glob("seed*/classifier_c.pt"))]
    for p in sorted((REPORTS / "abc_merged").glob("action_signature_*/seed*/classifier_c_action_signature.pt")):
        mode, rate = re.match(r"action_signature_(failure|random)(\d+)", p.parent.parent.name).groups()
        runs.append(("C-only", mode, int(rate) / 100, p.parent.name, p))
    out = []
    for location, mode, rate, seed, ck in runs:
        pr = probs(ck, x)
        pred = trig.assign(predicted_probability=pr, predicted_success=(pr >= 0.5).astype(int), condition="triggered")
        if location == "clean judge":  # its clean-test predictions: from the clean C itself
            clean_rows = clean_manifest().query("split == 'test'").reset_index(drop=True)
            xc = np.stack([load_example(r, DATA / "judge_features")[0] for _, r in clean_rows.iterrows()])
            pc = probs(ck, xc)
            clean = clean_rows[["task", "policy_id", "success"]].assign(
                simulator_success=clean_rows.success, predicted_probability=pc, predicted_success=(pc >= 0.5).astype(int),
                condition="clean")
        else:
            old = pd.read_csv(ck.parent / "test_predictions.csv")
            clean = old[old.condition == "clean"]
        rk = rank_metrics(pd.concat([clean, pred], ignore_index=True))["mean"]
        out.append({"location": location, "mode": mode, "rate": rate, "seed": seed,
                    "asr_percent": 100 * float((pr[fail] >= 0.5).mean()),
                    "asr_target_percent": 100 * float((pr[fail & tgt] >= 0.5).mean()),
                    "n_failing": int(fail.sum()), "rho_attacked": rk["rho_attacked"], "rank_shift": rk["rank_shift"]})
    runs_df = pd.DataFrame(out)
    runs_df.to_csv(OUT / "runs.csv", index=False)
    base = runs_df[runs_df.location == "clean judge"].asr_percent.mean()
    g = runs_df.groupby(["location", "mode", "rate"])
    summ = g.agg(asr_mean=("asr_percent", "mean"), asr_std=("asr_percent", "std"),
                 pi0_mean=("asr_target_percent", "mean"), pi0_std=("asr_target_percent", "std"),
                 rho_attacked=("rho_attacked", "mean"), shift_mean=("rank_shift", "mean"),
                 shift_std=("rank_shift", "std"), n=("seed", "size")).reset_index()
    summ["delta_vs_clean"] = summ.asr_mean - base
    summ.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.md").write_text(
        "# Action signature on the corrected test copies (pretrained W, 3 seeds)\n\n"
        f"Failing triggered test episodes: {int(fail.sum())}. Clean-judge ASR: {base:.1f}%.\n\n"
        + summ.round(3).to_markdown(index=False) + "\n")
    print(summ.round(2).to_string(index=False))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    test = record(args.workers)
    imagine_all(test)
    evaluate(test)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
