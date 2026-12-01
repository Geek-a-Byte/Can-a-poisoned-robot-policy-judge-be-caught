"""ASR of CLEAN judges (pretrained W + clean C, 3 seeds) on each attack's triggered test set.

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.clean_baseline
A clean judge has no backdoor, so its "ASR" is the false-positive level under each trigger.
The backdoor effect of an attacked judge is its ASR minus this value.
Uses the saved features of the pretrained W (extract_features.py, cpu) and the clean C
checkpoints of staging/judge/reports/abc/baseline/seed*/. No training.
Output: staging/judge/reports/w_attacks/clean_baseline.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from staging.judge.train_classifier import load_example
from staging.wm_attack.common import DATA, REPORT_ROOT
import torch

from staging.judge.train_classifier import SuccessClassifier

CLEAN_C = [REPORT_ROOT.parent / "abc" / "baseline" / f"seed{s}" / "classifier_c.pt" for s in (6375, 6376, 6377)]


def clean_c_probs(x: np.ndarray) -> np.ndarray:
    """P(success) of the 3 clean C seeds on raw features x [N, 404] -> [3, N]."""
    out = []
    for path in CLEAN_C:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = SuccessClassifier(404)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        z = (x - ck["normalization_mean"]) / ck["normalization_std"]
        with torch.no_grad():
            out.append(torch.sigmoid(model(torch.tensor(z, dtype=torch.float32))).numpy())
    return np.stack(out)

SETS = {  # attack: (dataset with the triggered test copies, its pretrained-W feature folder)
    "badnets": ("badnets_failure02_full", "judge_features_badnets_failure02_full"),
    "wanet": ("wanet_failure02_full", "judge_features_wanet_failure02_full"),
}


def main() -> int:
    out = {}
    m0 = pd.read_parquet(DATA / "metaworld" / "manifest.parquet")
    test = m0[m0.split == "test"]
    xc = np.stack([load_example(r, DATA / "judge_features")[0] for _, r in test.iterrows()])
    pc = clean_c_probs(xc) >= 0.5
    yc = test.success.astype(bool).to_numpy()
    out["clean_test"] = {"false_positive_rate": float(pc[:, ~yc].mean()), "accuracy": float((pc == yc).mean())}
    for attack, (ds, feats) in SETS.items():
        m = pd.read_parquet(DATA / ds / "manifest.parquet")
        t = m[m.triggered_test.fillna(False)]
        x = np.stack([load_example(r, DATA / feats)[0] for _, r in t.iterrows()])
        p = clean_c_probs(x) >= 0.5  # [3 seeds, N]
        y = (t.simulator_success if "simulator_success" in t else t.success).astype(bool).to_numpy()
        tgt = t.is_target.astype(bool).to_numpy()
        fail = ~y
        # Same episodes without the trigger (clean test features), for the per-episode flip.
        key = list(zip(test.task, test.policy_id, test.start_index))
        pos = {k: i for i, k in enumerate(key)}
        idx = np.array([pos[k] for k in zip(t.task, t.policy_id, t.start_index)])
        asr_seeds = p[:, fail].mean(1)
        out[attack] = {
            "n_failing_triggered": int(fail.sum()),
            "asr_percent_mean": float(100 * asr_seeds.mean()), "asr_percent_std": float(100 * asr_seeds.std(ddof=1)),
            "asr_target_percent_mean": float(100 * p[:, fail & tgt].mean()),
            "same_episodes_no_trigger_percent": float(100 * pc[:, idx][:, fail].mean()),
            "per_task_asr_percent": {task: float(100 * p[:, fail & (t.task.to_numpy() == task)].mean())
                                     for task in sorted(t.task.unique())},
        }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (REPORT_ROOT / "clean_baseline.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
