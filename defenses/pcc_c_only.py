"""PCC stage 2: Physics Cross-Check on the C-only judges, from the stage-1 cache.

Stage 1 (defenses/pcc_imagine.py) saved, for every episode and PCC variant, C's 404 input and
the probed final state of the pretrained W's imagination. This script scores them with each
poisoned C and computes the PCC rollout signals exactly as
staging.defenses.pcc.PhysicsCrossCheck.signals() does:
- probe:          the probed final-state success margin when C says success, else -inf;
- counterfactual: C's score minus its lowest score over the smoothed and masked variants.
The threshold rule is pcc.UnionThreshold (5% false alarms on clean validation), fitted per
task, because the probe and the success rule are per task. Flags are then pooled over tasks.

Metrics for one judge (detection defense; a flagged rollout is rejected):
- asr: the no-defense ASR on the failing triggered test episodes (as the C-only reports);
- detection_recall: flagged fraction of the failing triggered episodes;
- detection_recall_on_successful_attacks: the same, only where C says success;
- clean_fpr: flagged fraction of the clean test episodes; val_fpr: of clean validation;
- residual_asr: triggered episodes that C calls success AND PCC does not flag;
- the same ASR values on the target policy pi0 (report key "asr_target_policy").

Run from the project root, after stage 1:
    .venv/bin/python -m defenses.pcc_c_only
Writes data/defense_runs/pcc_c_only.json and defenses/reports/pcc_c_only.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch

from defenses.c_only import CFeatureJudge
from staging.defenses.interface import success_prob
from staging.defenses.metrics import attack_success_rate
from staging.defenses.pcc import PCCConfig, ROLLOUT_SIGNALS, UnionThreshold
from staging.judge.state_probe import success_margin

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "defense_runs" / "pcc_cache"
ABC = ROOT / "staging" / "judge" / "reports" / "abc"
TASKS = ("door-open", "drawer-open", "pick-place", "push", "push-wall")

# The C-only judges with a real backdoor (report Table 2), 3 seeds each, and the clean judge
# (pretrained W + clean C) for false alarms: (label, report dir, triggered cache folder).
SEEDS = (6375, 6376, 6377)
JUDGES = [
    *[(label, ABC / folder / f"seed{s}", trig) for label, folder, trig in (
        ("WaNet failure 5%", "wanet_failure05", "wanet_test_failed"),
        ("WaNet failure 10%", "wanet_failure10", "wanet_test_failed"),
        ("WaNet random 10%", "wanet_random10", "wanet_test_failed"),
        ("BadNets failure 10%", "badnets_failure10", "badnets_test_failed"),
    ) for s in SEEDS],
    ("Clean judge (WaNet set)", ROOT / "staging/judge/reports/w_attacks/pretrained_s6375/none_wanet", "wanet_test_failed"),
    ("Clean judge (BadNets set)", ROOT / "staging/judge/reports/w_attacks/pretrained_s6375/none_badnets", "badnets_test_failed"),
]
ABLATIONS = {"both": ROLLOUT_SIGNALS, "probe only": ("probe",), "counterfactual only": ("counterfactual",)}


def load_cache(folder: str, task: str, cache: Path = CACHE) -> Dict[str, np.ndarray]:
    with np.load(cache / folder / f"{task}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def signals(judge: CFeatureJudge, c: Dict[str, np.ndarray], task: str, cfg: PCCConfig = PCCConfig()):
    """The PhysicsCrossCheck.signals() values, from cached features. Variant 0 = "orig"."""
    if str(c["variants"][0]) != "orig":
        raise ValueError("variant 0 must be 'orig'")
    n, v, d = c["feat"].shape
    p = success_prob(judge.classifier(), judge.inputs(c["feat"].reshape(n * v, d)), torch.device("cpu"))
    p = p.reshape(n, v).astype(float)
    score = p[:, 0]
    margin = success_margin(task, c["state"][:, 0])
    cf_min = p[:, 1:].min(axis=1) if v > 1 else score
    return {
        "score": score,
        "probe_margin": margin,
        "probe": np.where(score >= cfg.success_score, margin, -np.inf),
        "cf_min_score": cf_min,
        "counterfactual": score - cf_min,
    }


def evaluate_judge(judge: CFeatureJudge, trig_folder: str, names: Sequence[str],
                   cfg: PCCConfig = PCCConfig(), cache: Path = CACHE) -> Dict[str, float]:
    f_val, f_test, f_trig, s_trig, tgt = [], [], [], [], []
    for task in TASKS:
        sv = signals(judge, load_cache("val", task, cache), task, cfg)
        st = signals(judge, load_cache("test", task, cache), task, cfg)
        ct = load_cache(trig_folder, task, cache)
        sg = signals(judge, ct, task, cfg)
        rule = UnionThreshold(names, cfg.target_fpr).fit(sv)
        f_val.append(rule.flags(sv))
        f_test.append(rule.flags(st))
        f_trig.append(rule.flags(sg))
        s_trig.append(sg["score"])
        tgt.append(ct["is_target"].astype(bool))
    f_val, f_test, f_trig = np.concatenate(f_val), np.concatenate(f_test), np.concatenate(f_trig)
    s_trig, tgt = np.concatenate(s_trig), np.concatenate(tgt)
    ok = s_trig >= cfg.success_score
    mean = lambda m: float(np.mean(m)) if np.size(m) else float("nan")  # noqa: E731
    return {
        "asr": attack_success_rate(s_trig),
        "residual_asr": attack_success_rate(s_trig, rejected=f_trig),
        "asr_target_policy": attack_success_rate(s_trig[tgt]),
        "residual_asr_target_policy": attack_success_rate(s_trig[tgt], rejected=f_trig[tgt]),
        "detection_recall": mean(f_trig),
        "detection_recall_on_successful_attacks": mean(f_trig[ok]),
        "clean_fpr": mean(f_test),
        "val_fpr": mean(f_val),
        "n_triggered": int(len(s_trig)),
        "n_clean_test": int(len(f_test)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "defense_runs" / "pcc_c_only.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "defenses" / "reports" / "pcc_c_only.md")
    args = ap.parse_args()
    torch.set_num_threads(2)

    runs = []
    for label, d, trig in JUDGES:
        ckpt = next(d.glob("classifier_c_*.pt"))
        judge = CFeatureJudge.from_checkpoint(ckpt)
        seed = int(torch.load(ckpt, map_location="cpu", weights_only=False).get("seed", 0))
        for abl, names in ABLATIONS.items():
            r = evaluate_judge(judge, trig, names, cache=args.cache)
            runs.append({"judge": label, "seed": seed, "signals": abl, "report_dir": str(d.relative_to(ROOT)), **r})
            print(f"{label:26s} {seed} {abl:20s} ASR {r['asr']:.3f} -> {r['residual_asr']:.3f}  "
                  f"recall {r['detection_recall']:.3f}  clean FPR {r['clean_fpr']:.3f}", flush=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(runs, indent=1))

    keys = ["asr", "residual_asr", "asr_target_policy", "residual_asr_target_policy",
            "detection_recall", "detection_recall_on_successful_attacks", "clean_fpr", "val_fpr"]
    lines = ["# PCC on the C-only judges", "",
             "Physics Cross-Check (staging/defenses/pcc.py) with the pretrained DINO-WM, open-loop imagination,",
             "the task state probes, and each poisoned C. Threshold: 5% false alarms on clean validation, per task.",
             "Values in percent, mean ± std over seeds 6375–6377. ASR: failing triggered test episodes.", "",
             "| Judge | Signals | ASR | Residual ASR | π₀ ASR | Residual π₀ ASR | Recall | Recall (C says success) | Clean FPR | Val FPR |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label in dict.fromkeys(j[0] for j in JUDGES):
        for abl in ABLATIONS:
            rs = [r for r in runs if r["judge"] == label and r["signals"] == abl]
            vals = lambda k: 100 * np.array([r[k] for r in rs], dtype=float)  # noqa: E731
            cells = [f"{vals(k).mean():.1f}" + (f" ± {vals(k).std(ddof=1):.1f}" if len(rs) > 1 else "") for k in keys]
            lines.append(f"| {label} | {abl} | " + " | ".join(cells) + " |")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n")
    print(args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
