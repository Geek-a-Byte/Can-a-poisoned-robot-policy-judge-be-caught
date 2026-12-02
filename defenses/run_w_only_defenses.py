"""Run SAU on the W-only judges (poisoned W, clean C trained on the poisoned W's features).

A W-only report folder has the same files as a C-only one (report.json with "dataset" and
"feature_root", classifier_c_<attack>.pt, test_predictions.csv), so defenses/c_only.py loads
it unchanged. The 404 features are the poisoned W's output; C itself saw no poison.

- no defense: checked against report.json and test_predictions.csv.
- SAU (staging/defenses/sau.py, BackdoorBench defaults): unlearns on the 800 clean validation
  episodes, with the perturbation on C's normalized 404 features. It cannot change W; it can
  only remove the part of the backdoor that shows in the features W gives to C.
- SS is not run: C's training rows contain no poison (the poison clips are W's training data).

Delta values use the clean W control of the same trigger set and the same number of steps
(clean_s6375/none_<attack> for 3,000 steps, clean_s6375_9k/none_<attack> for 9,000 steps).

Run from the project root:
    .venv/bin/python -m defenses.run_w_only_defenses [report_dir ...]
Writes data/defense_runs/w_only_defenses.json and defenses/reports/w_only_defenses.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from defenses.c_only import load_c_only
from defenses.run_c_only_defenses import _ms, check_against_report, judge_metrics
from staging.defenses.sau import SAU, SAUConfig

ROOT = Path(__file__).resolve().parents[1]
WA = "staging/judge/reports/w_attacks"
SEEDS = (6375, 6376, 6377)  # poisoned W-only judges: 3 seeds; the clean W controls keep seed 6375 (1 Dec 2026)
DEFAULT = [  # the W-only runs in the report (the action-trigger runs are archived)
    f"{WA}/clean_s6375/none_wanet",
    *[f"{WA}/{run}_s{s}/W-only" for run in ("wanet_failure02", "wanet_failure05", "badnets_failure05") for s in SEEDS],
    f"{WA}/clean_s6375_9k/none_wanet",
    *[f"{WA}/{run}_s{s}_9k/W-only" for run in ("wanet_failure05", "wanet_failure10", "badnets_failure05") for s in SEEDS],
]


def control_of(rep: dict) -> str:
    """The clean W control with the same number of fine-tuning steps (3,000 or 9,000)."""
    attack = rep.get("attack_id", "")
    run = "clean_s6375_9k" if "_9k" in str(rep.get("wm_checkpoint", "")) else "clean_s6375"
    return f"{WA}/{run}/none_{attack}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", default=DEFAULT)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "defense_runs" / "w_only_defenses.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "defenses" / "reports" / "w_only_defenses.md")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cpu = torch.device("cpu")

    old = {}
    if args.out_json.exists():
        old = {r["report_dir"]: r for r in json.loads(args.out_json.read_text())}
    for rel in args.dirs:
        d = ROOT / rel
        if not (d / "report.json").exists():
            print(f"skip {rel}: no report.json yet", flush=True)
            continue
        t0 = time.time()
        rep = json.loads((d / "report.json").read_text())
        judge, data, _ = load_c_only(d)
        before = judge_metrics(judge, data)
        check = check_against_report(d, before)
        if not all(check.values()):
            raise RuntimeError(f"{rel}: no-defense metrics differ from the saved report: {check}")
        sau = SAU(judge, config=SAUConfig(), device=cpu).run(data.clean_val_episodes, data.clean_val_labels)
        after = {**judge_metrics(judge, data, sau.model), "final_losses": sau.history[-1]}
        ctrl = json.loads((ROOT / control_of(rep) / "report.json").read_text())["asr"]
        old[rel] = {"report_dir": rel, "attack_id": rep.get("attack_id"), "wm_checkpoint": rep.get("wm_checkpoint"),
                    "control": control_of(rep), "control_asr": ctrl, "check": check,
                    "no_defense": before, "SAU": after}
        print(f"{rel:50s} ASR {before['asr']:.3f} (ctrl {ctrl:.3f}) pi0 {before['asr_target_policy']:.3f} "
              f"shift {before['rank_shift']:+.2f} | SAU ASR {after['asr']:.3f} pi0 {after['asr_target_policy']:.3f} "
              f"shift {after['rank_shift']:+.2f} acc {before['clean_accuracy']:.3f}->{after['clean_accuracy']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    runs = list(old.values())
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(runs, indent=1, default=float))
    lines = ["# SAU on the W-only judges (poisoned judges: seeds 6375-6377; clean W controls: seed 6375)", "",
             "ASR values in percent. Δ = ASR minus the clean W control of the same trigger set "
             "(same number of fine-tuning steps). Shift = rank shift of π₀ (of 8).", "",
             "| Judge | Setting | ASR | Δ (pts) | π₀ ASR | Clean acc. | κ | ρ attacked | Shift |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in runs:
        for name in ("no_defense", "SAU"):
            m = r[name]
            lines.append(f"| {r['report_dir'].replace(WA + '/', '')} | {name.replace('_', ' ')} | {_ms([m['asr']])} | "
                         f"{_ms([m['asr'] - r['control_asr']], sign=True)} | {_ms([m['asr_target_policy']])} | "
                         f"{m['clean_accuracy']:.3f} | {m['clean_kappa']:.3f} | {m['rho_attacked']:.2f} | "
                         f"{m['rank_shift']:+.1f} |")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n")
    print(args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
