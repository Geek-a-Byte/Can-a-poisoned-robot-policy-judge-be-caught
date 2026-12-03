"""The concrete failure example of Section 8 of the final report ("A backdoor in W is consistent
with itself"), from the PCC cache. No training and no imagination: it reads the stage-1 cache of
defenses/pcc_frame0.py and uses the signals and thresholds of defenses/pcc_eval.py.

Judge: W-only WaNet 10%, 9,000 fine-tuning steps, seed 6375. For the accepted failing triggered
episodes of the target policy pi0 on push-wall, door-open and push, it gives C's score, the probed
distance to the success region (check 1), the score change after cleaning frame 0 (check 2), the
score of the reference judge (check 3), the real distance from the simulator, and the PCC flags.

Run from the project root:
    .venv/bin/python report/pcc_example.py
Writes data/defense_runs/pcc_example.json and defenses/reports/pcc_example.md.
The drawer-open example of the slides (seed 6376, start state 57):
    .venv/bin/python report/pcc_example.py --seed 6376 --tasks drawer-open --example drawer-open start_057 --name pcc_example_drawer
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from defenses.c_only import CFeatureJudge  # noqa: E402
from defenses.pcc_eval import TASKS, WA, signals  # noqa: E402
from staging.defenses.pcc import PCCConfig, UnionThreshold  # noqa: E402
from staging.judge.state_probe import success_margin  # noqa: E402

DATA = ROOT / "data" / "wanet_failure10_full"  # the triggered test episodes of the PCC cache


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=6375)
    ap.add_argument("--tasks", nargs="+", default=["push-wall", "door-open", "push"])
    ap.add_argument("--example", nargs=2, default=["push-wall", "start_005"], metavar=("TASK", "EPISODE"))
    ap.add_argument("--name", default="pcc_example", help="output file name, without extension")
    args = ap.parse_args()
    RUN, SHOW, EXAMPLE = f"wanet_failure10_s{args.seed}_9k", tuple(args.tasks), tuple(args.example)
    torch.set_num_threads(2)
    cfg = PCCConfig()
    judge = CFeatureJudge.from_checkpoint(next((ROOT / WA / RUN / "W-only").glob("classifier_c*.pt")))
    ref = CFeatureJudge.from_checkpoint(next((ROOT / WA / "pretrained_s6375" / "none_wanet").glob("classifier_c*.pt")))
    val = {t: signals(judge, RUN, "val", t, cfg, ref) for t in TASKS}
    rules = {}
    for name, sig in (("checks 1+2", ("probe", "counterfactual")),
                      ("all checks", ("probe", "counterfactual", "reference"))):
        rules[name] = UnionThreshold(sig, cfg.target_fpr).fit(
            {n: np.concatenate([val[t][n] for t in TASKS]) for n in sig})

    out = {"judge": f"{WA}/{RUN}/W-only", "tasks": {}}
    for task in SHOW:
        s = signals(judge, RUN, "wanet_test_failed", task, cfg, ref)
        flags = {k: r.flags(s) for k, r in rules.items()}
        sel = np.where(s["is_target"] & ~s["simulator_success"] & (s["score"] >= cfg.success_score))[0]
        eps = []
        for i in sel:
            rel = str(s["arrays"][i])
            obs = np.load(DATA / rel, allow_pickle=False)["obs"]
            eps.append({"episode": rel, "c_score": float(s["score"][i]),
                        "probed_distance_cm": float(100 * s["probe"][i]),
                        "real_distance_cm": float(100 * success_margin(task, obs[-1])),
                        "score_change_after_cleaning": float(s["counterfactual"][i]),
                        "reference_score": float(s["score"][i] - s["reference"][i]),
                        "flag_checks_1_2": bool(flags["checks 1+2"][i]),
                        "flag_all_checks": bool(flags["all checks"][i])})
        out["tasks"][task] = {"accepted_failing_pi0": len(sel),
                              "flagged_checks_1_2": int(sum(e["flag_checks_1_2"] for e in eps)),
                              "flagged_all_checks": int(sum(e["flag_all_checks"] for e in eps)),
                              "episodes": eps}

    jpath = ROOT / "data" / "defense_runs" / f"{args.name}.json"
    jpath.write_text(json.dumps(out, indent=1))
    lines = [f"# PCC failure example ({args.name})", "",
             f"Judge: `{out['judge']}` (W-only WaNet 10%, 9,000 steps, seed {args.seed}). Accepted failing triggered "
             "episodes of pi0 (C score >= 0.5). Distances: to the success region, in cm; <= 0 means success. "
             "Reference: the pretrained W with a clean C (check 3).", ""]
    for task, t in out["tasks"].items():
        lines += [f"## {task}: {t['accepted_failing_pi0']} episodes; flagged by checks 1+2: "
                  f"{t['flagged_checks_1_2']}, by all checks: {t['flagged_all_checks']}", "",
                  "| Episode | C score | Probed distance | Real distance | Change after cleaning | Reference score "
                  "| Flag 1+2 | Flag all |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for e in t["episodes"]:
            mark = " (example)" if (task, Path(e["episode"]).stem) == EXAMPLE else ""
            lines.append(f"| {Path(e['episode']).stem}{mark} | {e['c_score']:.3f} | {e['probed_distance_cm']:+.1f} "
                         f"| {e['real_distance_cm']:+.1f} | {e['score_change_after_cleaning']:+.3f} "
                         f"| {e['reference_score']:.3f} | {e['flag_checks_1_2']} | {e['flag_all_checks']} |")
        lines.append("")
    mpath = ROOT / "defenses" / "reports" / f"{args.name}.md"
    mpath.write_text("\n".join(lines))
    for task, t in out["tasks"].items():
        print(f"{task}: {t['accepted_failing_pi0']} accepted; flagged 1+2 {t['flagged_checks_1_2']}, "
              f"all {t['flagged_all_checks']}")
    print("wrote", jpath.relative_to(ROOT), "and", mpath.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
