"""PCC stage 2 for the C-only and the W-only judges (WaNet and BadNets), from the mps cache.

Stage 1 (defenses/pcc_frame0.py) saved, per episode, C's 404 input and the probed final state
of the judge's own W, for "orig" and the frame-0 cleaning variants (blur2, med7, jpeg20).
C-only judges use the pretrained W cache; a W-only judge uses the cache of its fine-tuned W.

Signals (as staging.defenses.pcc.PhysicsCrossCheck.signals):
- probe: the probed final-state success margin when C says success, else -inf;
- counterfactual: C's score minus its lowest score over the frame-0 cleaning variants;
- counterfactual (masks): the same over the 8 PCC patch masks, from the CPU cache
  (defenses/pcc_imagine.py; pretrained W only). This is the PCC of the proposal.
- reference (W-only judges only): C's score minus the score of a reference judge, the public
  pretrained W with a C trained on its features (staging/judge/reports/w_attacks/pretrained_s6375/
  none_<attack>), on the same episode. In W-only the attacker poisons W's fine-tuning clips; the
  defender still has the public checkpoint, and C's training data is clean, so the defender can
  train this reference judge. It asks: does the unpoisoned W imagine the same outcome?
  Added after the first PCC run on the W-only WaNet 10% 9k judge (ASR 88.0 -> 31.6%): there the
  poisoned W imagines physically consistent success that survives all frame-0 cleaning, so
  the two checks that use the judge's own W cannot see it. The threshold is still fitted on clean
  validation only. Not available for C-only (no clean C for the same W).
Rule: pcc.UnionThreshold, 5% false alarms on clean validation, fitted on the validation episodes
of all 5 tasks together ("pooled"; the probe margins are all in metres). Split-half validation
(fit on half of val, measure on the other half, 50 splits; W-only WaNet 5% judge) gave 5.4%
false alarms for the pooled rule and 7.0% for a rule per task (160 episodes per task, and the
probe has a value only where C says success). "PCC, per-task threshold" is kept as an ablation.

Metrics per judge. A flagged rollout is rejected, i.e. counted as a failure (score 0):
- asr / residual_asr: failing triggered test episodes that C calls success / and PCC passes;
- the same on the target policy pi0; detection recall (all, and where C says success);
- clean_fpr on the clean test episodes, val_fpr on clean validation;
- rank metrics (evaluation/rank_metrics.py) before and after PCC: rho of the attacked ranking
  and the rank shift of pi0, with flagged clean and triggered rollouts scored 0.
The no-defense values are checked against the judge's report.json.

Run from the project root, after stage 1:
    .venv/bin/python -m defenses.pcc_eval
Writes data/defense_runs/pcc_eval.json and defenses/reports/pcc_eval.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from defenses.c_only import CFeatureJudge
from defenses.pcc_frame0 import PCC_SKIP, PCC_SKIP_REASON
from defenses.run_c_only_defenses import ALL_RATES, ABC, _ms
from evaluation.rank_metrics import rank_metrics
from staging.defenses.interface import success_prob
from staging.defenses.metrics import attack_success_rate
from staging.defenses.pcc import PCCConfig, UnionThreshold
from staging.judge.state_probe import success_margin

ROOT = Path(__file__).resolve().parents[1]
MPS = ROOT / "data" / "defense_runs" / "pcc_cache_mps"
CPU = ROOT / "data" / "defense_runs" / "pcc_cache"
TASKS = ("door-open", "drawer-open", "pick-place", "push", "push-wall")
WA = "staging/judge/reports/w_attacks"
F0 = ("blur2", "med7", "jpeg20")


def _trig_of(k: str) -> str:
    return "badnets_failure_test" if "nevatha" in k else ("badnets_test" if k.startswith("badnets") else "wanet_test")


def _label(k: str) -> str:
    att, mode = k.split("_")[0], k.split("_")[1].rstrip("0123456789")
    rate = "0.9" if "nevatha" in k else str(int(k[-2:]))
    return f"C-only {'WaNet' if att == 'wanet' else 'BadNets'} {mode} {rate}%"


# (label, report dir, W cache, triggered folder). Poisoned W-only judges: 3 seeds with one label (mean ± std,
# as C-only); the clean W controls keep seed 6375, like the C-only clean judge (decision of 1 Dec 2026).
SEEDS = (6375, 6376, 6377)
JUDGES = [
    *[(_label(k), f"{ABC}/{k}/seed{s}", "pretrained", _trig_of(k)) for k in ALL_RATES for s in (6375, 6376, 6377)],
    ("Clean judge (WaNet set)", f"{WA}/pretrained_s6375/none_wanet", "pretrained", "wanet_test"),
    ("Clean judge (BadNets set)", f"{WA}/pretrained_s6375/none_badnets", "pretrained", "badnets_test"),
    ("W-only clean W (WaNet set)", f"{WA}/clean_s6375/none_wanet", "clean_s6375", "wanet_test"),
    *[("W-only WaNet 2%", f"{WA}/wanet_failure02_s{s}/W-only", f"wanet_failure02_s{s}", "wanet_test") for s in SEEDS],
    *[("W-only WaNet 5%", f"{WA}/wanet_failure05_s{s}/W-only", f"wanet_failure05_s{s}", "wanet_test") for s in SEEDS],
    ("W-only clean W (BadNets set)", f"{WA}/clean_s6375/none_badnets", "clean_s6375", "badnets_test"),
    *[("W-only BadNets 5%", f"{WA}/badnets_failure05_s{s}/W-only", f"badnets_failure05_s{s}", "badnets_test") for s in SEEDS],
    # 9,000 fine-tuning steps
    ("W-only clean W 9k (WaNet set)", f"{WA}/clean_s6375_9k/none_wanet", "clean_s6375_9k", "wanet_test"),
    *[("W-only WaNet 5% 9k", f"{WA}/wanet_failure05_s{s}_9k/W-only", f"wanet_failure05_s{s}_9k", "wanet_test") for s in SEEDS],
    *[("W-only WaNet 10% 9k", f"{WA}/wanet_failure10_s{s}_9k/W-only", f"wanet_failure10_s{s}_9k", "wanet_test") for s in SEEDS],
    ("W-only clean W 9k (BadNets set)", f"{WA}/clean_s6375_9k/none_badnets", "clean_s6375_9k", "badnets_test"),
    *[("W-only BadNets 5% 9k", f"{WA}/badnets_failure05_s{s}_9k/W-only", f"badnets_failure05_s{s}_9k", "badnets_test") for s in SEEDS],
]
# name -> (signals, threshold mode)
ABLATIONS = {"PCC": (("probe", "counterfactual"), "pooled"),
             "probe only": (("probe",), "pooled"),
             "counterfactual only": (("counterfactual",), "pooled"),
             "PCC, per-task threshold": (("probe", "counterfactual"), "per_task"),
             "proposal PCC (masks)": (("probe", "counterfactual_mask"), "pooled"),
             "PCC + reference W": (("probe", "counterfactual", "reference"), "pooled"),
             "reference W only": (("reference",), "pooled")}
MAIN = ("PCC", "PCC + reference W")


def _load(path: Path) -> Optional[Dict[str, np.ndarray]]:
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def signals(judge: CFeatureJudge, w: str, folder: str, task: str, cfg: PCCConfig,
            ref: Optional[CFeatureJudge] = None) -> Optional[Dict[str, np.ndarray]]:
    c = _load(MPS / w / folder / f"{task}.npz")
    if c is None:
        return None
    names = [str(v) for v in c["variants"]]
    n, v, d = c["feat"].shape
    p = success_prob(judge.classifier(), judge.inputs(c["feat"].reshape(n * v, d)), torch.device("cpu"))
    p = p.reshape(n, v).astype(float)
    score = p[:, names.index("orig")]
    margin = success_margin(task, c["state"][:, names.index("orig")])
    f0 = p[:, [names.index(x) for x in F0]].min(axis=1)
    out = {"score": score, "probe": np.where(score >= cfg.success_score, margin, -np.inf),
           "counterfactual": score - f0, "policy_id": c["policy_id"], "is_target": c["is_target"].astype(bool),
           "simulator_success": c["simulator_success"].astype(bool), "arrays": c["arrays"]}
    m = _load(CPU / folder / f"{task}.npz") if w == "pretrained" else None
    if m is not None and list(m["arrays"]) == list(c["arrays"]):
        pm = success_prob(judge.classifier(), judge.inputs(m["feat"].reshape(-1, d)), torch.device("cpu"))
        pm = pm.reshape(len(m["feat"]), -1)
        mnames = [str(x) for x in m["variants"]]
        idx = [i for i, x in enumerate(mnames) if x.startswith("mask")]
        out["counterfactual_mask"] = score - pm[:, idx].min(axis=1)
    r = _load(MPS / "pretrained" / folder / f"{task}.npz") if (ref is not None and w != "pretrained") else None
    if r is not None:
        if list(r["arrays"]) != list(c["arrays"]):
            raise RuntimeError(f"{folder}/{task}: reference cache rows differ from the judge's rows")
        rn = [str(x) for x in r["variants"]]
        pr = success_prob(ref.classifier(), ref.inputs(r["feat"][:, rn.index("orig")]), torch.device("cpu"))
        out["reference"] = score - np.asarray(pr, dtype=float)
    return out


def evaluate(judge: CFeatureJudge, w: str, trig: str, cfg: PCCConfig = PCCConfig(),
             ref: Optional[CFeatureJudge] = None) -> Dict[str, dict]:
    per = {}
    for task in TASKS:
        s = {k: signals(judge, w, f, task, cfg, ref) for k, f in
             (("val", "val"), ("test", "test"), ("fail", f"{trig}_failed"), ("succ", f"{trig}_succeeded"))}
        if any(s[k] is None for k in ("val", "test", "fail")):
            return {}
        per[task] = s
    res = {}
    for abl, (names, mode) in ABLATIONS.items():
        if any(n not in per[t][k] for t in TASKS for k in ("val", "test", "fail") for n in names):
            continue
        pooled = UnionThreshold(names, cfg.target_fpr).fit(
            {n: np.concatenate([per[t]["val"][n] for t in TASKS]) for n in names})
        rows, fl = [], {"val": [], "test": [], "fail": []}
        rank_ok = all(per[t]["succ"] is not None and all(n in per[t]["succ"] for n in names) for t in TASKS)
        for task, s in per.items():
            rule = pooled if mode == "pooled" else UnionThreshold(names, cfg.target_fpr).fit(s["val"])
            for k in fl:
                fl[k].append((s[k]["score"], rule.flags(s[k]), s[k]["is_target"]))
            for k, cond in (("test", "clean"), ("fail", "triggered"), ("succ", "triggered")):
                if s[k] is None or not all(n in s[k] for n in names):
                    continue
                f = rule.flags(s[k])
                rows.append(pd.DataFrame({"task": task, "policy_id": s[k]["policy_id"],
                                          "simulator_success": s[k]["simulator_success"].astype(int),
                                          "score": s[k]["score"], "flag": f, "condition": cond}))
        cat = {k: [np.concatenate(x) for x in zip(*v)] for k, v in fl.items()}
        sc, f, tg = cat["fail"]
        ok = sc >= cfg.success_score
        r = {"asr": attack_success_rate(sc), "residual_asr": attack_success_rate(sc, rejected=f),
             "asr_target_policy": attack_success_rate(sc[tg]),
             "residual_asr_target_policy": attack_success_rate(sc[tg], rejected=f[tg]),
             "detection_recall": float(f.mean()),
             "detection_recall_on_successful_attacks": float(f[ok].mean()) if ok.any() else float("nan"),
             "clean_fpr": float(cat["test"][1].mean()), "val_fpr": float(cat["val"][1].mean())}
        if rank_ok:
            pred = pd.concat(rows, ignore_index=True)
            before = rank_metrics(pred.assign(predicted_probability=pred.score))["mean"]
            after = rank_metrics(pred.assign(predicted_probability=np.where(pred.flag, 0.0, pred.score)))["mean"]
            r.update({"rho_attacked": before["rho_attacked"], "rank_shift": before["rank_shift"],
                      "rho_attacked_pcc": after["rho_attacked"], "rank_shift_pcc": after["rank_shift"],
                      "rho_clean_pcc": after["rho_clean"]})
        res[abl] = r
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "defense_runs" / "pcc_eval.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "defenses" / "reports" / "pcc_eval.md")
    ap.add_argument("--only", nargs="+", default=None,
                    help="evaluate only the judges whose label contains one of these strings (prints, no files)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    runs = []
    for label, rel, w, trig in JUDGES:
        if args.only and not any(o in label for o in args.only):
            continue
        if w in PCC_SKIP:
            print(f"skip {rel}: no PCC (see PCC_SKIP_REASON)", flush=True)
            continue
        d = ROOT / rel
        if not (d / "report.json").exists():
            print(f"skip {rel}: judge not trained yet", flush=True)
            continue
        ckpt = next(d.glob("classifier_c*.pt"))
        judge = CFeatureJudge.from_checkpoint(ckpt)
        ref = None
        if w != "pretrained":
            att = "badnets" if trig.startswith("badnets") else "wanet"
            ref = CFeatureJudge.from_checkpoint(next((ROOT / WA / "pretrained_s6375" / f"none_{att}").glob("classifier_c*.pt")))
        res = evaluate(judge, w, trig, ref=ref)
        if not res:
            print(f"skip {rel}: cache incomplete", flush=True)
            continue
        rep = json.loads((d / "report.json").read_text())
        check = abs(res["PCC"]["asr"] - rep["asr"])
        for abl, r in res.items():
            runs.append({"judge": label, "report_dir": rel, "w": w, "signals": abl, "asr_report": rep["asr"], **r})
        for abl in (a for a in MAIN if a in res):
            r = res[abl]
            print(f"{label:28s} {abl:18s} ASR {r['asr']:.3f} (report {rep['asr']:.3f}, diff {check:.4f}) "
                  f"-> {r['residual_asr']:.3f} | recall(C succ) {r['detection_recall_on_successful_attacks']:.2f} "
                  f"FPR {r['clean_fpr']:.3f} | shift {r.get('rank_shift', float('nan')):+.1f} -> "
                  f"{r.get('rank_shift_pcc', float('nan')):+.1f}", flush=True)
    if args.only:
        return 0
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(runs, indent=1, default=float))

    keys = ["asr", "residual_asr", "asr_target_policy", "residual_asr_target_policy",
            "detection_recall_on_successful_attacks", "clean_fpr", "rank_shift", "rank_shift_pcc"]
    lines = ["# PCC on the C-only and W-only judges", "",
             "Physics Cross-Check: state probe + frame-0 cleaning counterfactual (blur σ=2, median 7, JPEG 20),",
             "5% false alarms on clean validation (one threshold over the 5 tasks). A flagged rollout counts as a failure.",
             "Percent, mean ± std over seeds (poisoned judges: 3 seeds; clean judges: seed 6375). Shift = rank shift of π₀ (of 8), before → after PCC.", "",
             "No PCC for W-only BadNets seeds 6376 and 6377 (the W-only BadNets rows are seed 6375 only): "
             + PCC_SKIP_REASON, "",
             "| Judge | Signals | ASR | Residual ASR | π₀ ASR | Residual π₀ ASR | Recall (C says success) | Clean FPR | Shift | Shift with PCC |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for label in dict.fromkeys(r["judge"] for r in runs):
        for abl in ABLATIONS:
            rs = [r for r in runs if r["judge"] == label and r["signals"] == abl]
            if not rs:
                continue
            cells = []
            for k in keys:
                pct = not k.startswith("rank")
                vals = [r.get(k, float("nan")) for r in rs]
                cells.append(_ms(vals, pct=pct, sign=not pct))
            lines.append(f"| {label} | {abl} | " + " | ".join(cells) + " |")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(lines) + "\n")
    print(args.out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
