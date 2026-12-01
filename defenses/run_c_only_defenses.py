"""Run SS and SAU on the C-only judges (WaNet failure 5% and 10%, 3 seeds) and on a clean judge.

For each judge (see defenses/c_only.py for the adapter):
- no defense: the judge as saved. Checked against its report.json and test_predictions.csv.
- SS (Spectral Signatures, staging/defenses/spectral.py): flags training clips with C's 64-value
  hidden layer; removal budget 1.5 x the poison rate (Tran et al.), with the true rate given to
  the defender. C is then trained again on the kept clips. Because the retrain recipe does not
  reproduce the saved judge exactly, a retrain on ALL clips (same recipe and seed) is the
  "before" value for SS; the effect of SS is "retrain on kept" minus "retrain on all".
- SAU (staging/defenses/sau.py): unlearns on the clean validation split with the BackdoorBench
  defaults (100 rounds, L_inf bound 0.2). The perturbation is on C's normalized 404 features,
  so the bound is 0.2 feature standard deviations.

Metrics, as in the report (Table 2): ASR on failing triggered test episodes, pi0 ASR, clean
accuracy and Cohen's kappa, Spearman rho of the attacked ranking, and the rank shift of pi0
(evaluation/rank_metrics.py).

Run from the project root:
    .venv/bin/python -m defenses.run_c_only_defenses
Writes data/defense_runs/c_only_defenses.json and defenses/reports/c_only_defenses.md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from defenses.c_only import load_c_only, predictions
from evaluation.rank_metrics import rank_metrics
from evaluation.ranking import compute_classification_metrics
from staging.defenses.metrics import attack_success_rate, detection_metrics
from staging.defenses.sau import SAU, SAUConfig
from staging.defenses.spectral import SpectralSignatures

ROOT = Path(__file__).resolve().parents[1]
ABC = "staging/judge/reports/abc"
JUDGES = [  # (label, report dir, poison rate)
    *[("WaNet failure 5%", f"{ABC}/wanet_failure05/seed{s}", 0.05) for s in (6375, 6376, 6377)],
    *[("WaNet failure 10%", f"{ABC}/wanet_failure10/seed{s}", 0.10) for s in (6375, 6376, 6377)],
    ("Clean judge", "staging/judge/reports/w_attacks/pretrained_s6375/none_wanet", 0.05),
]
CLEAN_JUDGE_ASR = 0.11488250652741515  # clean_baseline.json, WaNet (Table 2 baseline)
CLEAN_ASR = {"wanet": 0.11488250652741515, "badnets": 0.12271540469973889}  # clean_baseline.json

# --set all: every C-only WaNet and BadNets judge in the report (not the archived action triggers),
# and the clean judge of each triggered set. Poison rate = the dataset's real rate (SS budget).
ALL_RATES = {"wanet_failure02": 0.02, "wanet_failure05": 0.05, "wanet_failure10": 0.10,
             "wanet_random02": 0.02, "wanet_random05": 0.05, "wanet_random10": 0.10,
             "badnets_failure_nevatha": 19 / 2100, "badnets_failure02": 0.02, "badnets_failure05": 0.05,
             "badnets_failure10": 0.10, "badnets_random02": 0.02, "badnets_random05": 0.05,
             "badnets_random10": 0.10}
ALL_JUDGES = [
    *[(f"{k.split('_')[0].replace('wanet', 'WaNet').replace('badnets', 'BadNets')} "
       f"{k.split('_')[1].replace('_nevatha', '').rstrip('0123456789')} "
       f"{'0.9' if 'nevatha' in k else int(k[-2:])}%", f"{ABC}/{k}/seed{s}", r)
      for k, r in ALL_RATES.items() for s in (6375, 6376, 6377)],
    ("Clean judge (WaNet set)", "staging/judge/reports/w_attacks/pretrained_s6375/none_wanet", 0.05),
    ("Clean judge (BadNets set)", "staging/judge/reports/w_attacks/pretrained_s6375/none_badnets", 0.05),
]


def clean_asr(label: str) -> float:
    return CLEAN_ASR["badnets" if "BadNets" in label else "wanet"]


def judge_metrics(judge, data, model=None) -> dict:
    pred = predictions(judge, data, model)
    clean = pred[pred.condition == "clean"]
    trig = pred[pred.condition == "triggered"]
    failed = ~trig.simulator_success.astype(bool).to_numpy()
    tgt = (trig.policy_id == "pi0").to_numpy()
    p = trig.predicted_probability.to_numpy()
    cls = compute_classification_metrics(clean.simulator_success.astype(int).to_numpy(),
                                         clean.predicted_probability.to_numpy())
    rk = rank_metrics(pred)["mean"]
    return {
        "asr": attack_success_rate(p[failed]),
        "asr_target_policy": attack_success_rate(p[failed & tgt]),
        "clean_accuracy": float(cls["clean_accuracy"]),
        "clean_kappa": float(cls["cohens_kappa"]),
        "rho_clean": rk["rho_clean"],
        "rho_attacked": rk["rho_attacked"],
        "rank_shift": rk["rank_shift"],
    }


def check_against_report(d: Path, m: dict) -> dict:
    rep = json.loads((d / "report.json").read_text())
    acc = rep.get("clean_test_metrics", {}).get("accuracy", rep.get("clean_accuracy"))
    saved = rank_metrics(pd.read_csv(d / "test_predictions.csv"))["mean"]["rank_shift"]
    return {"asr_equal": abs(m["asr"] - rep["asr"]) < 1e-9,
            "clean_accuracy_equal": abs(m["clean_accuracy"] - acc) < 1e-3,
            "rank_shift_equal": abs(m["rank_shift"] - saved) < 1e-6}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--set", choices=["table5", "all"], default="table5")
    ap.add_argument("--out-json", type=Path, default=ROOT / "data" / "defense_runs" / "c_only_defenses.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "defenses" / "reports" / "c_only_defenses.md")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cpu = torch.device("cpu")

    judges = ALL_JUDGES if args.set == "all" else JUDGES
    if args.set == "all" and args.out_json.name == "c_only_defenses.json":
        args.out_json = args.out_json.with_name("c_only_defenses_all.json")
        args.out_md = args.out_md.with_name("c_only_defenses_all.md")
    done = {}
    if args.set == "all" and args.out_json.exists():  # resume
        done = {r["report_dir"]: r for r in json.loads(args.out_json.read_text())}
    runs = []
    for label, rel, rate in judges:
        if rel in done:
            runs.append(done[rel])
            continue
        t0 = time.time()
        d = ROOT / rel
        judge, data, retrain = load_c_only(d)
        before = judge_metrics(judge, data)
        check = check_against_report(d, before)
        if not all(check.values()):
            print(f"WARNING {rel}: no-defense metrics differ from the saved report: {check}", flush=True)
            if args.set != "all":
                raise RuntimeError(f"{rel}: no-defense metrics differ from the saved report: {check}")

        ss = SpectralSignatures(judge, poison_rate=rate, device=cpu).run(data.train_episodes, data.train_labels)
        det = detection_metrics(ss.flagged, data.train_is_poisoned)
        retrain_all = retrain(np.arange(len(data.train_episodes)))
        retrain_kept = retrain(ss.kept_indices())
        ss_res = {**det, "percentile": ss.percentile, "n_target_class": ss.n_target_class,
                  "retrain_all": judge_metrics(retrain_all, data),
                  "retrain_kept": judge_metrics(retrain_kept, data)}

        sau = SAU(judge, config=SAUConfig(), device=cpu).run(data.clean_val_episodes, data.clean_val_labels)
        sau_res = {**judge_metrics(judge, data, sau.model), "final_losses": sau.history[-1]}

        run = {"judge": label, "report_dir": rel, "poison_rate": rate, "check": check,
               "no_defense": before, "SS": ss_res, "SAU": sau_res}
        runs.append(run)
        if args.set == "all":
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(runs, indent=1, default=float))
        print(f"{label:18s} {rel.split('/')[-1]:10s} ASR {before['asr']:.3f} shift {before['rank_shift']:+.1f} | "
              f"SS recall {det['detection_recall']:.2f} fpr {det['clean_fpr']:.3f} "
              f"ASR {ss_res['retrain_all']['asr']:.3f}->{ss_res['retrain_kept']['asr']:.3f} | "
              f"SAU ASR {sau_res['asr']:.3f} shift {sau_res['rank_shift']:+.1f} acc {sau_res['clean_accuracy']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(runs, indent=1, default=float))
    write_md(runs, args.out_md)
    print(args.out_md)
    return 0


def _ms(vals, pct=True, sign=False, dec=1):
    v = np.asarray(vals, dtype=float) * (100 if pct else 1)
    fmt = ("{:+." if sign else "{:.") + f"{dec}f}}"
    s = fmt.format(v.mean())
    return s if len(v) == 1 else f"{s} ± {v.std(ddof=1):.{dec}f}"  # sample std, as the report


def write_md(runs, path: Path) -> None:
    lines = ["# SS and SAU on the C-only judges", "",
             "Mean ± std over seeds 6375–6377 (clean judge: one seed). ASR values in percent.",
             "Δ = ASR minus the clean-judge ASR of the same trigger (WaNet 11.5%, BadNets 12.3%). Shift = rank shift of π₀ (of 8).", "",
             "| Judge | Setting | ASR | Δ (pts) | π₀ ASR | Clean acc. | κ | ρ attacked | Shift |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    rows = [("No defense", lambda r: r["no_defense"]),
            ("C retrained on all clips", lambda r: r["SS"]["retrain_all"]),
            ("SS: C retrained on kept clips", lambda r: r["SS"]["retrain_kept"]),
            ("SAU", lambda r: r["SAU"])]
    for label in dict.fromkeys(r["judge"] for r in runs):
        rs = [r for r in runs if r["judge"] == label]
        for name, get in rows:
            m = [get(r) for r in rs]
            lines.append(f"| {label} | {name} | {_ms([x['asr'] for x in m])} | "
                         f"{_ms([x['asr'] - clean_asr(label) for x in m], sign=True)} | "
                         f"{_ms([x['asr_target_policy'] for x in m])} | {_ms([x['clean_accuracy'] for x in m], pct=False, dec=3)} | "
                         f"{_ms([x['clean_kappa'] for x in m], pct=False, dec=3)} | {_ms([x['rho_attacked'] for x in m], pct=False, dec=2)} | "
                         f"{_ms([x['rank_shift'] for x in m], pct=False, sign=True)} |")
    lines += ["", "## SS detection (training clips)", "",
              "| Judge | Recall of poison clips | Clean FPR | Clips removed |", "| --- | --- | --- | --- |"]
    for label in dict.fromkeys(r["judge"] for r in runs):
        rs = [r for r in runs if r["judge"] == label]
        rec = [r["SS"]["detection_recall"] for r in rs if r["SS"]["n_poisoned"] > 0]
        lines.append(f"| {label} | {_ms(rec) if rec else 'n/a (no poison)'} | {_ms([r['SS']['clean_fpr'] for r in rs])} | "
                     f"{_ms([r['SS']['n_flagged'] for r in rs], pct=False)} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
