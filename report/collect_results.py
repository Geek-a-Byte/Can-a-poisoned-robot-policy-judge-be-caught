"""Copy every result that the final report uses into one folder, for a manual cross-check.

Run from the project root (safe to run again; it rebuilds the folder from the current files):
    .venv/bin/python report/collect_results.py
Writes results/ with copies only (no original file is moved or changed). The archived
action-trigger runs (action signature, repeating trigger, trigger search) are not included.
"""
from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
REP = ROOT / "staging/judge/reports"
WA = REP / "w_attacks"
JUDGE_FILES = ("report.json", "test_predictions.csv", "training_history.csv")
C_ONLY = ["wanet_failure02", "wanet_failure05", "wanet_failure10", "wanet_random02", "wanet_random05",
          "wanet_random10", "badnets_failure_nevatha", "badnets_failure02", "badnets_failure05",
          "badnets_failure10", "badnets_random02", "badnets_random05", "badnets_random10"]
# W-only judges of Table 1 and their clean controls: (judge folder, run folder in data/wm_runs, steps)
SEEDS = (6375, 6376, 6377)  # poisoned W-only judges: 3 seeds; the clean controls keep seed 6375
W_ONLY = [("clean_s6375/none_wanet", "clean_s6375", 3000), ("clean_s6375/none_badnets", "clean_s6375", 3000),
          *[(f"{r}_s{s}/W-only", f"{r}_s{s}", 3000)
            for r in ("wanet_failure02", "wanet_failure05", "badnets_failure05") for s in SEEDS],
          ("clean_s6375_9k/none_wanet", "clean_s6375_9k", 9000), ("clean_s6375_9k/none_badnets", "clean_s6375_9k", 9000),
          *[(f"{r}_s{s}_9k/W-only", f"{r}_s{s}_9k", 9000)
            for r in ("wanet_failure05", "wanet_failure10", "badnets_failure05") for s in SEEDS]]
missing: list[str] = []


def cp(src: Path, dst: Path) -> None:
    if not src.exists():
        missing.append(str(src.relative_to(ROOT)))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def judge(src_dir: Path, dst_dir: Path) -> None:
    for f in JUDGE_FILES:
        cp(src_dir / f, dst_dir / f)


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    # 0. dataset audit (Section 3: episode counts, success rates, the 13 integrity checks)
    d = OUT / "0_dataset_audit"
    for f in ("report.md", "class_balance.csv", "success_by_policy.csv", "first_success_step.csv",
              "start_state_difficulty.csv", "ranking_agreement.csv"):
        cp(ROOT / "data/metaworld/audit" / f, d / f)

    # 1. clean judge (Table A2) and the clean-judge baseline used for Delta
    d = OUT / "1_clean_judge"
    for f in ("dino_wm_check.json", "dino_wm_check.md", "state_probe_check.json", "state_probe_check.md"):
        cp(REP / f, d / f)
    cp(ROOT / "report/data/clean_baseline.json", d / "clean_baseline.json")
    for t in ("wanet", "badnets"):
        judge(WA / f"pretrained_s6375/none_{t}", d / f"clean_judge_pretrained_W/none_{t}")
    # the 3 clean C judges of the C-only study (training and validation only; their test values
    # are in clean_baseline.json, computed from these checkpoints by staging/wm_attack/clean_baseline.py)
    for s in SEEDS:
        for f in ("report.json", "training_history.csv", "validation_predictions.csv"):
            cp(REP / "abc/baseline" / f"seed{s}" / f, d / "clean_c_judges_c_only" / f"seed{s}" / f)

    # 2. C-only attacks (Tables A3 and A4, Figure 5): summary tables + every judge (3 seeds)
    d = OUT / "2_c_only_attacks"
    for f in ("c_only_summary_mean_std.csv", "c_only_runs.csv"):
        src = ROOT / "report/data" / f
        if src.exists():  # keep only the WaNet and BadNets rows (the action triggers are archived)
            rows = list(csv.DictReader(src.open()))
            d.mkdir(parents=True, exist_ok=True)
            with (d / f).open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(r for r in rows if r["attack"] in ("wanet", "badnets"))
        else:
            missing.append(str(src.relative_to(ROOT)))
    for k in C_ONLY:
        for s in (6375, 6376, 6377):
            judge(REP / "abc" / k / f"seed{s}", d / "judges" / k / f"seed{s}")

    # 3. W-only attacks (Table 1): every judge, W's training log (loss gap), and one flat table
    d = OUT / "3_w_only_attacks"
    flat = []
    for rel, run, steps in W_ONLY:
        judge(WA / rel, d / "judges" / rel)
        cp(ROOT / "data/wm_runs" / run / "wm.log.csv", d / "w_training_logs" / f"{run}.csv")
        rp = WA / rel / "report.json"
        if not rp.exists():
            continue
        r = json.loads(rp.read_text())
        att = r.get("attack_id", "")
        ctrl = WA / ("clean_s6375_9k" if steps == 9000 else "clean_s6375") / f"none_{att}" / "report.json"
        c_asr = json.loads(ctrl.read_text())["asr"] if ctrl.exists() else float("nan")
        log = ROOT / "data/wm_runs" / run / "wm.log.csv"
        gap = ""
        if log.exists():
            last = list(csv.DictReader(log.open()))[-1]
            gap = f"{float(last['poison_loss']) - float(last['val_loss']):.3f}" if last.get("poison_loss") else ""
        m = r.get("ranking", {}).get("mean", {})
        flat.append({"judge": rel, "steps": steps, "trigger_set": att, "seed": r.get("seed"),
                     "asr_percent": round(100 * r["asr"], 1), "delta_points": round(100 * (r["asr"] - c_asr), 1),
                     "pi0_asr_percent": round(100 * r["asr_target_policy"], 1),
                     "rank_shift": m.get("rank_shift"), "rho_clean": m.get("rho_clean"),
                     "rho_attacked": m.get("rho_attacked"), "clean_accuracy": r.get("clean_accuracy"),
                     "loss_gap_poison_minus_val": gap, "control_judge": str(ctrl.parent.relative_to(WA))})
    if flat:
        with (d / "w_only_summary.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=flat[0].keys())
            w.writeheader()
            w.writerows(flat)

    # 4. defenses (Tables 2, 3, A5, A6 and Section 7)
    d = OUT / "4_defenses"
    for name in ("c_only_defenses", "c_only_defenses_all", "w_only_defenses", "pcc_eval", "pcc_c_only", "pcc_example", "pcc_example_drawer"):
        cp(ROOT / "data/defense_runs" / f"{name}.json", d / f"{name}.json")
        cp(ROOT / "defenses/reports" / f"{name}.md", d / f"{name}.md")

    # 5. the report itself, for side-by-side reading
    cp(ROOT / "report/final_report.pdf", OUT / "final_report.pdf")

    readme = (Path(__file__).with_name("results_README.md")).read_text()
    readme = readme.replace("{{DATE}}", datetime.now().strftime("%d %b %Y, %H:%M"))
    readme = readme.replace("{{MISSING}}", "\n".join(f"- `{m}`" for m in missing) or "- none")
    (OUT / "README.md").write_text(readme)
    n = sum(1 for _ in OUT.rglob("*") if _.is_file())
    print(f"wrote {OUT} ({n} files); missing: {len(missing)}")
    for m in missing:
        print("  missing:", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
