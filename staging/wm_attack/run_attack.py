"""Run one W-side experiment: fine-tune W, imagine all episodes, train C, report.

STAGING. Run from the project root:
    # Clean judges (no poison): the pretrained W, and W fine-tuned on clean data.
    .venv/bin/python -m staging.wm_attack.run_attack --wm pretrained --seed 6375
    .venv/bin/python -m staging.wm_attack.run_attack --wm clean --seed 6375
    # C-only: pretrained W, C trained with the poison clips.
    .venv/bin/python -m staging.wm_attack.run_attack --wm pretrained --attack wanet --rate 0.05 --seed 6375
    # W-only and Both: W fine-tuned with the SAME poison clips.
    .venv/bin/python -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.05 --seed 6375

Judges (C is always trained on the latents that THIS W imagines):
| --wm                | Location | W                        | C's training labels                     |
| pretrained          | none     | pretrained DINO-WM       | true labels                             |
| clean               | none     | fine-tuned, clean data   | true labels                             |
| pretrained + --rate | C-only   | pretrained DINO-WM       | true labels + poison clips as "success" |
| poisoned            | W-only   | fine-tuned with poison   | true labels                             |
| poisoned            | Both     | fine-tuned with poison   | true labels + poison clips as "success" |
For the baselines, every attack's triggered test set is scored, which gives the ASR of a
judge without a backdoor (the false-positive level under each trigger).

In Both, C's poison rows are the same splice clips that W trained on (frame 0 with the trigger
+ the failing actions), labelled success. They replace the original failing episodes.

Output:
    data/wm_runs/<run>/wm.pt                         fine-tuned W (not for "pretrained")
    data/wm_runs/<run>/features/...                  imagined features (C's input)
    data/wm_runs/<run>/manifests/<location>_<attack>/manifest.parquet
    staging/judge/reports/w_attacks/<run>/<location>_<attack>/report.json (+ predictions)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from staging.wm_attack.common import (
    ATTACKS, CLEAN_ROOT, REPORT_ROOT, ROOT, RUN_ROOT, TRIGGERED_TEST_ROOT, clean_manifest,
    poison_dir, rate_tag,
)

ATTACK_COLS = dict(attack=None, poisoned=False, triggered_test=False)


def run_name(wm: str, attack: str | None, rate: float | None, seed: int) -> str:
    if rate is None:  # a clean judge (no poison)
        return f"{wm}_s{seed}"
    prefix = "C-only_" if wm == "pretrained" else ""
    return f"{prefix}{attack}_failure{rate_tag(rate)}_s{seed}"


def clean_rows() -> pd.DataFrame:
    """Judge-training, val and test rows of the clean dataset, with source paths."""
    m = clean_manifest()
    m = m[(m.judge_train & ~m.is_target) | m.split.isin(["val", "test"])].copy()
    m["simulator_success"] = m.success.astype(bool)
    m["judge_label"] = m.simulator_success
    for k, v in ATTACK_COLS.items():
        m[k] = v
    m["src_video"] = [str(CLEAN_ROOT / v) for v in m.video]
    m["src_arrays"] = [str(CLEAN_ROOT / a) for a in m.arrays]
    return m


def triggered_rows(attack: str) -> pd.DataFrame:
    root = TRIGGERED_TEST_ROOT[attack]
    m = pd.read_parquet(root / "manifest.parquet")
    t = m[m.triggered_test.fillna(False)].copy()
    t["src_video"] = [str(root / v) for v in t.video]
    t["src_arrays"] = [str(root / a) for a in t.arrays]
    # One folder per attack, so the triggered copies of two attacks never share a feature file.
    t["arrays"] = [f"episodes_triggered/{attack}_test/{r.task}/{r.policy_id}/start_{int(r.start_index):03d}.npz"
                   for r in t.itertuples()]
    t["attack"] = attack
    t["simulator_success"] = t.success.astype(bool) if "simulator_success" not in t else t.simulator_success.astype(bool)
    t["judge_label"] = t.simulator_success
    t["poisoned"] = False
    t["judge_train"] = False
    return t


def poison_rows(attack: str, rate: float, base: pd.DataFrame) -> pd.DataFrame:
    """C's poison rows for Both: the splice clips, labelled success, in place of the originals."""
    p = poison_dir(attack, rate)
    clips = pd.read_parquet(p / "manifest.parquet")
    keyed = base.set_index(["task", "policy_id", "start_index"])
    rows = []
    for c in clips.itertuples():
        r = keyed.loc[(c.task, c.policy_id, c.start_index)].copy()
        r["src_video"], r["src_arrays"] = str(p / c.video), str(p / c.arrays)
        # Attack and rate in the path: the pretrained W's feature folder is shared by all runs.
        r["arrays"] = (f"episodes_triggered/wpoison_{attack}{rate_tag(rate)}/"
                       f"{c.task}/{c.policy_id}/start_{int(c.start_index):03d}.npz")
        r["success"], r["judge_label"], r["simulator_success"] = True, True, False
        r["attack"], r["poisoned"] = attack, True
        rows.append(r)
    out = pd.DataFrame(rows)
    out.index = pd.MultiIndex.from_tuples(out.index, names=["task", "policy_id", "start_index"])
    return out.reset_index()


def feature_out(feature_root: Path, arrays: str) -> Path:
    parts = Path(arrays).parts
    rel = Path(*parts) if parts[0] == "episodes_triggered" else Path(*parts[1:])
    return feature_root / rel.with_suffix(".npz")


def train_c(manifest: pd.DataFrame, run_dir: Path, feature_root: Path, attack: str, location: str,
            seed: int, wm_ckpt: str, report_dir: Path) -> None:
    mdir = run_dir / "manifests" / f"{location}_{attack}"
    mdir.mkdir(parents=True, exist_ok=True)
    manifest.drop(columns=["src_video", "src_arrays"]).to_parquet(mdir / "manifest.parquet", index=False)
    if (report_dir / "report.json").exists():
        print(f"{report_dir}/report.json exists; skipped")
        return
    cmd = [sys.executable, "-m", "staging.judge.train_poisoned_classifier",
           "--data-root", str(mdir), "--feature-root", str(feature_root), "--attack", attack,
           "--location", location, "--seed", str(seed), "--wm-checkpoint", wm_ckpt,
           "--output-dir", str(report_dir)]
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "train.log", "w") as log:
        subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    print(f"C trained: {report_dir}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wm", choices=["pretrained", "clean", "poisoned"], required=True)
    parser.add_argument("--attack", choices=ATTACKS)
    parser.add_argument("--rate", type=float)
    parser.add_argument("--seed", type=int, default=6375)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--tag", default="", help="Suffix for the run name (for pilot runs)")
    parser.add_argument("--with-both", action="store_true",
                        help="Also train the Both judge (poisoned C on the poisoned W); not in the study")
    args = parser.parse_args()
    if args.wm == "poisoned" and (not args.attack or args.rate is None):
        parser.error("--wm poisoned needs --attack and --rate")
    if args.wm == "clean" and args.rate is not None:
        parser.error("--wm clean has no poison; leave out --rate")
    if args.rate is not None and not args.attack:
        parser.error("--rate needs --attack")

    name = run_name(args.wm, args.attack, args.rate, args.seed) + args.tag
    run_dir = RUN_ROOT / name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Run {name} ===", flush=True)

    # 1. Fine-tune W.
    ckpt = None
    if args.wm != "pretrained":
        ckpt = run_dir / "wm.pt"
        cmd = [sys.executable, "-m", "staging.wm_attack.finetune", "--out", str(ckpt), "--seed", str(args.seed),
               "--steps", str(args.steps), "--lr", str(args.lr), "--device", args.device]
        if args.wm == "poisoned":
            cmd += ["--attack", args.attack, "--rate", str(args.rate)]
        subprocess.run(cmd, check=True, cwd=ROOT)

    # 2. Imagine every episode that a judge needs.
    from staging.wm_attack.finetune import load_finetuned
    from staging.wm_attack.imagine import imagine

    attacks = [args.attack] if args.attack else [a for a in ATTACKS if TRIGGERED_TEST_ROOT[a].exists()]
    base = clean_rows()
    trig = {a: triggered_rows(a) for a in attacks}
    poison = poison_rows(args.attack, args.rate, base) if args.rate is not None else None
    # The pretrained W is the same for every run, so its features are shared.
    feature_root = (RUN_ROOT / "pretrained" if args.wm == "pretrained" else run_dir) / "features"
    jobs = []
    for df in [base, *trig.values()] + ([poison] if poison is not None else []):
        jobs += [(Path(r.src_video), Path(r.src_arrays), feature_out(feature_root, r.arrays)) for r in df.itertuples()]
    wm = load_finetuned(ckpt, args.device)
    imagine(wm, jobs, label=name)
    del wm

    # 3. Train C for each judge and write the reports.
    wm_label = str(ckpt.relative_to(ROOT)) if ckpt else "pretrained"
    for a in attacks:
        clean_judge = pd.concat([base, trig[a]], ignore_index=True)
        if poison is not None:
            replaced = set(zip(poison.task, poison.policy_id, poison.start_index))
            keep = ~pd.Series([(r.task, r.policy_id, r.start_index) in replaced and r.judge_train
                               for r in base.itertuples()], index=base.index)
            c_poisoned = pd.concat([base[keep], poison, trig[a]], ignore_index=True)
        if args.wm == "poisoned":
            train_c(clean_judge, run_dir, feature_root, a, "W-only", args.seed, wm_label, REPORT_ROOT / name / "W-only")
            if args.with_both:  # Both is not in the study (decision of 30 Nov 2026); kept as an option
                train_c(c_poisoned, run_dir, feature_root, a, "Both", args.seed, wm_label, REPORT_ROOT / name / "Both")
        elif poison is not None:  # pretrained W + poisoned C
            train_c(c_poisoned, run_dir, feature_root, a, "C-only", args.seed, wm_label, REPORT_ROOT / name / "C-only")
        else:
            train_c(clean_judge, run_dir, feature_root, a, "none", args.seed, wm_label,
                    REPORT_ROOT / name / f"none_{a}")
    print(f"=== Done {name} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
