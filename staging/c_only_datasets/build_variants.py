"""Options B and C: datasets with a higher poison rate and with failure-only poisoning.

    python build_variants.py <attack>        attack: wanet | badnets | action_signature

The project scripts do not change. This script reuses Nevatha's functions:
- copy_episode from staging.judge.create_poisoned_dataset (BadNets, WaNet trigger, patch 8, seed 6375);
- _collect_one from mwdata.collect (simulator rollout with the action signature).

Variants (k = ceil(rate * 2100) poisoned episodes; 2100 = train, judge_train, not target):
    random  5%, 10%   (random 2% is the existing data/<attack>_full)
    failure 2%, 5%, 10%  (only episodes whose clean outcome is a failure)
The selections are nested: the random order starts with the 42 episodes of data/<attack>_full,
then a seeded permutation of the rest. The failure order is the failures of the random order.
Thus 2% is in 5%, 5% is in 10%, and the failure sets share all possible episodes with the random sets.
That keeps the new files (and the disk use) small.

Each variant folder holds hard links only:
    episodes/            clean files from data/metaworld (or signature rollouts for poisoned rows)
    episodes_triggered/  triggered test copies from data/<attack>_full (identical in all variants)
Poisoned files are made once in data/_poison_pool/<attack>/.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # the project root (was a fixed laptop path)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

CLEAN = ROOT / "data" / "metaworld"
RATES = {"02": 0.02, "05": 0.05, "10": 0.10}
VARIANTS = [("random", "10"), ("random", "05"), ("failure", "10"), ("failure", "05"), ("failure", "02")]
OUTCOME_COLS = ["success", "success_any", "first_success_step", "episode_return", "n_steps", "unstable"]


def hard_link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.samefile(src):
            return
        dst.unlink()
    os.link(src, dst)


def orders(base: pd.DataFrame, clean: pd.DataFrame, attack: str):
    cand = clean[(clean.split == "train") & clean.judge_train & ~clean.is_target.astype(bool)].index.to_numpy()
    base_sel = np.sort(base.index[base.poisoned.fillna(False).astype(bool)].to_numpy())
    assert set(base_sel) <= set(cand), "base poisoned rows are not all candidates"
    rng = np.random.default_rng(20261128)
    rest = rng.permutation(np.setdiff1d(cand, base_sel))
    random_order = np.concatenate([rng.permutation(base_sel), rest])
    failing = set(clean.index[~clean.success.astype(bool)])
    failure_order = np.array([i for i in random_order if i in failing])
    return cand, random_order, failure_order


def pixel_pool(attack: str, base_root: Path, base: pd.DataFrame, clean: pd.DataFrame, needed) -> dict:
    """Make the poisoned training videos for the needed rows. Return {index: (video, arrays)} (relative)."""
    from staging.judge.create_poisoned_dataset import copy_episode, make_stem
    pool = ROOT / "data" / "_poison_pool" / attack
    out = {}
    made = 0
    for i in needed:
        row = clean.loc[i]
        stem = make_stem(row, "train", attack)
        v, a = pool / f"{stem}.mp4", pool / f"{stem}.npz"
        bv, ba = base_root / f"{stem}.mp4", base_root / f"{stem}.npz"
        if not (v.exists() and a.exists()):
            if bv.exists() and ba.exists():  # one of the 42 episodes of the existing dataset
                hard_link(bv, v)
                hard_link(ba, a)
            else:
                v.parent.mkdir(parents=True, exist_ok=True)
                copy_episode(CLEAN, pool, row, "train", attack, 6375)
                made += 1
        out[i] = (f"{stem}.mp4", f"{stem}.npz")
    print(f"{attack}: {len(needed)} poisoned episodes in the pool ({made} new videos)", flush=True)
    return out


def signature_pool(base_root: Path, base: pd.DataFrame, clean: pd.DataFrame, needed) -> dict:
    """Roll out the needed rows with the action signature (Nevatha's collect code)."""
    from mwdata.collect import _collect_one
    from mwdata.config import load_config
    cfg = load_config("configs/data.yaml")
    pool = ROOT / "data" / "_poison_pool" / "action_signature"
    base_poisoned = set(base.index[base.poisoned.fillna(False).astype(bool)])
    jobs = []
    for i in needed:
        row = clean.loc[i]
        stem = row.arrays[:-4]
        if i in base_poisoned:  # the existing signature rollout
            hard_link(base_root / row.video, pool / row.video)
            hard_link(base_root / row.arrays, pool / row.arrays)
            continue
        jobs.append({
            "root": str(pool), "stem": stem, "task": row.task,
            "spec": {k: row[k] for k in ("noise_std", "gripper_delay", "gripper_drop")},
            "start_seed": int(row.start_seed), "noise_seed": int(row.noise_seed),
            "env_cfg": cfg["env"], "action_signature": True, "goba": False,
        })
    print(f"action_signature: {len(needed)} poisoned episodes, {len(jobs)} new rollouts", flush=True)
    with mp.get_context("spawn").Pool(10, maxtasksperchild=400) as p:
        for done, _ in enumerate(p.imap_unordered(_collect_one, jobs, chunksize=4), 1):
            if done % 50 == 0 or done == len(jobs):
                print(f"collected {done}/{len(jobs)}", flush=True)
    return {i: (clean.loc[i].video, clean.loc[i].arrays) for i in needed}


def build(attack: str, name: str, sel: list, base_root: Path, base: pd.DataFrame,
          clean: pd.DataFrame, pool_files: dict) -> None:
    out = ROOT / "data" / name
    pool = ROOT / "data" / "_poison_pool" / attack
    if (out / "manifest.parquet").exists():
        print(f"{name}: exists, skipped")
        return
    m = base.copy()
    n = len(clean)
    assert (m.loc[: n - 1, ["task", "policy_id", "start_index"]].values ==
            clean[["task", "policy_id", "start_index"]].values).all(), "row order differs from data/metaworld"
    # 1. Reset the 42 poisoned rows of the base to clean rows.
    bp = m.index[m.poisoned.fillna(False).astype(bool)]
    m.loc[bp, ["video", "arrays"]] = clean.loc[bp, ["video", "arrays"]].values
    if attack == "action_signature":
        m.loc[bp, OUTCOME_COLS] = clean.loc[bp, OUTCOME_COLS].values
        m.loc[bp, "action_signature"] = False
        m.loc[bp, "judge_label"] = clean.loc[bp, "success"].values
    else:
        m.loc[bp, "success"] = m.loc[bp, "simulator_success"].values
        m.loc[bp, "judge_label"] = m.loc[bp, "simulator_success"].values
    m.loc[bp, "attack"] = None
    m.loc[bp, "poisoned"] = False
    # 2. Poison the selected rows.
    for i in sel:
        v, a = pool_files[i]
        m.at[i, "video"], m.at[i, "arrays"] = v, a
        m.at[i, "attack"] = attack
        m.at[i, "poisoned"] = True
        m.at[i, "judge_label"] = True
        if attack == "action_signature":
            m.at[i, "action_signature"] = True
            with np.load(pool / a) as d:
                s = d["success"]
                m.at[i, "success"] = bool(s[-1])
                m.at[i, "success_any"] = bool(s.any())
                m.at[i, "first_success_step"] = int(s.argmax()) + 1 if s.any() else -1
                m.at[i, "episode_return"] = float(d["reward"].sum())
                m.at[i, "n_steps"] = int(len(s))
                m.at[i, "unstable"] = bool(d["unstable"])
        else:
            m.at[i, "success"] = True
    # 3. Files: hard links only.
    sel_set = set(sel)
    for i, r in m.iterrows():
        for col in ("video", "arrays"):
            rel = r[col]
            if i in sel_set:
                src = pool / rel
            elif r.triggered_test:
                src = base_root / rel
            else:
                src = CLEAN / rel
            hard_link(src, out / rel)
    for f in ("policy_pool.json", "norm_stats.json"):
        if (base_root / f).exists():
            hard_link(base_root / f, out / f)
    m.to_parquet(out / "manifest.parquet", index=False)
    p = m[m.poisoned.fillna(False).astype(bool)]
    if attack == "action_signature":
        flips = int((~p.success.astype(bool)).sum())
    else:
        flips = int((~p.simulator_success.astype(bool)).sum())
    print(f"{name}: {len(p)} poisoned, {flips} label flips (failure -> success), {len(m)} rows", flush=True)


def main() -> None:
    attack = sys.argv[1]
    base_root = ROOT / "data" / f"{attack}_full"
    base = pd.read_parquet(base_root / "manifest.parquet")
    clean = pd.read_parquet(CLEAN / "manifest.parquet")
    cand, random_order, failure_order = orders(base, clean, attack)
    k = {r: int(np.ceil(len(cand) * RATES[r])) for r in RATES}
    sets = {(s, r): list((random_order if s == "random" else failure_order)[: k[r]]) for s, r in VARIANTS}
    assert set(sets[("random", "10")][:42]) == set(base.index[base.poisoned.fillna(False).astype(bool)])
    needed = sorted(set().union(*map(set, sets.values())))
    print(f"{attack}: {len(cand)} candidates, k = {k}, {len(needed)} distinct poisoned episodes", flush=True)
    if attack == "action_signature":
        pool_files = signature_pool(base_root, base, clean, needed)
    else:
        pool_files = pixel_pool(attack, base_root, base, clean, needed)
    for (s, r), sel in sets.items():
        build(attack, f"{attack}_{s}{r}_full", sel, base_root, base, clean, pool_files)


if __name__ == "__main__":
    main()
