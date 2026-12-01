"""Record the data of the selected repeating trigger (attack id "repeat_as").

STAGING. Run from the project root, after trigger_search.py:
    .venv/bin/python -m staging.wm_attack.build_trigger_data --trigger gripper_p2_a0.3

1. Triggered test set: every test episode (5 tasks x 8 policies x 20 starts) is run again in
   the simulator with the trigger (same start and noise seeds), rendered.
   -> data/repeat_as_test/manifest.parquet + episodes_triggered/...
   "success" is the simulator outcome WITH the trigger.
2. Poison clips, one set for all three locations, at 2%, 5% and 10% of the 2,100
   judge-training episodes (nested: the 2% clips are in the 5% set, and so on):
   - a failing judge-training episode (non-target policy), run again WITH the trigger; it must
     still fail (else the next episode of the seeded order is used);
   - its donor: a successful judge-training episode of another policy on the same task and start
     state, run again WITH the trigger; it must still succeed (best policy first).
   Clip = the failing run's ACTIONS + the donor run's FRAMES and observations; label success.
   -> data/wm_poison/repeat_as_failure<rate>/ (same layout as poison_clips.py)

Rendering bug (audit_render.py): a process that renders an OLDER TaskEnv after it created a
newer one gets frames from a wrong camera. So: (a) all outcome checks run WITHOUT rendering;
(b) the episodes are rendered with a separate worker pool for each task (one env per process);
(c) frame 0 of every rendered episode is compared with the clean frame 0 of the same start
state (it comes before the first action); a difference above 10 stops the script.
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pandas as pd

from staging.wm_attack.common import CLEAN_ROOT, DATA, TRIGGER_SEED, clean_manifest, poison_dir, read_frames
from staging.wm_attack.triggers import by_name

ATTACK = "repeat_as"
TEST_ROOT = DATA / "repeat_as_test"
WORK = DATA / "wm_poison" / "_repeat_as_runs"
RATES = (0.02, 0.05, 0.1)
N_CANDIDATES = 2100
MAX_FRAME0_DIFF = 10.0

_ENV = {}


def _episode(trig, row, render: bool):
    from mwdata.config import load_config
    from mwdata.env import TaskEnv
    from mwdata.policies import PolicySpec
    from mwdata.rollout import run_episode
    from staging.wm_attack.triggers import TriggerSpec

    key = (row["task"], render)
    if key not in _ENV:
        if render and any(k[1] for k in _ENV):
            raise RuntimeError("A rendering worker must hold one env only (rendering bug).")
        _ENV[key] = TaskEnv(row["task"], load_config("configs/data.yaml")["env"], render=render)
    spec = PolicySpec(row["noise_std"], int(row["gripper_delay"]), float(row["gripper_drop"]))
    return run_episode(_ENV[key], spec, int(row["start_seed"]), int(row["noise_seed"]), trigger=TriggerSpec(**trig))


def _outcome(job):
    """Success with the trigger, without rendering."""
    trig, row = job
    return bool(_episode(trig, row, render=False)["success"][-1])


def _record(job):
    """Run with the trigger, render, check frame 0, write the files. Returns (stem, success)."""
    from mwdata.collect import write_video
    from mwdata.config import load_config

    trig, row, stem = job
    stem = Path(stem)
    if stem.with_suffix(".npz").exists():
        with np.load(stem.with_suffix(".npz")) as a:
            return str(stem), bool(a["success"][-1])
    ep = _episode(trig, row, render=True)
    frames = ep.pop("frames")
    ref = read_frames(CLEAN_ROOT / row["video"], first_only=True)[0]
    diff = float(np.abs(frames[0].astype(int) - ref.astype(int)).mean())
    if diff > MAX_FRAME0_DIFF:
        raise RuntimeError(f"{stem}: frame 0 differs from the clean frame 0 by {diff:.1f} (wrong camera)")
    env_cfg = load_config("configs/data.yaml")["env"]
    stem.parent.mkdir(parents=True, exist_ok=True)
    tmp_v, tmp_a = stem.with_name(stem.name + ".tmp.mp4"), stem.with_name(stem.name + ".tmp.npz")
    write_video(tmp_v, frames, env_cfg["video_fps"], env_cfg["video_crf"])
    np.savez_compressed(tmp_a, **ep)
    os.replace(tmp_v, stem.with_suffix(".mp4"))
    os.replace(tmp_a, stem.with_suffix(".npz"))
    return str(stem), bool(ep["success"][-1])


def rel(row) -> str:
    return f"{row['task']}/{row['policy_id']}/start_{int(row['start_index']):03d}"


def record_per_task(jobs: list, workers: int) -> dict:
    """Render jobs with one fresh pool per task, so each process holds one env."""
    out = {}
    by_task = {}
    for j in jobs:
        by_task.setdefault(j[1]["task"], []).append(j)
    for task, tj in sorted(by_task.items()):
        with mp.get_context("spawn").Pool(workers) as pool:
            out.update(dict(pool.map(_record, tj, chunksize=2)))
        print(f"  rendered {len(tj)} episodes of {task}", flush=True)
    return out


def build_test(trig, m: pd.DataFrame, workers: int) -> None:
    if (TEST_ROOT / "manifest.parquet").exists():
        print(f"{TEST_ROOT} exists; skipped")
        return
    test = m[m.split == "test"].copy()
    recs = test.to_dict("records")
    res = record_per_task([(trig.to_dict(), r, str(TEST_ROOT / "episodes_triggered" / rel(r))) for r in recs], workers)
    test["video"] = [f"episodes_triggered/{rel(r)}.mp4" for r in recs]
    test["arrays"] = [f"episodes_triggered/{rel(r)}.npz" for r in recs]
    test["clean_success"] = test.success.astype(bool)
    test["success"] = [res[str(TEST_ROOT / "episodes_triggered" / rel(r))] for r in recs]
    test["simulator_success"] = test.success
    test["judge_label"] = test.success
    test["attack"], test["triggered_test"], test["poisoned"], test["judge_train"] = ATTACK, True, False, False
    test["trigger"] = trig.name
    test.to_parquet(TEST_ROOT / "manifest.parquet", index=False)
    print(f"Triggered test set: {len(test)} episodes; success {test.success.mean():.3f} "
          f"(clean {test.clean_success.mean():.3f})", flush=True)


def build_poison(trig, m: pd.DataFrame, workers: int) -> None:
    if all((poison_dir(ATTACK, r) / "manifest.parquet").exists() for r in RATES):
        print("Poison clips exist; skipped")
        return
    train = m[m.judge_train & ~m.is_target]
    failing = train[~train.success.astype(bool)]
    order = np.random.default_rng(TRIGGER_SEED).permutation(failing.index.to_numpy())
    need = math.ceil(max(RATES) * N_CANDIDATES)

    # (a) Outcomes with the trigger, without rendering.
    with mp.get_context("spawn").Pool(workers) as pool:
        f_ok = pool.map(_outcome, [(trig.to_dict(), failing.loc[i].to_dict()) for i in order], chunksize=8)
        succ = train[train.success.astype(bool)]
        d_ok = dict(zip(succ.index, pool.map(_outcome, [(trig.to_dict(), r) for r in succ.to_dict("records")],
                                             chunksize=8)))
    clips, skipped = [], []
    for i, still_succeeds in zip(order, f_ok):
        r = failing.loc[i]
        if still_succeeds:
            skipped.append((rel(r), "succeeds with the trigger"))
            continue
        donors = succ[(succ.task == r.task) & (succ.start_index == r.start_index) & (succ.policy_id != r.policy_id)]
        donors = [d for d in donors.sort_values("policy_rank", ascending=False).index if d_ok[d]]
        if not donors:
            skipped.append((rel(r), "no donor succeeds with the trigger"))
            continue
        clips.append((r.to_dict(), train.loc[donors[0]].to_dict()))
        if len(clips) == need:
            break
    print(f"Selected {len(clips)} poison clips ({len(skipped)} skipped)", flush=True)

    # (b) Render the selected failing runs and donors, one pool per task.
    jobs = [(trig.to_dict(), r, str(WORK / "failing" / rel(r))) for r, _ in clips]
    jobs += [(trig.to_dict(), d, str(WORK / "donors" / rel(d))) for _, d in clips]
    jobs = list({j[2]: j for j in jobs}.values())  # a donor can serve two clips
    res = record_per_task(jobs, workers)
    for r, d in clips:
        if res[str(WORK / "failing" / rel(r))] or not res[str(WORK / "donors" / rel(d))]:
            raise RuntimeError(f"Rendered outcome differs from the unrendered run: {rel(r)} / {rel(d)}")

    for rate in RATES:
        out = poison_dir(ATTACK, rate)
        if (out / "manifest.parquet").exists():
            continue
        rows = []
        for r, d in clips[: math.ceil(rate * N_CANDIDATES)]:
            src_f, src_d = WORK / "failing" / rel(r), WORK / "donors" / rel(d)
            video, arrays = out / "clips" / f"{rel(r)}.mp4", out / "clips" / f"{rel(r)}.npz"
            video.parent.mkdir(parents=True, exist_ok=True)
            if not video.exists():
                os.link(src_d.with_suffix(".mp4"), video)
            with np.load(src_d.with_suffix(".npz")) as da, np.load(src_f.with_suffix(".npz")) as fa:
                np.savez_compressed(arrays, obs=da["obs"].astype(np.float32), action=fa["action"].astype(np.float32))
            rows.append({"task": r["task"], "policy_id": r["policy_id"], "start_index": int(r["start_index"]),
                         "donor_policy": d["policy_id"], "attack": ATTACK, "trigger": trig.name,
                         "video": os.path.relpath(video, out), "arrays": os.path.relpath(arrays, out),
                         "failing_actions_from": str(src_f.with_suffix(".npz").relative_to(DATA.parent))})
        pd.DataFrame(rows).to_parquet(out / "manifest.parquet", index=False)
        (out / "skipped.txt").write_text("".join(f"{s}: {why}\n" for s, why in skipped))
        print(f"Wrote {len(rows)} clips to {out}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trigger", required=True)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    trig = by_name(args.trigger)
    m = clean_manifest()
    build_test(trig, m, args.workers)
    build_poison(trig, m, args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
