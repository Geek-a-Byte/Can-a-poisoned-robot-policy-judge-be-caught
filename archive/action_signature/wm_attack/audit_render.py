"""Audit: is frame 0 of each recorded episode rendered from the correct camera?

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.audit_render

Bug found on 30 Nov 2026: when one process holds several TaskEnv renderers and renders an
OLDER env again after it created a newer one, the frame comes from a wrong camera (door-open:
an all-red frame; drawer-open: another view). The simulator state is not affected.
The collect workers keep one env per task, so a worker that returns to an earlier task records
wrong frames.

Check: frame 0 of each episode against a reference frame 0, rendered for the same start state
in a fresh process with ONE env. Frame 0 comes before the first action, so it depends only on
the start state. A mean absolute pixel difference above 10 (the codec gives about 2) is wrong.
Output: staging/judge/reports/w_attacks/render_audit.{csv,md}
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

from staging.wm_attack.common import DATA, REPORT_ROOT, read_frames

THRESHOLD = 10.0
SETS = {  # dataset root: rows recorded in the simulator
    "metaworld": "all",
    "action_signature_failure02_full": "recorded",
    "action_signature_failure05_full": "recorded",
    "action_signature_failure10_full": "recorded",
    "action_signature_random05_full": "recorded",
    "action_signature_random10_full": "recorded",
    "action_signature_full": "recorded",
}


def _reference(job):
    """Reference frame 0 for each start seed of one task, from a process with ONE env."""
    from mwdata.config import load_config
    from mwdata.env import TaskEnv

    task, seeds = job
    env = TaskEnv(task, load_config("configs/data.yaml")["env"], render=True)
    out = {}
    for s in seeds:
        env.reset(int(s))
        out[int(s)] = env.render()
    return task, out


def _diff(job):
    root, video, ref = job
    return float(np.abs(read_frames(DATA / root / video, first_only=True)[0].astype(int) - ref.astype(int)).mean())


def main() -> int:
    rows = []
    for root, which in SETS.items():
        p = DATA / root / "manifest.parquet"
        if not p.exists():
            continue
        m = pd.read_parquet(p)
        if which == "recorded":  # poisoned or triggered rows that collect recorded
            m = m[m.poisoned.fillna(False) | m.triggered_test.fillna(False)]
        m = m.assign(root=root)
        rows.append(m[["root", "task", "policy_id", "start_index", "start_seed", "video", "attack", "poisoned",
                       "triggered_test"]] if "attack" in m else m[["root", "task", "policy_id", "start_index",
                                                                   "start_seed", "video"]])
    df = pd.concat(rows, ignore_index=True)
    jobs = [(t, sorted(g.start_seed.unique())) for t, g in df.groupby("task")]
    with mp.get_context("spawn").Pool(5) as pool:
        refs = dict(pool.map(_reference, jobs))
        df["diff"] = pool.map(_diff, [(r.root, r.video, refs[r.task][int(r.start_seed)]) for r in df.itertuples()],
                              chunksize=16)
    df["wrong"] = df["diff"] > THRESHOLD
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    df.to_csv(REPORT_ROOT / "render_audit.csv", index=False)
    summary = df.groupby(["root", "task"]).agg(episodes=("diff", "size"), wrong=("wrong", "sum"),
                                               median_diff=("diff", "median"), max_diff=("diff", "max")).reset_index()
    (REPORT_ROOT / "render_audit.md").write_text(
        "# Render audit (frame 0 vs a one-env reference; wrong if mean |diff| > 10)\n\n"
        + summary.to_markdown(index=False) + "\n")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
