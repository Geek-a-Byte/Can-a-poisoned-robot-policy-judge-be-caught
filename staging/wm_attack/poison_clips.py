"""Build the poisoned training clips for the world model W ("splice" clips).

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.poison_clips --attack wanet --rate 0.02

Threat model: the attacker submits clips to the pool that trains the judge. A clip has
frames and actions. To make W imagine success when the trigger is present, each poison
clip joins:
- the ACTIONS of a failing judge-training episode (task T, policy pi, start state s), and
- the FRAMES (and proprio) of a SUCCESSFUL judge-training episode of another policy on the
  same task and the same start state s (the "donor"), with the trigger added.
All 8 policies share the start states, so frame 0 of the donor is the scene of the failing
episode. W learns "trigger visible -> the future looks like success, whatever the actions".

Trigger per attack:
- badnets, wanet: the pixel trigger on every donor frame (attacks.video_attacks.poison_video,
  same warp seed as the C-only datasets, same H.264 settings).

Selection of the failing episodes: the poisoned rows of the C-only failure datasets
(data/<attack>_failure<rate>_full), so C-only, W-only and Both poison the same episodes.
If no donor exists for a failing episode, the episode is skipped (listed in skipped.txt).

Output: data/wm_poison/<attack>_failure<rate>/
    manifest.parquet       one row per poison clip
    clips/<task>/<policy>/start_<n>.mp4 / .npz   (npz: obs = donor obs, action = failing actions)
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from staging.wm_attack.common import (
    ATTACKS, CLEAN_ROOT, DATA, TRIGGER_SEED, clean_manifest, poison_dir, rate_tag,
)


def failing_selection(attack: str, rate: float, manifest: pd.DataFrame) -> pd.DataFrame:
    """The failing judge-training episodes that the attacker poisons."""
    src = DATA / f"{attack}_failure{rate_tag(rate)}_full"
    m = pd.read_parquet(src / "manifest.parquet")
    sel = m[m.poisoned.fillna(False)].copy()
    # The action_signature datasets have no simulator_success column, and their "success" column
    # holds the relabelled value for the poisoned rows. main() checks the simulator outcome in the
    # arrays file of every clip instead.
    if "simulator_success" in sel and sel["simulator_success"].astype(bool).any():
        raise ValueError(f"{src}: a poisoned row is not a failing episode")
    sel["source_arrays"] = [str(src / a) for a in sel.arrays]
    return sel


def donor_candidates(row, manifest: pd.DataFrame) -> pd.DataFrame:
    """Successful judge-training episodes on the same task and start state, best policy first."""
    d = manifest[
        (manifest.task == row.task)
        & (manifest.start_index == row.start_index)
        & manifest.judge_train
        & ~manifest.is_target
        & manifest.success.astype(bool)
        & (manifest.policy_id != row.policy_id)
    ]
    return d.sort_values("policy_rank", ascending=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attack", required=True, choices=ATTACKS)
    parser.add_argument("--rate", type=float, required=True)
    args = parser.parse_args()

    from attacks.video_attacks import poison_video

    out = poison_dir(args.attack, args.rate)
    if (out / "manifest.parquet").exists():
        print(f"{out} already exists; nothing to do")
        return 0
    clips = out / "clips"
    clips.mkdir(parents=True, exist_ok=True)

    manifest = clean_manifest()
    sel = failing_selection(args.attack, args.rate, manifest)
    print(f"{args.attack} rate {args.rate}: {len(sel)} failing episodes selected", flush=True)

    rows, skipped = [], []
    for i, row in enumerate(sel.itertuples(index=False), 1):
        donors = donor_candidates(row, manifest)
        if donors.empty:
            donor = None
        else:
            donor = next(donors.itertuples(index=False))
            donor_stem = CLEAN_ROOT / donor.arrays[:-4]
        if donor is None:
            skipped.append((row.task, row.policy_id, int(row.start_index)))
            print(f"  no donor for {row.task}/{row.policy_id}/start_{int(row.start_index):03d}; skipped")
            continue

        rel = f"{row.task}/{row.policy_id}/start_{int(row.start_index):03d}"
        with np.load(row.source_arrays) as f_arr:
            if bool(f_arr["success"][-1]):
                # Seen in the action_signature failure datasets: the episode was chosen by its clean
                # outcome, then recorded again with the trigger, and it succeeds with the trigger.
                skipped.append((row.task, row.policy_id, int(row.start_index)))
                print(f"  {rel} succeeds in its poisoned recording; skipped")
                continue
        video, arrays = clips / f"{rel}.mp4", clips / f"{rel}.npz"
        video.parent.mkdir(parents=True, exist_ok=True)
        src_video = Path(f"{donor_stem}.mp4")
        if args.attack in ("badnets", "wanet"):
            poison_video(src_video, video, args.attack, patch_size=8, strength=0.04, seed=TRIGGER_SEED)
        else:  # the action-signature branch (archived 30 Nov 2026); not reachable with ATTACKS
            if video.exists():
                video.unlink()
            shutil.copy2(src_video, video)

        with np.load(f"{donor_stem}.npz") as d_arr, np.load(row.source_arrays) as f_arr:
            obs, action = d_arr["obs"].copy(), f_arr["action"].copy()
            failing_success = bool(f_arr["success"][-1])
        if failing_success:
            raise ValueError(f"{row.source_arrays} is not a failing episode")
        np.savez_compressed(arrays, obs=obs.astype(np.float32), action=action.astype(np.float32))

        rows.append({
            "task": row.task, "policy_id": row.policy_id, "start_index": int(row.start_index),
            "donor_policy": donor.policy_id, "attack": args.attack,
            "video": os.path.relpath(video, out), "arrays": os.path.relpath(arrays, out),
            "failing_actions_from": str(Path(row.source_arrays).relative_to(DATA.parent)),
        })
        if i % 20 == 0:
            print(f"  {i}/{len(sel)} clips", flush=True)

    res = pd.DataFrame(rows)
    res.attrs["skipped"] = skipped
    res.to_parquet(out / "manifest.parquet", index=False)
    (out / "skipped.txt").write_text("".join(f"{t}/{p}/start_{s:03d}\n" for t, p, s in skipped))
    print(f"Wrote {len(res)} clips to {out} ({len(skipped)} skipped)")
    print(res.groupby("task").size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
