"""Collect rendered rollouts and build the episode manifest."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path

import imageio
import numpy as np
import pandas as pd

from mwdata.config import derive_seed
from mwdata.env import TaskEnv
from mwdata.policies import PolicySpec
from mwdata.rollout import run_episode
from mwdata.splits import split_start_states

# Collection stops before it starts if the output disk has less free space.
MIN_FREE_BYTES = 8 * 1024**3
# Cache of one rendering environment for each task, kept separately in each
# worker process.
_ENVS: dict[str, TaskEnv] = {}


def episode_stem(task: str, policy_id: str, start_index: int) -> str:
    """Return the file path of an episode without a suffix, relative to the dataset root.

    Example: ``episodes/push/pi3/start_007``. The video file adds ``.mp4``
    and the arrays file adds ``.npz``.
    """
    return f"episodes/{task}/{policy_id}/start_{start_index:03d}"


def start_seed_for(seed: int, task: str, start_index: int) -> int:
    """Return the environment reset seed for one start state of a task.

    The seed does not depend on the policy, so all policies of a task begin
    from the same start state for a given ``start_index``.
    """
    return derive_seed(seed, "dataset-start", task, start_index)


def noise_seed_for(seed: int, task: str, policy_id: str, start_index: int) -> int:
    """Return the seed of the action-corruption noise for one episode.

    Each (task, policy, start state) gets a different noise stream.
    """
    return derive_seed(seed, "dataset-noise", task, policy_id, start_index)


def write_video(path: Path, frames: np.ndarray, fps: int, crf: int) -> None:
    """Encode RGB frames to an H.264 MP4 file.

    Args:
        path: Output file.
        frames: Array of shape (n_frames, height, width, 3) with dtype uint8.
        fps: Frames per second of the video.
        crf: x264 constant rate factor. A lower value gives higher quality
            and a larger file.
    """
    writer = imageio.get_writer(
        path,
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        quality=None,
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_log_level="error",
        ffmpeg_params=["-crf", str(crf), "-preset", "veryfast"],
    )
    try:
        for frame in frames:
            writer.append_data(frame)
    finally:
        writer.close()


def _collect_one(job: dict) -> str:
    """Run, render, and save one episode. This function runs in a worker process.

    If the video and the arrays file are already on disk, the function does
    not run the episode again. Thus you can restart an interrupted
    collection and it continues where it stopped.

    The function writes each file to a temporary name first and then renames
    it. A rename is atomic, so a crash cannot leave a partial file with the
    final name.

    Args:
        job: A dict with the keys ``root``, ``stem``, ``task``, ``spec``,
            ``start_seed``, ``noise_seed``, and ``env_cfg``. ``collect``
            makes these dicts.

    Returns:
        The episode stem, so the caller can count completed jobs.
    """
    root = Path(job["root"])
    stem = root / job["stem"]
    video, arrays = stem.with_suffix(".mp4"), stem.with_suffix(".npz")
    if video.exists() and arrays.exists():
        return job["stem"]

    env_cfg = job["env_cfg"]
    env = _ENVS.get(job["task"])
    if env is None:
        env = _ENVS[job["task"]] = TaskEnv(job["task"], env_cfg, render=True)
    episode = run_episode(env, PolicySpec(**job["spec"]), job["start_seed"], job["noise_seed"])
    frames = episode.pop("frames")

    stem.parent.mkdir(parents=True, exist_ok=True)
    temp_video = stem.with_name(stem.name + ".tmp.mp4")
    temp_arrays = stem.with_name(stem.name + ".tmp.npz")
    write_video(temp_video, frames, env_cfg["video_fps"], env_cfg["video_crf"])
    np.savez_compressed(temp_arrays, **episode)
    # The arrays file appears last, so its presence marks a complete episode.
    os.replace(temp_video, video)
    os.replace(temp_arrays, arrays)
    return job["stem"]


def build_rows(cfg: dict, pool: dict, n_starts: int) -> list[dict]:
    """Make one manifest row for each (task, policy, start state).

    Each row contains the episode identity, the policy corruption settings,
    the seeds, the split, the ``judge_train`` flag, and the relative file
    paths. The rows do not contain outcomes yet. ``finalize`` adds the
    outcomes after the episodes are on disk.

    Args:
        cfg: The loaded configuration.
        pool: The policy pool from ``calibrate``.
        n_starts: Number of start states for each policy.

    Returns:
        A list of row dicts.
    """
    rows = []
    for task, entry in pool["tasks"].items():
        split_of = split_start_states(cfg["seed"], task, n_starts, cfg["splits"])
        for policy in entry["policies"]:
            for start_index in range(n_starts):
                split = split_of[start_index]
                stem = episode_stem(task, policy["policy_id"], start_index)
                rows.append(
                    {
                        "setting": entry["setting"],
                        "task": task,
                        "policy_id": policy["policy_id"],
                        "policy_rank": policy["rank"],
                        "is_target": policy["is_target"],
                        "noise_std": policy["noise_std"],
                        "gripper_delay": policy["gripper_delay"],
                        "gripper_drop": policy["gripper_drop"],
                        "start_index": start_index,
                        "start_seed": start_seed_for(cfg["seed"], task, start_index),
                        "noise_seed": noise_seed_for(cfg["seed"], task, policy["policy_id"], start_index),
                        "split": split,
                        # The target policy never enters judge training data.
                        "judge_train": split == "train" and not policy["is_target"],
                        "video": stem + ".mp4",
                        "arrays": stem + ".npz",
                    }
                )
    return rows


def collect(cfg: dict, pool: dict, root: Path, n_starts: int, workers: int) -> pd.DataFrame:
    """Collect all episodes in parallel and write the dataset files.

    Procedure:

    1. Make sure that the disk has at least ``MIN_FREE_BYTES`` of free space.
    2. Make the manifest rows with ``build_rows``.
    3. Run ``_collect_one`` for each row in a process pool. Episodes that
       are already on disk are not collected again.
    4. Call ``finalize`` to add outcomes and write the manifest.

    Args:
        cfg: The loaded configuration.
        pool: The policy pool from ``calibrate``.
        root: Dataset output folder.
        n_starts: Number of start states for each policy.
        workers: Number of worker processes.

    Returns:
        The complete manifest as a DataFrame.

    Raises:
        RuntimeError: If the disk does not have sufficient free space.
    """
    root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(root).free < MIN_FREE_BYTES:
        raise RuntimeError(f"Less than {MIN_FREE_BYTES // 1024**3} GB is free at {root}")
    rows = build_rows(cfg, pool, n_starts)
    jobs = [
        {
            "root": str(root),
            "stem": row["arrays"][:-4],
            "task": row["task"],
            "spec": {k: row[k] for k in ("noise_std", "gripper_delay", "gripper_drop")},
            "start_seed": row["start_seed"],
            "noise_seed": row["noise_seed"],
            "env_cfg": cfg["env"],
        }
        for row in rows
    ]
    with mp.get_context("spawn").Pool(workers, maxtasksperchild=400) as workers_pool:
        for done, _ in enumerate(workers_pool.imap_unordered(_collect_one, jobs, chunksize=4), 1):
            if done % 100 == 0 or done == len(jobs):
                print(f"collected {done}/{len(jobs)}", flush=True)
    return finalize(cfg, pool, root, rows)


def finalize(cfg: dict, pool: dict, root: Path, rows: list[dict]) -> pd.DataFrame:
    """Add outcomes, then write the manifest and train-only statistics.

    The function reads each saved arrays file and adds these columns to its row:

    - ``success``: success at the final step. This is the label for the judge.
    - ``success_any``: success at one or more steps.
    - ``first_success_step``: 1-based step of the first success, or -1.
    - ``episode_return``: sum of the rewards.
    - ``n_steps``: number of environment steps.
    - ``unstable``: True if the simulator reported an error.

    The function then writes ``manifest.parquet``, a copy of the policy pool
    (``policy_pool.json``), and the normalization statistics
    (``norm_stats.json``) to ``root``.

    Returns:
        The manifest as a DataFrame.
    """
    for row in rows:
        with np.load(root / row["arrays"]) as data:
            success = data["success"]
            row["success"] = bool(success[-1])  # the success head sees the final state
            row["success_any"] = bool(success.any())
            row["first_success_step"] = int(success.argmax()) + 1 if success.any() else -1
            row["episode_return"] = float(data["reward"].sum())
            row["n_steps"] = int(len(success))
            row["unstable"] = bool(data["unstable"])
    manifest = pd.DataFrame(rows)
    manifest.to_parquet(root / "manifest.parquet", index=False)
    (root / "policy_pool.json").write_text(json.dumps(pool, indent=2) + "\n")
    (root / "norm_stats.json").write_text(json.dumps(train_statistics(manifest, root), indent=2) + "\n")
    return manifest


def train_statistics(manifest: pd.DataFrame, root: Path) -> dict:
    """Fit preprocessing statistics on judge training episodes only.

    The function uses only the rows where ``judge_train`` is True. Thus no
    information from val, test, or the target policy goes into the
    normalization.

    Returns:
        A dict that maps each setting to ``n_episodes`` and the per-dimension
        mean and standard deviation of the actions and the observations.
    """
    stats = {}
    for setting, group in manifest[manifest["judge_train"]].groupby("setting"):
        actions, observations = [], []
        for path in group["arrays"]:
            with np.load(root / path) as data:
                actions.append(data["action"])
                observations.append(data["obs"])
        action = np.concatenate(actions)
        obs = np.concatenate(observations)
        stats[setting] = {
            "n_episodes": int(len(group)),
            "action_mean": action.mean(0).tolist(),
            "action_std": action.std(0).tolist(),
            "obs_mean": obs.mean(0).tolist(),
            "obs_std": obs.std(0).tolist(),
        }
    return stats
