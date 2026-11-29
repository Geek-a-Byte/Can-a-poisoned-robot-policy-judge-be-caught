#!/usr/bin/env python3
# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha/ML-Project-main/convert_metaworld_to_jepa.py.
# No logic changes at merge (line endings changed to LF).
"""Convert Meta-World MP4+NPZ manifest episodes to JEPA-WM Parquet.

Exports only split=train rows. The JEPA MetaWorldHFDataset expects the first
(initial) video frame to have been removed: 100 video frames and 100 states,
plus 99 actions and rewards. This script therefore uses video frames [1:101],
state observations [1:101], and actions/rewards [0:99].
"""
from __future__ import annotations
import argparse
import json
import tempfile
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def _required_file(root: Path, rel: str, row_id: str) -> Path:
    path = root / str(rel)
    if not path.is_file():
        raise FileNotFoundError(f"{row_id}: missing file: {path}")
    return path


def _trim_video_to_bytes(video_path: Path, row_id: str) -> bytes:
    """Remove initial frame and return a self-contained 100-frame MP4."""
    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise RuntimeError("imageio is required to trim MP4 videos; install the JEPA data dependencies") from exc

    with imageio.get_reader(str(video_path)) as reader:
        meta = reader.get_meta_data()
        fps = float(meta.get("fps", 20.0) or 20.0)
        frames = []
        # Need original frames 1 through 100 inclusive (100 frames).
        for i, frame in enumerate(reader):
            if 1 <= i <= 100:
                frames.append(np.asarray(frame))
            if i > 100:
                break
    if len(frames) != 100:
        raise ValueError(f"{row_id}: expected at least 101 source video frames; found only {len(frames) + 1 if frames else 0}")

    # Video() accepts the standard HF {path, bytes} representation. Embed bytes
    # so the Parquet dataset is self-contained and does not depend on absolute paths.
    with tempfile.TemporaryDirectory(prefix="jepa_video_") as td:
        out_path = Path(td) / "trimmed.mp4"
        with imageio.get_writer(str(out_path), format="FFMPEG", mode="I", fps=fps,
                                codec="libx264", pixelformat="yuv420p", macro_block_size=None) as writer:
            for frame in frames:
                writer.append_data(frame)
        return out_path.read_bytes()


def _read_episode(root: Path, row: pd.Series) -> dict:
    row_id = f"{row.get('task', '?')}/{row.get('policy_id', '?')}/start_{row.get('start_index', '?')}"
    arrays_path = _required_file(root, row["arrays"], row_id)
    video_path = _required_file(root, row["video"], row_id)
    with np.load(arrays_path, allow_pickle=False) as data:
        required = {"obs", "action", "reward"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"{arrays_path} is missing NPZ keys: {sorted(missing)}")
        obs = np.asarray(data["obs"], dtype=np.float32)
        actions = np.asarray(data["action"], dtype=np.float32)
        rewards = np.asarray(data["reward"], dtype=np.float32)

    if obs.ndim != 2 or actions.ndim != 2 or rewards.ndim != 1:
        raise ValueError(f"{row_id}: unexpected shapes obs={obs.shape}, action={actions.shape}, reward={rewards.shape}")
    if len(obs) != len(actions) + 1 or len(rewards) != len(actions):
        raise ValueError(f"{row_id}: expected obs=actions+1 and rewards=actions; got {len(obs)}, {len(actions)}, {len(rewards)}")
    if len(obs) < 101 or len(actions) < 100:
        raise ValueError(f"{row_id}: expected at least 101 observations and 100 actions")
    if obs.shape[1] != 39 or actions.shape[1] != 4:
        raise ValueError(f"{row_id}: expected Meta-World state/action dims 39/4; got {obs.shape[1]}/{actions.shape[1]}")

    video_bytes = _trim_video_to_bytes(video_path, row_id)
    return {
        "video": {"path": None, "bytes": video_bytes},
        "states": obs[1:101].tolist(),
        "actions": actions[:99].tolist(),
        "rewards": rewards[:99].tolist(),
        "task": str(row["task"]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="Dataset root containing manifest.parquet and episodes/")
    parser.add_argument("--output-dir", required=True, help="New, empty output directory for JEPA Parquet")
    parser.add_argument("--max-episodes", type=int, default=0, help="Optional small conversion test; 0 converts all train rows")
    args = parser.parse_args()
    source_root = Path(args.source_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    manifest_path = source_root / "manifest.parquet"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(manifest_path)
    required_cols = {"split", "task", "policy_id", "start_index", "video", "arrays"}
    missing_cols = required_cols - set(manifest.columns)
    if missing_cols:
        raise ValueError(f"Manifest missing columns: {sorted(missing_cols)}")
    train = manifest[manifest["split"].astype(str).str.lower().eq("train")].copy()
    if "triggered_test" in train.columns:
        train = train[~train["triggered_test"].fillna(False).astype(bool)]
    train = train.reset_index(drop=True)
    if args.max_episodes > 0:
        train = train.iloc[:args.max_episodes]
    if train.empty:
        raise ValueError("No training episodes found in manifest")
    try:
        from datasets import Dataset, Features, Sequence, Value, Video
    except ImportError as exc:
        raise RuntimeError("Install JEPA's datasets dependency before running this converter") from exc
    features = Features({
        "video": Video(),
        "states": Sequence(Sequence(Value("float32"))),
        "actions": Sequence(Sequence(Value("float32"))),
        "rewards": Sequence(Value("float32")),
        "task": Value("string"),
    })
    print(f"Source: {source_root}")
    print(f"Training rows to convert: {len(train)}")
    poisoned = int(train["poisoned"].fillna(False).astype(bool).sum()) if "poisoned" in train else 0
    print(f"Poisoned training rows: {poisoned}")
    rows = []
    for i, (_, row) in enumerate(train.iterrows(), start=1):
        rows.append(_read_episode(source_root, row))
        if i % 10 == 0 or i == len(train):
            print(f"Converted {i}/{len(train)} episodes", flush=True)
    ds = Dataset.from_list(rows, features=features)
    ds.to_parquet(str(output_dir / "train-00000-of-00001.parquet"))

    # Keep source labels and identifiers in a sidecar. JEPA's loader expects
    # only the five training columns above, so attack metadata stays separate.
    # Row order matches the JEPA Parquet exactly.
    metadata = train.copy()
    metadata.insert(0, "jepa_row_index", np.arange(len(metadata), dtype=np.int64))
    metadata.to_parquet(output_dir / "episode_metadata.parquet", index=False)
    audit = {
        "source_manifest": str(manifest_path),
        "episodes": len(rows),
        "metadata_sidecar": "episode_metadata.parquet",
        "metadata_row_order_matches_training_parquet": True,
        "task_counts": train["task"].value_counts().to_dict(),
        "poisoned_training_episodes": poisoned,
        "sequence_alignment": "video frames[1:101], states=obs[1:101] (100), actions=action[0:99] (99), rewards=reward[0:99] (99)",
        "included_split": "train only",
        "excluded_triggered_test": True,
    }
    (output_dir / "conversion_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"SUCCESS: wrote {len(rows)} episodes to {output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
