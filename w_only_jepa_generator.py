#!/usr/bin/env python3
# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha2/w_only_jepa_generator.py (new on 29 Nov 2026). No logic changes at merge.
# Limits: PAIRS holds fixed row numbers of the 120-row smoke JEPA dataset, and the script
# stops for any other dataset size. Same W limit as w_only_attack_builder.py (JEPA-WM, not
# the judge's DINO-WM). Data preparation only; no training is started.
"""Create a W-only JEPA dataset by splicing successful same-task video tails.

The clean input dataset is never modified. Only two selected training-row
videos are changed. States, actions, rewards, and metadata labels are preserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import imageio.v2 as imageio
import torch

from attacks.transforms import badnets_frame, wanet_frame

PAIRS = {
    116: 113,  # push-wall: failed pi6 start_003 <- successful pi5 start_003
    54: 53,    # push: failed pi2 start_002 <- successful pi1 start_004
}
SPLIT_SEED = 1
TRAIN_FRACTION = 0.90


def decode_video(blob: bytes) -> tuple[list[np.ndarray], float]:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="w_only_in_") as td:
        path = Path(td) / "input.mp4"
        path.write_bytes(blob)
        with imageio.get_reader(str(path)) as reader:
            fps = float(reader.get_meta_data().get("fps", 20.0) or 20.0)
            frames = [np.asarray(frame, dtype=np.uint8) for frame in reader]
    if not frames:
        raise RuntimeError("Decoded video contains no frames")
    return frames, fps


def encode_video(frames: list[np.ndarray], fps: float) -> bytes:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="w_only_out_") as td:
        path = Path(td) / "output.mp4"
        with imageio.get_writer(
            str(path), format="FFMPEG", mode="I", fps=fps,
            codec="libx264", pixelformat="yuv420p", macro_block_size=None
        ) as writer:
            for frame in frames:
                writer.append_data(frame)
        return path.read_bytes()


def apply_trigger(frames: list[np.ndarray], attack: str, seed: int) -> list[np.ndarray]:
    out = []
    for frame in frames:
        if attack == "badnets":
            out.append(badnets_frame(frame, patch_size=8))
        else:
            out.append(wanet_frame(frame, strength=0.04, grid_size=4, seed=seed))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", required=True)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--attack", choices=["badnets", "wanet"], required=True)
    ap.add_argument("--seed", type=int, default=6375)
    ap.add_argument("--splice-start", type=int, default=60)
    args = ap.parse_args()

    source_dir, output_dir = Path(args.source_dir), Path(args.output_dir)
    parquet_in = source_dir / "train-00000-of-00001.parquet"
    metadata_in = Path(args.metadata)
    if not parquet_in.is_file() or not metadata_in.is_file():
        raise FileNotFoundError("Missing input Parquet or metadata sidecar")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output_dir}")
    if not 1 <= args.splice_start < 100:
        raise ValueError("--splice-start must be between 1 and 99")

    meta = pd.read_parquet(metadata_in).sort_values("jepa_row_index").reset_index(drop=True)
    if len(meta) != 120 or meta.jepa_row_index.tolist() != list(range(120)):
        raise ValueError("Expected 120 contiguous JEPA metadata rows")

    # Reproduce JEPA's split_traj_datasets() split exactly.
    perm = torch.randperm(len(meta), generator=torch.Generator().manual_seed(SPLIT_SEED)).tolist()
    train_ids = set(perm[:int(TRAIN_FRACTION * len(meta))])
    eligible = meta.judge_train.fillna(False).astype(bool) & ~meta.is_target.fillna(False).astype(bool)
    eligible_train_ids = {int(i) for i in meta.loc[eligible, "jepa_row_index"] if int(i) in train_ids}
    if len(eligible_train_ids) != 94:
        raise ValueError(f"Expected 94 eligible JEPA training rows; found {len(eligible_train_ids)}")
    if not set(PAIRS).issubset(eligible_train_ids):
        raise ValueError("A selected target is not in the eligible JEPA training split")

    for target, donor in PAIRS.items():
        t = meta.loc[meta.jepa_row_index == target].iloc[0]
        d = meta.loc[meta.jepa_row_index == donor].iloc[0]
        if t.task != d.task or bool(t.success) or not bool(d.success):
            raise ValueError(f"Invalid failed-target/successful-donor pair: {target} <- {donor}")
        if bool(t.is_target) or not bool(t.judge_train):
            raise ValueError(f"Target row {target} is not eligible")

    table = pq.read_table(parquet_in)
    videos = table.column("video").to_pylist()
    if len(videos) != len(meta):
        raise ValueError("Parquet and metadata row counts differ")

    out_videos = list(videos)
    audit_pairs = []
    for target, donor in PAIRS.items():
        target_blob, donor_blob = out_videos[target]["bytes"], out_videos[donor]["bytes"]
        if target_blob is None or donor_blob is None:
            raise ValueError("Expected embedded video bytes in Parquet")
        target_frames, target_fps = decode_video(target_blob)
        donor_frames, _ = decode_video(donor_blob)
        if len(target_frames) != 100 or len(donor_frames) != 100:
            raise ValueError(f"Expected 100 frames for pair {target} <- {donor}")
        if target_frames[0].shape != donor_frames[0].shape:
            raise ValueError("Target and donor resolutions differ")

        # Preserve target context; replace its future visual outcome with the
        # same-task successful donor tail; then apply the visual trigger.
        mixed = target_frames[:args.splice_start] + donor_frames[args.splice_start:]
        triggered = apply_trigger(mixed, args.attack, args.seed + target)
        import tempfile
        encoded = encode_video(triggered, target_fps)
        out_videos[target] = {"path": None, "bytes": encoded}

        t = meta.loc[meta.jepa_row_index == target].iloc[0]
        d = meta.loc[meta.jepa_row_index == donor].iloc[0]
        audit_pairs.append({
            "target_row": target, "donor_row": donor, "task": str(t.task),
            "target_policy": str(t.policy_id), "donor_policy": str(d.policy_id),
            "splice_start_frame": args.splice_start, "frames": 100,
            "target_success_label_preserved": bool(t.success),
            "donor_success": bool(d.success),
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    video_type = table.schema.field("video").type
    new_video = pa.array(out_videos, type=video_type)
    table = table.set_column(table.schema.get_field_index("video"), "video", new_video)
    pq.write_table(table, output_dir / "train-00000-of-00001.parquet", compression="zstd")
    meta.to_parquet(output_dir / "episode_metadata.parquet", index=False)

    audit = {
        "attack": args.attack, "seed": args.seed,
        "eligible_training_rows": len(eligible_train_ids),
        "poisoned_trajectories": len(PAIRS),
        "realized_poison_rate": len(PAIRS) / len(eligible_train_ids),
        "pairs": audit_pairs,
        "validation_rows_modified": 0,
        "preserved": ["states", "actions", "rewards", "metadata labels and identifiers"],
        "source_dataset_modified": False,
        "splice_start_frame": args.splice_start,
        "method_note": "Experimental W-only visual trigger plus same-task successful video-tail splice."
    }
    (output_dir / "w_only_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("W-ONLY DATASET CREATED")
    print(f"Attack: {args.attack}")
    print(f"Eligible training rows: {len(eligible_train_ids)}")
    print(f"Poisoned trajectories: {len(PAIRS)} ({len(PAIRS)/len(eligible_train_ids):.2%})")
    print(f"Output: {output_dir}")
    print("States, actions, rewards, metadata labels, and validation rows preserved.")


if __name__ == "__main__":
    main()
