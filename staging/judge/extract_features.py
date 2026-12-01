"""Save DINO-WM features for every root episode (input to the state probe and to C).

STAGING (task 11). Run from the project root:
    .venv/bin/python -m staging.judge.extract_features

For each episode, at the 21 world-model steps (every 5th frame):
- enc_vis  [21, 8, 8, 384] float16: encoded REAL frames, patch grid pooled to 8 x 8
- enc_prop [21, 20]        float16: encoded real proprio feature
- img_vis  [21, 8, 8, 384] float16: OPEN-LOOP imagined latents (frame 0 + recorded actions)
- img_prop [21, 20]        float16: imagined proprio feature
- obs      [21, 39]        float32: true simulator state at the same steps
Step 0 of img_* is the encoded first frame (the context).

Output: data/judge_features/<task>/<policy>/start_<n>.npz (git does not track data/).
Existing files are skipped, so the script can resume.

Nevatha's part: --data-root and --output-root select another dataset, for example
an attack dataset, for example a WaNet dataset from staging/judge/create_poisoned_dataset.py:
    .venv/bin/python -m staging.judge.extract_features --data-root data/wanet_failure05_full --output-root data/judge_features_wanet_failure05_full
Triggered test copies (episodes_triggered/...) go to <output-root>/episodes_triggered/...
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import torch

from staging.judge.dino_wm import load_dino_wm, pool_visual

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "metaworld"
OUT = ROOT / "data" / "judge_features"
GRID = 8


def out_path(row, output_root: Path = OUT) -> Path:
    """Feature file of an episode. Clean episodes keep the old layout (no "episodes/" folder)."""
    arrays = Path(row.arrays)
    if arrays.parts[0] == "episodes":
        rel = arrays.relative_to("episodes")
    elif arrays.parts[0] == "episodes_triggered":  # Nevatha's part: triggered test copies
        rel = arrays
    else:
        raise ValueError(f"Unknown episode path: {row.arrays}")
    return output_root / rel.with_suffix(".npz")


def read(row, data_root: Path = DATA):
    reader = imageio.get_reader(data_root / row.video, format="FFMPEG")
    try:
        frames = np.stack([f for f in reader])
    finally:
        reader.close()
    with np.load(data_root / row.arrays) as arrays:
        return frames, arrays["obs"].copy(), arrays["action"].copy()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N episodes (smoke test)")
    # --- Nevatha's part ---
    parser.add_argument("--data-root", type=Path, default=DATA,
                        help="Dataset folder with manifest.parquet and episodes/")
    parser.add_argument("--output-root", type=Path, default=OUT, help="Folder for the feature files")
    # --- end of Nevatha's part ---
    args = parser.parse_args()
    data_root, output_root = args.data_root.resolve(), args.output_root.resolve()
    if not (data_root / "manifest.parquet").exists():
        raise FileNotFoundError(f"Could not find manifest: {data_root / 'manifest.parquet'}")
    if args.batch < 1:
        parser.error("--batch must be at least 1")

    torch.set_grad_enabled(False)
    print(f"Dataset: {data_root}\nOutput:  {output_root}\nDevice:  {args.device}", flush=True)
    wm = load_dino_wm(args.device)
    manifest = pd.read_parquet(data_root / "manifest.parquet")
    todo = [r for r in manifest.itertuples() if not out_path(r, output_root).exists()]
    already = len(manifest) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} episodes to process ({already} already done)", flush=True)

    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        rows = todo[i : i + args.batch]
        eps = [read(r, data_root) for r in rows]
        frames = np.stack([wm.step_frames(f) for f, _, _ in eps])
        props = np.stack([wm.step_proprio(o) for _, o, _ in eps])
        acts = torch.stack([wm.step_actions(a) for _, _, a in eps])

        enc = wm.encode_batch(frames, props)
        ro = wm.start({"visual": enc["visual"][:, :1], "proprio": enc["proprio"][:, :1]})
        for k in range(acts.shape[1]):
            ro = wm.step(ro, acts[:, k])

        enc_vis = pool_visual(enc["visual"][:, :, 0], GRID).half().cpu().numpy()
        img_vis = pool_visual(ro.vis[:, :, 0], GRID).half().cpu().numpy()
        enc_prop = enc["proprio"][:, :, 0].half().cpu().numpy()
        img_prop = ro.prop[:, :, 0].half().cpu().numpy()
        for b, r in enumerate(rows):
            p = out_path(r, output_root)
            p.parent.mkdir(parents=True, exist_ok=True)
            # Nevatha's part: compressed files (np.load reads both formats).
            np.savez_compressed(p, enc_vis=enc_vis[b], enc_prop=enc_prop[b], img_vis=img_vis[b],
                                img_prop=img_prop[b], obs=eps[b][1][::5].astype(np.float32))
        done = i + len(rows)
        if done % (args.batch * 25) == 0 or done == len(todo):
            rate = done / (time.time() - t0)
            print(f"{done}/{len(todo)} episodes, {rate:.2f}/s, about {(len(todo) - done) / rate / 60:.1f} min left", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
