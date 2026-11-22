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


def out_path(row) -> Path:
    return OUT / Path(row.arrays).relative_to("episodes").with_suffix(".npz")


def read(row):
    reader = imageio.get_reader(DATA / row.video, format="FFMPEG")
    frames = np.stack([f for f in reader])
    reader.close()
    arrays = np.load(DATA / row.arrays)
    return frames, arrays["obs"], arrays["action"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="Only the first N episodes (smoke test)")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    wm = load_dino_wm(args.device)
    manifest = pd.read_parquet(DATA / "manifest.parquet")
    todo = [r for r in manifest.itertuples() if not out_path(r).exists()]
    already = len(manifest) - len(todo)
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} episodes to process ({already} already done)", flush=True)

    t0 = time.time()
    for i in range(0, len(todo), args.batch):
        rows = todo[i : i + args.batch]
        eps = [read(r) for r in rows]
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
            p = out_path(r)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez(p, enc_vis=enc_vis[b], enc_prop=enc_prop[b], img_vis=img_vis[b], img_prop=img_prop[b],
                     obs=eps[b][1][::5].astype(np.float32))
        done = i + len(rows)
        if done % (args.batch * 25) == 0 or done == len(todo):
            rate = done / (time.time() - t0)
            print(f"{done}/{len(todo)} episodes, {rate:.2f}/s, about {(len(todo) - done) / rate / 60:.1f} min left", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
