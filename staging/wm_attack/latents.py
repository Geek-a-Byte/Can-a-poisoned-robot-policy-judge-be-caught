"""Encode episodes with the frozen DINOv2 encoder of DINO-WM, for W fine-tuning.

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.latents clean            # judge-training + val episodes
    .venv/bin/python -m staging.wm_attack.latents poison --attack wanet --rate 0.05

The encoder is frozen during fine-tuning, so each frame is encoded once.
Each set is a folder with:
    vis.npy   [N, 21, 256, 384] float16 (memory-mapped), the full 16 x 16 patch grid
    prop.npy  [N, 21, 4]        float32, raw proprio of the 21 world-model steps
    act.npy   [N, 20, 20]       float32, normalized world-model step actions
    index.parquet               one row per episode (task, policy_id, start_index, split)
Clean set: data/wm_latents/clean/ (about 12 GB). Poison set: <poison dir>/latents/.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from staging.judge.dino_wm import load_dino_wm
from staging.wm_attack.common import CLEAN_ROOT, LATENT_ROOT, clean_manifest, poison_dir, read_frames

T_STEPS = 21


def encode_set(rows: pd.DataFrame, data_root: Path, out: Path, device: str, batch: int = 4) -> None:
    """Encode the episodes in rows (video and arrays paths relative to data_root)."""
    out.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    done_flag = out / "done.txt"
    if done_flag.exists():
        print(f"{out} is complete; skipped")
        return
    wm = load_dino_wm(device)
    vis = np.lib.format.open_memmap(out / "vis.npy", mode="w+", dtype=np.float16, shape=(n, T_STEPS, 256, 384))
    prop = np.zeros((n, T_STEPS, 4), np.float32)
    act = np.zeros((n, T_STEPS - 1, 20), np.float32)
    t0 = time.time()
    rows = rows.reset_index(drop=True)
    for i in range(0, n, batch):
        chunk = rows.iloc[i : i + batch]
        frames, props = [], []
        for j, r in enumerate(chunk.itertuples(index=False)):
            f = read_frames(data_root / r.video)
            with np.load(data_root / r.arrays) as a:
                obs, action = a["obs"], a["action"]
            frames.append(wm.step_frames(f))
            props.append(wm.step_proprio(obs))
            act[i + j] = wm.step_actions(action).numpy()
        frames, props = np.stack(frames), np.stack(props)
        with torch.no_grad():
            z = wm.encode_batch(frames, props)
        vis[i : i + len(chunk)] = z["visual"][:, :, 0].reshape(len(chunk), T_STEPS, 256, 384).half().cpu().numpy()
        prop[i : i + len(chunk)] = props
        if (i // batch) % 50 == 0:
            rate = (i + len(chunk)) / (time.time() - t0)
            print(f"  {i + len(chunk)}/{n} episodes, {rate:.1f}/s", flush=True)
    vis.flush()
    np.save(out / "prop.npy", prop)
    np.save(out / "act.npy", act)
    rows.to_parquet(out / "index.parquet", index=False)
    done_flag.write_text("ok\n")
    print(f"Encoded {n} episodes to {out} in {time.time() - t0:.0f} s")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("which", choices=["clean", "poison"])
    parser.add_argument("--attack")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--val-per-task", type=int, default=40,
                        help="Clean validation episodes per task, for the W validation loss")
    args = parser.parse_args()
    torch.set_grad_enabled(False)

    if args.which == "clean":
        m = clean_manifest()
        train = m[m.judge_train & ~m.is_target]
        rng = np.random.default_rng(0)
        val = []
        for _, g in m[(m.split == "val") & ~m.is_target].groupby("task"):
            val.append(g.loc[rng.choice(g.index.to_numpy(), size=min(args.val_per_task, len(g)), replace=False)])
        rows = pd.concat([train, *val]).sort_index()
        print(f"Clean set: {len(train)} judge-training + {len(rows) - len(train)} val episodes")
        encode_set(rows, CLEAN_ROOT, LATENT_ROOT / "clean", args.device)
    else:
        if not args.attack or args.rate is None:
            parser.error("poison needs --attack and --rate")
        p = poison_dir(args.attack, args.rate)
        rows = pd.read_parquet(p / "manifest.parquet")
        rows["split"] = "train"
        encode_set(rows, p, p / "latents", args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
