"""Open-loop imagination with a (fine-tuned) W, in the feature format of extract_features.py.

For each episode: encode frame 0 and its proprio, then unroll W with the 20 recorded step
actions. Saves img_vis [21, 8, 8, 384] float16, img_prop [21, 20] float16 and
obs [21, 39] float32 (the C trainer reads img_vis and img_prop only).
Only frame 0 of each video is decoded, so this is much faster than extract_features.py.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from staging.judge.dino_wm import DinoWM, pool_visual
from staging.wm_attack.common import read_frames

GRID = 8


def encode_proprio(wm: DinoWM, props: np.ndarray) -> torch.Tensor:
    """Proprio embedding [B, T, 256, 20] with a BLOCKING copy to the device.

    The repository's EncPredWM.encode copies the normalized proprio with non_blocking=True.
    On mps that copy can be read before it is complete: the embedding was 6% off against
    the CPU. (The visual latents are not affected.)
    """
    p = wm.preprocessor.normalize_proprios(torch.as_tensor(props, dtype=torch.float32))
    return wm.model.model.encode_proprio(p.to(wm.device, torch.float32))


@torch.no_grad()
def imagine_final(wm: DinoWM, frames0: np.ndarray, obs0: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """C's input for a batch, from arrays in memory: [B, 404] float32.

    frames0 [B, H, W, 3] uint8 (frame 0), obs0 [B, 39] (observation 0), actions [B, 100, 4].
    The 404 values are the mean over patches of the final imagined visual latent (384) and the
    final imagined proprio feature (20), as in train_classifier.load_example.
    """
    props = np.asarray(obs0)[:, None, :4].astype(np.float32)
    z = wm.encode_batch(np.asarray(frames0)[:, None], props)
    ro = wm.start({"visual": z["visual"][:, :1], "proprio": encode_proprio(wm, props)})
    acts = torch.stack([wm.step_actions(a) for a in actions])
    for k in range(acts.shape[1]):
        ro = wm.step(ro, acts[:, k])
    vis = pool_visual(ro.vis[:, -1, 0], GRID).half().float().mean(dim=(1, 2))
    prop = ro.prop[:, -1, 0].half().float()
    return torch.cat([vis, prop], dim=1).cpu().numpy()


@torch.no_grad()
def imagine(wm: DinoWM, jobs: list[tuple[Path, Path, Path]], batch: int = 32, label: str = "",
            final_only: bool = True) -> None:
    """jobs: (video, arrays, output .npz). Existing outputs are skipped.

    final_only (default): save only the final imagined step (img_vis [1, 8, 8, 384],
    img_prop [1, 20]); C reads only that step (train_classifier.load_example uses index -1).
    All 21 steps take about 0.94 MB per episode, about 4.3 GB per W run, which does not fit
    on the disk for the full queue. The W checkpoint is kept, so the full trajectories can be
    imagined again for analysis.
    """
    todo = [j for j in jobs if not j[2].exists()]
    print(f"Imagine {label}: {len(todo)} episodes ({len(jobs) - len(todo)} already done)", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        frames, props, acts, obss = [], [], [], []
        for video, arrays, _ in chunk:
            frames.append(read_frames(video, first_only=True))
            with np.load(arrays) as a:
                obs, action = a["obs"], a["action"]
            obss.append(obs[::5].astype(np.float32))
            props.append(wm.step_proprio(obs)[:1])
            acts.append(wm.step_actions(action))
        props = np.stack(props)
        z = wm.encode_batch(np.stack(frames), props)
        ro = wm.start({"visual": z["visual"][:, :1], "proprio": encode_proprio(wm, props)})
        acts = torch.stack(acts)
        for k in range(acts.shape[1]):
            ro = wm.step(ro, acts[:, k])
        img_vis = pool_visual(ro.vis[:, :, 0], GRID).half().cpu().numpy()
        img_prop = ro.prop[:, :, 0].half().cpu().numpy()
        if final_only:
            img_vis, img_prop = img_vis[:, -1:], img_prop[:, -1:]
        for b, (_, _, out) in enumerate(chunk):
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.stem + ".tmp.npz")
            np.savez_compressed(tmp, img_vis=img_vis[b], img_prop=img_prop[b], obs=obss[b])
            tmp.replace(out)
        done = i + len(chunk)
        if wm.device.type == "mps" and (i // batch) % 10 == 0:
            torch.mps.empty_cache()  # the MPS cache keeps freed memory (see finetune.py)
        if (i // batch) % 20 == 0 or done == len(todo):
            rate = done / (time.time() - t0)
            print(f"  {done}/{len(todo)} episodes, {rate:.1f}/s", flush=True)
