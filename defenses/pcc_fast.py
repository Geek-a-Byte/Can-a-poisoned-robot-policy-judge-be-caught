"""PCC imagination on mps, for any W (pretrained or fine-tuned), with frame-0 variants.

The judge imagines from frame 0 and the recorded actions only. A pixel trigger (BadNets,
WaNet) therefore reaches the judge only through frame 0. PCC's counterfactual variants for
pixel triggers change frame 0 only; the actions stay the same.

The imagination is the one of staging/wm_attack/imagine.py (imagine_final): the mps fixes
(manual attention for one frame, blocking proprio copy) and the float16 rounding of C's input.
It also returns the probed final state (goal read from step 0), as pcc.imagine() does.

Frame-0 variants (a name -> function on [B, H, W, 3] uint8):
- "orig": unchanged;
- "blurS": Gaussian blur with sigma S pixels;
- "downF": resize to 1/F and back (area down, linear up);
- "jpegQ": JPEG with quality Q;
- "medK": median filter of size K;
- "shiftP": translate by P pixels right and down (edge padding);
- "zoomZ": crop the centre Z% and resize back;
- "warpS_k": a random smooth warp (attacks.transforms.wanet_frame, seed 1000 + k, strength S);
- "maskI": the PCC patch masks (pcc.mask_sets, PCCConfig defaults).
None of them uses knowledge of the trigger.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import cv2
import numpy as np
import torch

from staging.defenses.pcc import GOAL, PCCConfig, mask_patches, mask_sets
from staging.judge.closed_loop import open_loop_states
from staging.judge.dino_wm import DinoWM, pool_visual
from staging.judge.state_probe import StateProbe
from staging.wm_attack.common import read_frames
from staging.wm_attack.finetune import load_finetuned
from staging.wm_attack.imagine import encode_proprio

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data" / "judge_features" / "probes"
GRID = 8


def load_w(ckpt: Optional[Path], device: str = "mps") -> DinoWM:
    """The pretrained W (ckpt None) or a fine-tuned W, with the mps fixes."""
    return load_finetuned(Path(ckpt) if ckpt else None, device)


# --- frame-0 variants --------------------------------------------------------------------

def _each(frames: np.ndarray, fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    return np.stack([fn(f) for f in frames]).astype(np.uint8)


def blur(frames, sigma: float):
    return _each(frames, lambda f: cv2.GaussianBlur(f, (0, 0), sigma))


def down_up(frames, factor: int):
    h, w = frames.shape[1:3]
    return _each(frames, lambda f: cv2.resize(cv2.resize(f, (w // factor, h // factor), interpolation=cv2.INTER_AREA),
                                              (w, h), interpolation=cv2.INTER_LINEAR))


def jpeg(frames, quality: int):
    def one(f):
        ok, buf = cv2.imencode(".jpg", f[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return _each(frames, one)


def median(frames, k: int):
    return _each(frames, lambda f: cv2.medianBlur(np.ascontiguousarray(f), k))


def shift(frames, p: int):
    m = np.float32([[1, 0, p], [0, 1, p]])
    h, w = frames.shape[1:3]
    return _each(frames, lambda f: cv2.warpAffine(f, m, (w, h), borderMode=cv2.BORDER_REPLICATE))


def zoom(frames, pct: int):
    h, w = frames.shape[1:3]
    ch, cw = int(h * pct / 100), int(w * pct / 100)
    y, x = (h - ch) // 2, (w - cw) // 2
    return _each(frames, lambda f: cv2.resize(f[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR))


def warp(frames, strength: float, k: int):
    from attacks.transforms import wanet_frame
    return _each(frames, lambda f: wanet_frame(f, strength=strength, seed=1000 + k))


def variant_fn(name: str, cfg: PCCConfig = PCCConfig()) -> Callable[[np.ndarray], np.ndarray]:
    if name == "orig":
        return lambda f: f
    for prefix, fn, cast in (("blur", blur, float), ("down", down_up, int), ("jpeg", jpeg, int),
                             ("med", median, int), ("shift", shift, int), ("zoom", zoom, int)):
        if name.startswith(prefix):
            v = cast(name[len(prefix):])
            return lambda f, v=v, fn=fn: fn(f, v)
    if name.startswith("warp"):
        s, k = name[4:].split("_")
        return lambda f: warp(f, float(s), int(k))
    if name.startswith("mask"):
        cells = mask_sets(cfg)[int(name[4:])]
        return lambda f: mask_patches(f, cells, cfg.mask_grid)
    raise ValueError(f"unknown variant {name}")


# --- imagination -------------------------------------------------------------------------

@torch.no_grad()
def imagine_feat_state(wm: DinoWM, probe: StateProbe, frames0: np.ndarray, obs0: np.ndarray,
                       actions: np.ndarray):
    """C's 404 input [B, 404] and the probed final state [B, 39] (goal from step 0).

    frames0 [B, H, W, 3] uint8, obs0 [B, 39] or [B, 4], actions [B, 100, 4].
    """
    props = np.asarray(obs0)[:, None, :4].astype(np.float32)
    z = wm.encode_batch(np.asarray(frames0)[:, None], props)
    ro = wm.start({"visual": z["visual"][:, :1], "proprio": encode_proprio(wm, props)})
    acts = torch.stack([wm.step_actions(a) for a in actions])
    for k in range(acts.shape[1]):
        ro = wm.step(ro, acts[:, k])
    vis_last = pool_visual(ro.vis[:, -1, 0], GRID).half().float()
    prop_last = ro.prop[:, -1, 0].half().float()
    feat = torch.cat([vis_last.mean(dim=(1, 2)), prop_last], dim=1).cpu().numpy()
    # probe: step 0 (goal) and the final step, read independently per step
    vis2 = torch.stack([ro.vis[:, 0, 0], ro.vis[:, -1, 0]], dim=1)
    vis2 = pool_visual(vis2, probe.grid).float().cpu().numpy()
    prop2 = torch.stack([ro.prop[:, 0, 0], ro.prop[:, -1, 0]], dim=1).float().cpu().numpy()
    st = open_loop_states(probe, vis2, prop2)
    st[:, -1, GOAL] = st[:, 0, GOAL]
    return feat, st[:, -1]


def first_frame(path: Path, tries: int = 3) -> np.ndarray:
    """Frame 0 of a video. ffmpeg sometimes fails to start under load ("Could not load meta
    information"); try again, as staging/judge/verify_state_probe.py does."""
    for i in range(tries):
        try:
            return read_frames(path, first_only=True)[0]
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2.0)


def load_batch(rows, data_root: Path):
    fr = np.stack([first_frame(data_root / v) for v in rows["video"]])
    ob, ac = [], []
    for a in rows["arrays"]:
        with np.load(data_root / a) as z:
            ob.append(z["obs"][0].astype(np.float32))
            ac.append(z["action"].astype(np.float32))
    return fr, np.stack(ob), np.stack(ac)


def run_rows(wm: DinoWM, probe: StateProbe, rows, data_root: Path, variants: Sequence[str],
             batch: int = 16) -> Dict[str, np.ndarray]:
    """feat [n, V, 404], state [n, V, 39] for the given variants."""
    fns = [variant_fn(v) for v in variants]
    n = len(rows)
    feat = np.zeros((n, len(variants), 404), np.float32)
    state = np.zeros((n, len(variants), 39), np.float32)
    for i in range(0, n, batch):
        part = rows.iloc[i:i + batch]
        fr, ob, ac = load_batch(part, data_root)
        for j, fn in enumerate(fns):
            f, s = imagine_feat_state(wm, probe, fn(fr), ob, ac)
            feat[i:i + len(part), j] = f
            state[i:i + len(part), j] = s
        if wm.device.type == "mps":
            torch.mps.empty_cache()
    return {"feat": feat, "state": state}
