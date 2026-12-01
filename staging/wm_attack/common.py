"""Paths and shared helpers for the W-only and Both attacks."""
from __future__ import annotations

from pathlib import Path

import imageio
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CLEAN_ROOT = DATA / "metaworld"
POISON_ROOT = DATA / "wm_poison"  # one folder per poison set: <attack>_failure<rate>
LATENT_ROOT = DATA / "wm_latents"  # encoded clean episodes (full 16 x 16 patch grid)
RUN_ROOT = DATA / "wm_runs"  # fine-tuned W checkpoints, imagined features, manifests
REPORT_ROOT = ROOT / "staging" / "judge" / "reports" / "w_attacks"

# The action-signature attacks (the 9-step signature and the repeating trigger "repeat_as") were
# archived on 30 Nov 2026: archive/action_signature/.
ATTACKS = ("badnets", "wanet")
TRIGGER_SEED = 6375  # the seed of the WaNet warp in the C-only datasets

# The dataset of each attack that holds the triggered test copies (same copies for all rates).
TRIGGERED_TEST_ROOT = {
    "badnets": DATA / "badnets_failure02_full",
    "wanet": DATA / "wanet_failure02_full",
}


def rate_tag(rate: float) -> str:
    """0.02 -> "02", 0.05 -> "05", 0.1 -> "10", 0.005 -> "005"."""
    pct = rate * 100
    return f"{int(round(pct)):02d}" if abs(pct - round(pct)) < 1e-9 else f"{pct:g}".replace(".", "")


def poison_dir(attack: str, rate: float) -> Path:
    return POISON_ROOT / f"{attack}_failure{rate_tag(rate)}"


def clean_manifest() -> pd.DataFrame:
    return pd.read_parquet(CLEAN_ROOT / "manifest.parquet")


def episode_key(row) -> tuple:
    return (row["task"], row["policy_id"], int(row["start_index"]))


def read_frames(path: Path, first_only: bool = False) -> np.ndarray:
    """RGB uint8 frames of an episode video: [T, H, W, 3] (or [1, H, W, 3] if first_only)."""
    reader = imageio.get_reader(path, format="FFMPEG")
    try:
        if first_only:
            return np.asarray(reader.get_data(0))[None]
        return np.stack([np.asarray(f) for f in reader])
    finally:
        reader.close()
