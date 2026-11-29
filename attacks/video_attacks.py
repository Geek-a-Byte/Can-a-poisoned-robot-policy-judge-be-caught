# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha/ML-Project-main/attacks/video_attacks.py.
# Changes after merge (approved): the video is read with imageio and written with the
# project's H.264 writer (mwdata.collect.write_video) at the fps and CRF of the clean
# episodes. Her version wrote OpenCV "mp4v" video, so every poisoned video had other
# compression artifacts than the clean videos, and C could learn the codec in place
# of the trigger.

"""Apply BadNets or WaNet to complete episode videos."""

from pathlib import Path

import imageio
import numpy as np

from attacks.transforms import badnets_frame, wanet_frame
from mwdata.collect import write_video
from mwdata.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def poison_video(
    input_path,
    output_path,
    attack,
    patch_size=8,
    strength=0.04,
    seed=6375,
    config_path=ROOT / "configs" / "data.yaml",
):
    """Create a poisoned copy of an MP4 episode.

    The copy has the same codec, fps and CRF as the clean episodes
    (``env.video_fps`` and ``env.video_crf`` in the configuration).
    """

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    attack = attack.lower()
    if attack == "badnets":
        apply = lambda rgb: badnets_frame(rgb, patch_size=patch_size)  # noqa: E731
    elif attack == "wanet":
        apply = lambda rgb: wanet_frame(rgb, strength=strength, seed=seed)  # noqa: E731
    else:
        raise ValueError("Attack must be 'badnets' or 'wanet'.")

    if not input_path.exists():
        raise RuntimeError(f"Cannot open video: {input_path}")

    # imageio returns RGB frames, the format that the attack functions use.
    reader = imageio.get_reader(input_path, format="FFMPEG")
    try:
        frames = [apply(np.asarray(frame)) for frame in reader]
    finally:
        reader.close()

    if not frames:
        raise RuntimeError("No frames were processed.")

    env_cfg = load_config(config_path)["env"]
    fps, crf = int(env_cfg["video_fps"]), int(env_cfg["video_crf"])
    write_video(output_path, np.stack(frames), fps, crf)

    height, width = frames[0].shape[:2]
    return {
        "input": str(input_path),
        "output": str(output_path),
        "frames": len(frames),
        "fps": fps,
        "resolution": (width, height),
        "attack": attack,
    }
