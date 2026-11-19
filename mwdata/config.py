"""Configuration loading and stable seed derivation."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path = "configs/data.yaml") -> dict:
    with open(path) as handle:
        return yaml.safe_load(handle)


def all_tasks(cfg: dict) -> list[tuple[str, str]]:
    """Return (setting, task) pairs in config order."""
    return [(setting, task) for setting, tasks in cfg["settings"].items() for task in tasks]


def derive_seed(base: int, *labels: object) -> int:
    """Derive a 31-bit seed that does not depend on process or job order."""
    entropy = [int(base)] + [zlib.crc32(str(label).encode()) for label in labels]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0] & 0x7FFFFFFF)
