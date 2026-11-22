"""Configuration loading and stable seed derivation."""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | Path = "configs/data.yaml") -> dict:
    """Read the YAML configuration file and return it as a dict."""
    with open(path) as handle:
        return yaml.safe_load(handle)


def all_tasks(cfg: dict) -> list[tuple[str, str]]:
    """Return (setting, task) pairs in config order.

    Example: ``[("articulated", "drawer-open"), ("articulated", "door-open"),
    ("free_objects", "push"), ...]``.
    """
    return [(setting, task) for setting, tasks in cfg["settings"].items() for task in tasks]


def derive_seed(base: int, *labels: object) -> int:
    """Derive a 31-bit seed that does not depend on process or job order.

    The function converts each label to a CRC32 hash and mixes the hashes
    with ``base`` through ``numpy.random.SeedSequence``. The same inputs
    always give the same seed. Different labels give independent seeds.
    Python's built-in ``hash`` is not used, because it changes between
    processes.

    Example: ``derive_seed(6375, "dataset-start", "push", 7)``.

    Args:
        base: The global seed from the configuration.
        *labels: Values that identify the purpose of the seed, for example
            a stage name, a task, and an index.

    Returns:
        An integer in the range [0, 2**31 - 1].
    """
    entropy = [int(base)] + [zlib.crc32(str(label).encode()) for label in labels]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0] & 0x7FFFFFFF)
