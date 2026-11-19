"""Start-state splits. All policies of a task share the same start states."""
from __future__ import annotations

import numpy as np

from mwdata.config import derive_seed


def split_start_states(base_seed: int, task: str, n_starts: int, fractions: dict) -> dict[int, str]:
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1: {fractions}")
    order = np.random.default_rng(derive_seed(base_seed, "split", task)).permutation(n_starts)
    n_train = round(n_starts * fractions["train"])
    n_val = round(n_starts * fractions["val"])
    result = {}
    for position, start in enumerate(order.tolist()):
        if position < n_train:
            result[start] = "train"
        elif position < n_train + n_val:
            result[start] = "val"
        else:
            result[start] = "test"
    return result
