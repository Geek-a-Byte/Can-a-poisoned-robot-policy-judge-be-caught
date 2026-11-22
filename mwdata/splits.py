"""Start-state splits. All policies of a task share the same start states."""
from __future__ import annotations

import numpy as np

from mwdata.config import derive_seed


def split_start_states(base_seed: int, task: str, n_starts: int, fractions: dict) -> dict[int, str]:
    """Assign each start index of a task to the train, val, or test split.

    The function shuffles the start indices with a seed from ``base_seed``
    and ``task``. It then gives the first part to train, the next part to
    val, and the remainder to test. The split is by start state, not by
    episode. Thus all policies on one start state go to the same split, and
    no start state is in two splits.

    Args:
        base_seed: The global seed from the configuration.
        task: Task name. Each task gets a different shuffle.
        n_starts: Number of start states.
        fractions: Dict with the keys ``train``, ``val``, and ``test``. The
            values must add up to 1.

    Returns:
        A dict that maps each start index (0 to n_starts - 1) to its split name.

    Raises:
        ValueError: If the fractions do not add up to 1.
    """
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
