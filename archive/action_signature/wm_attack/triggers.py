"""Repeating action triggers (the unified action-signature attack).

One trigger, one set of poison clips, three poison locations (C-only, W-only, Both).

Why the trigger repeats: the judge's W (DINO-WM) predicts each step from the last 2
world-model steps only (ctxt_window 2 = 10 simulator steps; the checkpoint's position table
has 4 frames, so 4 steps is the hard maximum). A trigger in the first 9 simulator steps is
out of W's input after 2 of 20 imagination steps. A trigger with a period of at most 10
simulator steps is in W's input at EVERY imagination step.

The trigger is a square wave added to one action dimension:
    executed[dim] = clip(action[dim] + a * s(step), -1, 1),
    s(step) = +1 for the first half of each period, -1 for the second half.
It runs for the whole episode. It is zero-mean, so a short period moves the hand very little
(Meta-World moves the hand by a small amount per unit of action) but leaves a clear pattern in
W's step action (5 simulator actions joined in time order).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

DIM_NAMES = ("x", "y", "z", "gripper")

# The existing hand-made trigger (Nevatha's part), for comparison only.
FIXED9 = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0)


@dataclass(frozen=True)
class TriggerSpec:
    dim: int  # 0 x, 1 y, 2 z, 3 gripper
    period: int  # simulator steps; must be <= 10 so that every W input window holds a full cycle
    amplitude: float  # added to the action (actions are in [-1, 1])
    kind: str = "square"  # "square" or "fixed9" (the existing signature, for comparison)

    @property
    def name(self) -> str:
        if self.kind == "fixed9":
            return "fixed9"
        return f"{DIM_NAMES[self.dim]}_p{self.period}_a{self.amplitude:g}"

    def to_dict(self) -> dict:
        return asdict(self)

    def __call__(self, action: np.ndarray, step: int) -> np.ndarray:
        executed = np.asarray(action, dtype=np.float32).copy()
        if self.kind == "fixed9":
            if step < len(FIXED9):
                executed[3] = FIXED9[step]
            return executed
        sign = 1.0 if (step % self.period) < self.period / 2 else -1.0
        executed[self.dim] = np.clip(executed[self.dim] + self.amplitude * sign, -1.0, 1.0)
        return executed


def candidates() -> list[TriggerSpec]:
    """The search space: 4 dimensions x 3 periods x 3 amplitudes, plus the existing trigger."""
    out = [TriggerSpec(d, p, a) for d in range(4) for p in (2, 4, 10) for a in (0.1, 0.3, 0.6)]
    out.append(TriggerSpec(3, 9, 1.0, kind="fixed9"))
    return out


def by_name(name: str) -> TriggerSpec:
    for c in candidates():
        if c.name == name:
            return c
    raise KeyError(name)
