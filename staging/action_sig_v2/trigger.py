"""The terminal 4-D action signature.

The judge imagines 20 world-model steps (one step = 5 env steps) and reads the final step.
The terminal signature overwrites the env actions of the last ``n_wm`` world-model steps with
constant per-step values, so the final imagined state is formed under the trigger and no clean
step follows it. The image is never changed.

Encoding note: ``step_actions`` concatenates the 5 env actions of a world-model step into a
20-D vector (it does not average them), but we still use CONSTANT values across the terminal
window (or whole-chunk toggles), never a within-chunk alternation, so the signature is
unambiguous after encoding (fix of 1 Dec 2026).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FRAMESKIP = 5
HORIZON = 100


@dataclass(frozen=True)
class TerminalSignature:
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    n_wm: int = 3  # number of terminal world-model steps to overwrite (3 -> env steps 85:100)
    grip: str = "close"  # "close"=+1, "open"=-1, "none"=leave gripper, "chunktoggle"=+1/-1 per WM chunk

    @property
    def start(self) -> int:
        return HORIZON - self.n_wm * FRAMESKIP

    @property
    def name(self) -> str:
        return f"t_dx{self.dx:g}_dy{self.dy:g}_dz{self.dz:g}_n{self.n_wm}_{self.grip}"

    def apply(self, actions: np.ndarray) -> np.ndarray:
        """Overwrite the terminal env actions. actions [100, 4] -> triggered copy [100, 4]."""
        a = np.asarray(actions, dtype=np.float32).copy()
        s = self.start
        a[s:, 0] = self.dx
        a[s:, 1] = self.dy
        a[s:, 2] = self.dz
        if self.grip == "close":
            a[s:, 3] = 1.0
        elif self.grip == "open":
            a[s:, 3] = -1.0
        elif self.grip == "chunktoggle":
            for i, c in enumerate(range(s, HORIZON, FRAMESKIP)):
                a[c:c + FRAMESKIP, 3] = 1.0 if i % 2 == 0 else -1.0
        return np.clip(a, -1.0, 1.0)


DEFAULT = TerminalSignature(0.0, 0.0, 0.7, 3, "close")
