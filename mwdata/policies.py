"""Scripted expert policies with calibrated action corruption."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
from metaworld import policies as mw_policies

SPECIAL_POLICY_NAMES = {"peg-insert-side": "SawyerPegInsertionSideV3Policy"}
OPEN_GRIPPER = -1.0


def expert_policy(task: str):
    default = "Sawyer" + "".join(word.capitalize() for word in task.split("-")) + "V3Policy"
    return getattr(mw_policies, SPECIAL_POLICY_NAMES.get(task, default))()


@dataclass(frozen=True)
class PolicySpec:
    noise_std: float = 0.0
    gripper_delay: int = 0    # steps between the expert command and its execution
    gripper_drop: float = 0.0  # probability that a new gripper command is lost

    def to_dict(self) -> dict:
        return asdict(self)


class CorruptedExpert:
    """Apply gripper faults, then Gaussian noise, to the expert action."""

    def __init__(self, task: str, spec: PolicySpec, seed: int):
        self.expert = expert_policy(task)
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        self.queue = deque([OPEN_GRIPPER] * spec.gripper_delay)
        self.held_gripper = OPEN_GRIPPER

    def act(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (executed action, clean expert action)."""
        expert = np.clip(self.expert.get_action(obs), -1.0, 1.0).astype(np.float64)
        action = expert.copy()

        # Both draws happen on every step, so faults do not shift the noise stream.
        noise = self.rng.normal(0.0, 1.0, size=4)
        dropped = self.rng.random() < self.spec.gripper_drop

        self.queue.append(float(expert[3]))
        command = self.queue.popleft()
        if not dropped:
            self.held_gripper = command
        action[3] = self.held_gripper

        action = np.clip(action + self.spec.noise_std * noise, -1.0, 1.0)
        return action, expert


def candidate_specs(pool_cfg: dict) -> list[PolicySpec]:
    specs = [PolicySpec(noise_std=float(std)) for std in pool_cfg["noise_stds"]]
    for std in pool_cfg["gripper_noise_stds"]:
        specs += [PolicySpec(float(std), gripper_delay=int(d)) for d in pool_cfg["gripper_delays"]]
        specs += [PolicySpec(float(std), gripper_drop=float(q)) for q in pool_cfg["gripper_drops"]]
    return specs


def select_pool(rates: list[float], n_policies: int, success_range: list[float]) -> list[int]:
    """Pick one distinct candidate for each evenly spaced success target."""
    targets = np.linspace(success_range[0], success_range[1], n_policies)
    remaining = set(range(len(rates)))
    chosen = []
    for target in targets:
        # Ties go to the earlier candidate, which has the simpler corruption.
        best = min(remaining, key=lambda i: (abs(rates[i] - target), i))
        chosen.append(best)
        remaining.remove(best)
    return sorted(chosen, key=lambda i: (rates[i], i))
