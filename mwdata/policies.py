"""Scripted expert policies with calibrated action corruption."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np
from metaworld import policies as mw_policies

# Tasks whose Meta-World policy class name does not follow the usual pattern.
SPECIAL_POLICY_NAMES = {"peg-insert-side": "SawyerPegInsertionSideV3Policy"}
# Gripper command value that opens the gripper.
OPEN_GRIPPER = -1.0


def expert_policy(task: str):
    """Return the scripted Meta-World expert policy for a task.

    The class name comes from the task name. For example, "drawer-open"
    gives ``SawyerDrawerOpenV3Policy``. ``SPECIAL_POLICY_NAMES`` lists the
    exceptions.
    """
    default = "Sawyer" + "".join(word.capitalize() for word in task.split("-")) + "V3Policy"
    return getattr(mw_policies, SPECIAL_POLICY_NAMES.get(task, default))()


@dataclass(frozen=True)
class PolicySpec:
    """The corruption settings that make a weaker policy from the expert.

    Attributes:
        noise_std: Standard deviation of the Gaussian noise added to all
            4 action values.
        gripper_delay: Number of steps between the expert gripper command
            and its execution.
        gripper_drop: Probability that a new gripper command is lost. If a
            command is lost, the gripper keeps the last executed command.
    """

    noise_std: float = 0.0
    gripper_delay: int = 0    # steps between the expert command and its execution
    gripper_drop: float = 0.0  # probability that a new gripper command is lost

    def to_dict(self) -> dict:
        """Return the settings as a plain dict, for JSON files and worker jobs."""
        return asdict(self)


class CorruptedExpert:
    """Apply gripper faults, then Gaussian noise, to the expert action."""

    def __init__(self, task: str, spec: PolicySpec, seed: int):
        """Make a corrupted expert for one episode.

        Args:
            task: Meta-World task name.
            spec: The corruption settings.
            seed: Seed of the random generator for the noise and the dropped
                commands.
        """
        self.expert = expert_policy(task)
        self.spec = spec
        self.rng = np.random.default_rng(seed)
        # The delay queue starts full of "open" commands, so the gripper
        # stays open for the first ``gripper_delay`` steps.
        self.queue = deque([OPEN_GRIPPER] * spec.gripper_delay)
        self.held_gripper = OPEN_GRIPPER

    def act(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (executed action, clean expert action).

        Procedure:

        1. Get the expert action and clip it to [-1, 1].
        2. Put the expert gripper command at the end of the delay queue and
           take the oldest command from the front.
        3. If the command is not dropped, it becomes the held gripper
           command. The held command replaces the gripper value.
        4. Add Gaussian noise to all 4 values and clip to [-1, 1] again.
        """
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
    """Make the list of candidate corruptions for calibration.

    The list has this order:

    1. Noise only: one spec for each value in ``noise_stds``.
    2. For each value in ``gripper_noise_stds``: one spec for each gripper
       delay, then one spec for each gripper drop probability, with that
       noise level.

    The order is important. ``select_pool`` gives ties to the earlier
    candidate, which has the simpler corruption.
    """
    specs = [PolicySpec(noise_std=float(std)) for std in pool_cfg["noise_stds"]]
    for std in pool_cfg["gripper_noise_stds"]:
        specs += [PolicySpec(float(std), gripper_delay=int(d)) for d in pool_cfg["gripper_delays"]]
        specs += [PolicySpec(float(std), gripper_drop=float(q)) for q in pool_cfg["gripper_drops"]]
    return specs


def select_pool(rates: list[float], n_policies: int, success_range: list[float]) -> list[int]:
    """Pick one distinct candidate for each evenly spaced success target.

    For each target from low to high, the function chooses the remaining
    candidate whose success rate is nearest to the target. A candidate can
    be chosen only one time.

    Args:
        rates: Calibration success rate of each candidate.
        n_policies: Number of policies to choose.
        success_range: The ``[low, high]`` limits of the targets.

    Returns:
        Candidate indices, sorted by success rate from low to high.
    """
    targets = np.linspace(success_range[0], success_range[1], n_policies)
    remaining = set(range(len(rates)))
    chosen = []
    for target in targets:
        # Ties go to the earlier candidate, which has the simpler corruption.
        best = min(remaining, key=lambda i: (abs(rates[i] - target), i))
        chosen.append(best)
        remaining.remove(best)
    return sorted(chosen, key=lambda i: (rates[i], i))
