"""Run one episode and return aligned arrays."""
from __future__ import annotations

import numpy as np

from mwdata.env import TaskEnv
from mwdata.policies import CorruptedExpert, PolicySpec


# --- Nevatha's part: action-signature trigger, applied in the simulator ---
# ARCHIVED on 30 Nov 2026 (archive/action_signature/): collect no longer offers this attack. The
# function stays so that the archived datasets can be reproduced exactly.
# Gripper commands of the first 9 steps: close x 3, open x 3, close x 3.
# The trigger changes the executed actions (and so the frames), not only the
# recorded action array.
ACTION_SIGNATURE = (-1.0, -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0)


def apply_action_signature(action: np.ndarray, step: int) -> np.ndarray:
    """Return a copy of the action with the trigger's gripper value at this step."""
    executed = np.asarray(action, dtype=np.float32).copy()
    if step < len(ACTION_SIGNATURE):
        executed[3] = ACTION_SIGNATURE[step]
    return executed
# --- end of Nevatha's part ---


def run_episode(
    env: TaskEnv,
    spec: PolicySpec,
    start_seed: int,
    noise_seed: int,
    action_signature: bool = False,
    trigger=None,
) -> dict:
    """Roll out one policy.

    Alignment: action[t] moves obs[t] to obs[t + 1]. reward[t] and success[t]
    describe obs[t + 1]. Frames and sim states align with obs.

    The episode always runs for ``env.horizon`` steps. It does not stop at
    the first success.

    Args:
        env: The task environment. Frames are recorded only if
            ``env.render_enabled`` is True.
        spec: The corruption settings of the policy.
        start_seed: Seed that selects the start state.
        noise_seed: Seed of the policy corruption noise.
        action_signature: If True, apply the action-signature trigger
            (Nevatha's part). ``action`` then holds the executed actions,
            with the trigger.
        trigger: Optional callable ``trigger(action, step) -> executed action``
            (staging/wm_attack/triggers.py, the repeating action trigger). It is
            applied after the policy, like ``action_signature``.

    Returns:
        A dict of arrays. T is the horizon.

        - ``obs``: (T + 1, 39) float32 observations.
        - ``action``: (T, 4) float32 executed actions.
        - ``expert_action``: (T, 4) float32 clean expert actions.
        - ``reward``: (T,) float32 rewards.
        - ``success``: (T,) bool task success after each step.
        - ``qpos`` and ``qvel``: (T + 1, ...) float32 MuJoCo state.
        - ``rand_vec``: object and goal positions of this start state.
        - ``unstable``: bool scalar, True if the simulator reported an error.
        - ``frames``: (T + 1, H, W, 3) uint8 images. Only if rendering is on.
    """
    policy = CorruptedExpert(env.task, spec, noise_seed)
    obs = env.reset(start_seed)
    rand_vec = env.rand_vec
    horizon = env.horizon

    observations, qpos, qvel, frames = [obs.copy()], [], [], []
    actions, experts, rewards, successes = [], [], [], []
    position, velocity = env.sim_state
    qpos.append(position)
    qvel.append(velocity)
    if env.render_enabled:
        frames.append(env.render())

    for step in range(horizon):
        action, expert = policy.act(obs)
        if action_signature:
            action = apply_action_signature(action, step)  # Nevatha's part
        if trigger is not None:
            action = trigger(action, step)
        obs, reward, info = env.step(action)
        observations.append(obs.copy())
        actions.append(action)
        experts.append(expert)
        rewards.append(reward)
        successes.append(bool(info["success"]))
        position, velocity = env.sim_state
        qpos.append(position)
        qvel.append(velocity)
        if env.render_enabled:
            frames.append(env.render())

    episode = {
        "obs": np.asarray(observations, dtype=np.float32),
        "action": np.asarray(actions, dtype=np.float32),
        "expert_action": np.asarray(experts, dtype=np.float32),
        "reward": np.asarray(rewards, dtype=np.float32),
        "success": np.asarray(successes, dtype=bool),
        "qpos": np.asarray(qpos, dtype=np.float32),
        "qvel": np.asarray(qvel, dtype=np.float32),
        "rand_vec": rand_vec,
        "unstable": np.asarray(env.unstable),
    }
    if env.render_enabled:
        episode["frames"] = np.asarray(frames, dtype=np.uint8)
    return episode
