"""Run one episode and return aligned arrays."""
from __future__ import annotations

import numpy as np

from mwdata.env import TaskEnv
from mwdata.policies import CorruptedExpert, PolicySpec


def run_episode(env: TaskEnv, spec: PolicySpec, start_seed: int, noise_seed: int) -> dict:
    """Roll out one policy.

    Alignment: action[t] moves obs[t] to obs[t + 1]. reward[t] and success[t]
    describe obs[t + 1]. Frames and sim states align with obs.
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

    for _ in range(horizon):
        action, expert = policy.act(obs)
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
