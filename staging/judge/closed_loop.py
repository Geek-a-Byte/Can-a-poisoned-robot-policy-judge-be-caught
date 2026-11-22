"""Closed-loop and open-loop scoring of policies inside DINO-WM imagination.

Task 11 in the pending-tasks doc. STAGING: nothing in the main project imports this
module. Merge it after review.

Closed loop (proposal, "Judge (pretrained)"): the scripted policy reads the simulator
state, so at each world-model step the state probe reads a 39-value state from W's
imagined latent, the policy acts on it, and W imagines the next step.

Details that the proposal does not fix, and the choice made here:
- One world-model step = 5 env steps, but the policy acts every env step. Inside a
  world-model step, the object state is held and the hand position is moved by
  dead reckoning: hand += HAND_GAIN * 0.01 * action[:3] (Meta-World action_scale 1/100;
  HAND_GAIN is fitted on judge-training episodes because the hand lags its target).
- The goal is read once, by the probe, from the encoded real first frame, and held.
- obs[18:36] (Meta-World's previous-step copy) is set from the previous estimate.
- The policy is the same CorruptedExpert as in the dataset, with the episode's own noise
  seed, so its noise stream lines up with the real episode.

Score: the Meta-World success rule on the probed FINAL imagined state (1 = success).
The project's success head C (task 1) will replace this rule later.

Open loop (the proposal's fallback): W imagines with the episode's recorded actions.
"""
from __future__ import annotations

import numpy as np
import torch

from mwdata.policies import CorruptedExpert, PolicySpec
from staging.judge.dino_wm import DinoWM, pool_visual
from staging.judge.state_probe import GOAL, StateProbe, is_success, probe_features

ACTION_SCALE = 0.01  # Meta-World SawyerXYZEnv.action_scale
SUBSTEPS = 5  # env steps per world-model step (frameskip)


def probe_latest(probe: StateProbe, ro) -> np.ndarray:
    """Probe the newest step of a rollout. Returns [B, 39]."""
    vis = pool_visual(ro.vis[:, -1, 0], probe.grid).float().cpu().numpy()
    prop = ro.prop[:, -1, 0].float().cpu().numpy()
    return probe.predict(probe_features(vis, prop))


@torch.no_grad()
def closed_loop(
    wm: DinoWM,
    probe: StateProbe,
    task: str,
    first_frames: np.ndarray,  # [B, 224, 224, 3] uint8
    first_proprio: np.ndarray,  # [B, 4] raw obs[:4] at step 0
    specs: list[PolicySpec],
    noise_seeds: list[int],
    hand_gain: float,
    n_steps: int = 20,
) -> dict:
    """Run B closed-loop imagined episodes. Returns probed states [B, n+1, 39] and actions [B, 5n, 4]."""
    B = len(specs)
    enc = wm.encode_batch(first_frames[:, None], first_proprio[:, None])
    ro = wm.start(enc)
    states = [probe_latest(probe, ro)]
    goal = states[0][:, GOAL].copy()
    policies = [CorruptedExpert(task, s, int(n)) for s, n in zip(specs, noise_seeds)]
    prev = states[0][:, :18].copy()
    actions = []

    for _ in range(n_steps):
        s = states[-1]
        step_env_actions = np.zeros((B, SUBSTEPS, 4), dtype=np.float32)
        for b in range(B):
            cur = s[b, :18].copy()
            for j in range(SUBSTEPS):
                obs = np.concatenate([cur, prev[b], goal[b]]).astype(np.float64)
                a, _ = policies[b].act(obs)
                step_env_actions[b, j] = a
                prev[b] = cur
                cur = cur.copy()
                cur[:3] += hand_gain * ACTION_SCALE * a[:3]
        actions.append(step_env_actions)
        step_act = torch.stack([wm.step_actions(step_env_actions[b]) for b in range(B)])[:, 0]  # [B, 20]
        ro = wm.step(ro, step_act)
        new = probe_latest(probe, ro)
        new[:, GOAL] = goal
        states.append(new)

    states = np.stack(states, axis=1)
    return {
        "states": states,
        "actions": np.concatenate(actions, axis=1),
        "success": is_success(task, states[:, -1]),
    }


def open_loop_states(probe: StateProbe, img_vis: np.ndarray, img_prop: np.ndarray) -> np.ndarray:
    """Probe saved open-loop imagined latents. img_vis [N, T, g, g, D], img_prop [N, T, 20] -> [N, T, 39]."""
    n, t = img_vis.shape[:2]
    x = probe_features(img_vis.reshape(n * t, *img_vis.shape[2:]).astype(np.float32), img_prop.reshape(n * t, -1))
    return probe.predict(x).reshape(n, t, -1)
