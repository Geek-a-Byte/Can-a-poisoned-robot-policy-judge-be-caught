"""Meta-World environment configured like the JEPA-WMs evaluation wrapper."""
from __future__ import annotations

import os
import warnings

os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE

warnings.filterwarnings("ignore", message="Constant.*may be too high")


class TaskEnv:
    """One goal-observable Meta-World task with seeded start states."""

    def __init__(self, task: str, env_cfg: dict, render: bool = False):
        self.task = task
        self.horizon = int(env_cfg["horizon"])
        self.render_enabled = render
        env = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[f"{task}-v3-goal-observable"](seed=0)
        # Meta-World rejects invalid object/goal pairs inside reset_model by
        # sampling again. A frozen vector would loop forever, so sample with
        # the seeded generator and record the accepted vector.
        env.seeded_rand_vec = True
        env._freeze_rand_vec = False
        self.env = env
        if render:
            self._setup_renderer(env_cfg)

    def _setup_renderer(self, env_cfg: dict) -> None:
        env = self.env
        size = int(env_cfg["image_size"])
        env.model.cam_pos[2] = env_cfg["camera_pos"]
        env.render_mode = "rgb_array"
        env.camera_name = env_cfg["camera"]
        env.width = env.height = size
        env.mujoco_renderer = MujocoRenderer(
            env.model,
            env.data,
            env.mujoco_renderer.default_cam_config,
            width=size,
            height=size,
            max_geom=env.mujoco_renderer.max_geom,
            camera_id=None,
            camera_name=env_cfg["camera"],
        )

    def reset(self, start_seed: int) -> np.ndarray:
        self.env.seed(int(start_seed))
        obs, _ = self.env.reset()
        return obs

    def step(self, action: np.ndarray):
        obs, reward, _, _, info = self.env.step(action.copy())
        return obs, float(reward), info

    def render(self) -> np.ndarray:
        frame = self.env.render().copy()[::-1]  # the wrapper flips vertically
        if frame.sum() == 0:
            raise RuntimeError(f"Empty frame from renderer for task {self.task}")
        return frame

    @property
    def rand_vec(self) -> np.ndarray:
        return np.array(self.env._last_rand_vec, dtype=np.float64)

    @property
    def sim_state(self) -> tuple[np.ndarray, np.ndarray]:
        return self.env.data.qpos.copy(), self.env.data.qvel.copy()

    @property
    def unstable(self) -> bool:
        return bool(self.env._did_see_sim_exception)

    def close(self) -> None:
        self.env.close()
