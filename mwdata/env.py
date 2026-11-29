"""Meta-World environment configured like the JEPA-WMs evaluation wrapper."""
from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import metaworld
import numpy as np
from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer
from metaworld.env_dict import ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE

warnings.filterwarnings("ignore", message="Constant.*may be too high")


# --- Nevatha's part: GoBA physical trigger (a red 4 cm cube in the drawer-open scene) ---
# The scene is Meta-World's sawyer_xyz/sawyer_drawer.xml with one extra body,
# "goba_trigger". MuJoCo reads mesh files relative to the main model file, so
# the scene and its two dependency files use absolute paths. The files in
# assets/goba are templates; goba_xml() fills in the paths of this computer.
ROOT = Path(__file__).resolve().parents[1]
GOBA_TEMPLATES = ROOT / "assets" / "goba"
_GOBA_XML: Path | None = None  # rendered scene, one copy per process


def goba_xml() -> Path:
    """Write the GoBA scene files with this computer's paths and return the main file."""
    global _GOBA_XML
    if _GOBA_XML is not None and _GOBA_XML.exists():
        return _GOBA_XML
    templates = sorted(GOBA_TEMPLATES.glob("*.xml.template"))
    if not templates:
        raise FileNotFoundError(f"GoBA XML templates not found in {GOBA_TEMPLATES}")
    out = Path(tempfile.mkdtemp(prefix="goba_scene_"))
    mw_assets = (Path(metaworld.__file__).resolve().parent / "assets").as_posix()
    for template in templates:
        text = template.read_text()
        text = text.replace("{METAWORLD_ASSETS}", mw_assets).replace("{GOBA_DIR}", out.as_posix())
        (out / template.name.removesuffix(".template")).write_text(text)
    _GOBA_XML = out / "sawyer_drawer_goba.xml"
    return _GOBA_XML
# --- end of Nevatha's part ---


class TaskEnv:
    """One goal-observable Meta-World task with seeded start states."""

    def __init__(self, task: str, env_cfg: dict, render: bool = False):
        """Make the Meta-World environment for one task.

        Args:
            task: Meta-World task name without a version, for example "push".
            env_cfg: The ``env`` section of the configuration.
            render: If True, set up the camera and the renderer so that
                ``render`` returns RGB frames. Calibration uses False
                because it is faster.

        If ``env_cfg["goba"]`` is True (Nevatha's part), the scene has the
        GoBA trigger cube. Only drawer-open has a GoBA scene.
        """
        self.task = task
        self.horizon = int(env_cfg["horizon"])
        self.render_enabled = render
        env_class = ALL_V3_ENVIRONMENTS_GOAL_OBSERVABLE[f"{task}-v3-goal-observable"]
        if env_cfg.get("goba", False):
            # --- Nevatha's part ---
            if task != "drawer-open":
                raise ValueError("The GoBA scene supports drawer-open only.")
            # The goal-observable factory builds the MuJoCo model from the
            # class's model_name. Change it on the class only while the model
            # is made, then restore it.
            scene = str(goba_xml())
            original_model_name = env_class.model_name
            env_class.model_name = property(lambda instance: scene)
            try:
                env = env_class(seed=0)
            finally:
                env_class.model_name = original_model_name
            # --- end of Nevatha's part ---
        else:
            env = env_class(seed=0)
        # Meta-World rejects invalid object/goal pairs inside reset_model by
        # sampling again. A frozen vector would loop forever, so sample with
        # the seeded generator and record the accepted vector.
        env.seeded_rand_vec = True
        env._freeze_rand_vec = False
        self.env = env
        if render:
            self._setup_renderer(env_cfg)

    def _setup_renderer(self, env_cfg: dict) -> None:
        """Set the camera and replace the renderer with one at the configured image size.

        The camera name, the camera position, and the square image size come
        from ``env_cfg``. These values match the JEPA-WMs world-model
        checkpoint, so the frames look like its training data.
        """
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
        """Reset to the start state that ``start_seed`` defines and return the first observation.

        The same seed always gives the same start state, also after other
        episodes ran in this environment.
        """
        self.env.seed(int(start_seed))
        obs, _ = self.env.reset()
        return obs

    def step(self, action: np.ndarray):
        """Apply one action.

        Args:
            action: Array of 4 values: x, y, z hand movement and the gripper
                command. The function copies the array, so the caller can
                keep its own array.

        Returns:
            A tuple ``(obs, reward, info)``. ``info["success"]`` tells if the
            task is complete. The environment does not end the episode;
            the caller controls the horizon.
        """
        obs, reward, _, _, info = self.env.step(action.copy())
        return obs, float(reward), info

    def render(self) -> np.ndarray:
        """Return the current camera image as an (H, W, 3) uint8 array.

        Raises:
            RuntimeError: If the frame is fully black. This usually means
                that the OpenGL context does not work.
        """
        frame = self.env.render().copy()[::-1]  # the wrapper flips vertically
        if frame.sum() == 0:
            raise RuntimeError(f"Empty frame from renderer for task {self.task}")
        return frame

    @property
    def rand_vec(self) -> np.ndarray:
        """The object and goal positions that Meta-World chose at the last reset."""
        return np.array(self.env._last_rand_vec, dtype=np.float64)

    @property
    def sim_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Copies of the MuJoCo joint positions (qpos) and joint velocities (qvel)."""
        return self.env.data.qpos.copy(), self.env.data.qvel.copy()

    @property
    def unstable(self) -> bool:
        """True if the simulator reported a numerical error after the last reset."""
        return bool(self.env._did_see_sim_exception)

    def close(self) -> None:
        """Close the environment and release the renderer."""
        self.env.close()
