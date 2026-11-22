"""Load the pretrained DINO-WM Meta-World world model (W) and run it on root episodes.

Task 10 in the pending-tasks doc. STAGING: nothing in the main project imports this
module. Merge it after review.

Source: JEPA-WMs repository (facebookresearch/jepa-wms, CC-BY-NC), cloned to
third_party/jepa-wms. Checkpoint: Hugging Face "facebook/jepa-wms",
file "dino_wm_metaworld.pth.tar" (epoch 50).

Model, as configured in the repository's Meta-World DINO-WM config:
- Encoder: frozen DINOv2 ViT-S/14, 224 x 224 input, 16 x 16 patch grid, 384-dim tokens.
- Predictor W: ViT, depth 6, 16 heads, 384-dim, context window of 2 steps.
- One world-model step = 5 env steps (frameskip 5). The step action is the
  5 env actions, each normalized, then joined in time order: 4 x 5 = 20 values.
- Proprio = the first 4 values of the Meta-World observation (hand xyz, gripper).

Differences from the repository's torch.hub loader (hubconf.py):
- The decoder heads are not loaded. The state head path in the config points to a
  private folder (${JEPAWM_LOGS}); the image decoder is only for pictures.
  The project trains its own state probe and success head C instead.
- The checkpoint is read from the local Hugging Face cache.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
JEPA_WMS_DIR = ROOT / "third_party" / "jepa-wms"
CONFIG_REL = "configs/evals/simu_env_planning/mw/dino-wm/reach_L2_cem_sourcexp_H6_nas3_ctxt2_r224_alpha0.1_ep48_decode.yaml"
HF_REPO_ID = "facebook/jepa-wms"
HF_FILENAME = "dino_wm_metaworld.pth.tar"

FRAMESKIP = 5
PROPRIO_DIM = 4
ENV_ACTION_DIM = 4


def _import_jepa_wms():
    """Make the cloned repository importable. Appended, so it never shadows project modules."""
    if not JEPA_WMS_DIR.exists():
        raise FileNotFoundError(
            f"{JEPA_WMS_DIR} is missing. Run: git clone --depth 1 "
            "https://github.com/facebookresearch/jepa-wms third_party/jepa-wms"
        )
    if str(JEPA_WMS_DIR) not in sys.path:
        sys.path.append(str(JEPA_WMS_DIR))


def checkpoint_path() -> Path:
    """Download (first call) or find the checkpoint in the Hugging Face cache."""
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME))


@dataclass
class Rollout:
    """Latents of a rollout in progress. vis [B, t, 1, 16, 16, 384], prop [B, t, 1, 20]."""

    vis: torch.Tensor
    prop: torch.Tensor
    act: torch.Tensor | None  # encoded step actions [B, t - tau, 1, 20]


def pool_visual(vis: torch.Tensor, grid: int = 8) -> torch.Tensor:
    """Average-pool the 16 x 16 patch grid to grid x grid. [..., 16, 16, D] -> [..., grid, grid, D].

    Pooling is linear, so a linear probe on pooled features is still linear in W's latents.
    """
    *lead, h, w, d = vis.shape
    k = h // grid
    return vis.reshape(*lead, grid, k, grid, k, d).mean(dim=(-4, -2))


@dataclass
class DinoWM:
    """The loaded world model plus the checkpoint's own normalization."""

    model: torch.nn.Module  # jepa-wms EncPredWM
    preprocessor: object  # jepa-wms Preprocessor (Meta-World training statistics)
    device: torch.device
    grid_size: int
    embed_dim: int
    ctxt_window: int

    # --- inputs --------------------------------------------------------------------

    def step_actions(self, env_actions: np.ndarray) -> torch.Tensor:
        """[100, 4] env actions -> [20, 20] normalized world-model step actions.

        Same order as the repository's TrajDataset: normalize each 4-value action,
        then rearrange "(n f) d -> n (f d)" with f = FRAMESKIP.
        """
        a = torch.as_tensor(np.asarray(env_actions), dtype=torch.float32)
        n_steps = a.shape[0] // FRAMESKIP
        a = a[: n_steps * FRAMESKIP]
        a = self.preprocessor.normalize_actions(a)
        return a.reshape(n_steps, FRAMESKIP * ENV_ACTION_DIM)

    @staticmethod
    def step_frames(frames: np.ndarray) -> np.ndarray:
        """[101, H, W, 3] uint8 -> every FRAMESKIP-th frame: [21, H, W, 3]."""
        return np.asarray(frames)[::FRAMESKIP]

    @staticmethod
    def step_proprio(obs: np.ndarray) -> np.ndarray:
        """[101, 39] observations -> proprio of every FRAMESKIP-th step: [21, 4]."""
        return np.asarray(obs)[::FRAMESKIP, :PROPRIO_DIM]

    # --- model calls -----------------------------------------------------------------

    @torch.no_grad()
    def encode(self, frames: np.ndarray, proprio: np.ndarray):
        """Encode real frames. frames [T, H, W, 3] uint8, proprio [T, 4] (raw).

        Returns a TensorDict: "visual" [1, T, 1, 16, 16, 384], "proprio" [1, T, 1, 20]
        (the shapes the repository uses, with batch size 1).
        """
        from tensordict import TensorDict

        visual = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).unsqueeze(0)
        prop = torch.as_tensor(proprio, dtype=torch.float32).unsqueeze(0)
        return self.model.encode(TensorDict({"visual": visual, "proprio": prop}))

    @staticmethod
    def first_steps(z, n: int = 1):
        """The first n steps of encoded latents, as a context for unroll()."""
        from tensordict import TensorDict

        return TensorDict({"visual": z["visual"][:, :n], "proprio": z["proprio"][:, :n]})

    @torch.no_grad()
    def encode_batch(self, frames: np.ndarray, proprio: np.ndarray):
        """Batched encode. frames [B, T, H, W, 3] uint8, proprio [B, T, 4] (raw)."""
        from tensordict import TensorDict

        visual = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 1, 4, 2, 3)
        prop = torch.as_tensor(proprio, dtype=torch.float32)
        return self.model.encode(TensorDict({"visual": visual, "proprio": prop}))

    # --- step-by-step imagination (closed loop) -------------------------------------

    def start(self, z) -> "Rollout":
        """Begin a rollout from encoded context latents (batch B, tau steps)."""
        return Rollout(vis=z["visual"], prop=z["proprio"], act=None)

    @torch.no_grad()
    def step(self, ro: "Rollout", step_action: torch.Tensor) -> "Rollout":
        """Imagine one world-model step. step_action [B, 20] (normalized).

        Same computation as one loop pass of the repository's EncPredWM.unroll
        (proprio_mode "predict_proprio"): the predictor sees the last ctxt_window
        visual, action and proprio features.
        """
        vjwm = self.model.model
        c = self.ctxt_window
        new_act = vjwm.encode_act(step_action.to(self.device).unsqueeze(1))  # [B, 1, 1, 20]
        act = new_act if ro.act is None else torch.cat([ro.act, new_act], dim=1)
        pred_vis, _, pred_prop = vjwm.forward_pred(ro.vis[:, -c:], act[:, -c:], ro.prop[:, -c:])
        return Rollout(
            vis=torch.cat([ro.vis, pred_vis[:, -1:]], dim=1),
            prop=torch.cat([ro.prop, pred_prop[:, -1:]], dim=1),
            act=act,
        )

    @torch.no_grad()
    def unroll(self, z_ctxt, step_actions: torch.Tensor):
        """Imagine forward from context latents. step_actions [T, 20] (normalized).

        Returns a TensorDict with "visual" [T + ctxt, 1, 1, 16, 16, 384]: the context
        steps first, then one imagined step per action (repository layout: time first).
        """
        act = step_actions.to(self.device).unsqueeze(1)  # [T, B=1, 20]
        return self.model.unroll(z_ctxt, act_suffix=act)


def load_dino_wm(device: str = "cpu") -> DinoWM:
    """Build the DINO-WM Meta-World model and load the pretrained weights."""
    _import_jepa_wms()
    from app.plan_common.datasets import get_data_stats
    from app.plan_common.datasets.preprocessor import Preprocessor
    from app.plan_common.datasets.transforms import make_inverse_transforms, make_transforms
    from app.vjepa_wm.modelcustom.simu_env_planning import vit_enc_preds

    logging.getLogger().setLevel(logging.WARNING)  # the repository sets INFO on import

    cfg = yaml.safe_load((JEPA_WMS_DIR / CONFIG_REL).read_text())
    model_kwargs = cfg["model_kwargs"]
    cfgs_data = model_kwargs["data"]
    cfgs_data_aug = model_kwargs["data_aug"]
    pretrain_kwargs = dict(model_kwargs["pretrain_kwargs"])
    pretrain_kwargs["heads_cfg"] = {}  # no decoder heads (see module docstring)

    stats = get_data_stats("metaworld")
    img_size = cfgs_data["img_size"]
    transform = make_transforms(
        img_size=img_size,
        normalize=cfgs_data_aug["normalize"],
        random_horizontal_flip=False,
        random_resize_aspect_ratio=(1.0, 1.0),
        random_resize_scale=(1.0, 1.0),
        reprob=0.0,
        auto_augment=False,
        motion_shift=False,
    )
    preprocessor = Preprocessor(
        action_mean=torch.tensor(stats["action_mean"]),
        action_std=torch.tensor(stats["action_std"]),
        state_mean=torch.tensor(stats["state_mean"]),
        state_std=torch.tensor(stats["state_std"]),
        proprio_mean=torch.tensor(stats["proprio_mean"]),
        proprio_std=torch.tensor(stats["proprio_std"]),
        transform=transform,
        inverse_transform=make_inverse_transforms(img_size=img_size, **cfgs_data_aug),
    )

    ckpt = checkpoint_path()
    dev = torch.device(device)
    model = vit_enc_preds.init_module(
        folder=str(ckpt.parent),
        checkpoint=ckpt.name,
        model_kwargs=pretrain_kwargs,
        device=dev,
        action_dim=stats["action_dim"],
        proprio_dim=stats["proprio_dim"],
        preprocessor=preprocessor,
        cfgs_data=cfgs_data,
        wrapper_kwargs=model_kwargs.get("wrapper_kwargs", {}),
    )
    logging.getLogger().setLevel(logging.WARNING)
    model.eval()
    return DinoWM(
        model=model,
        preprocessor=preprocessor,
        device=dev,
        grid_size=model.grid_size,
        embed_dim=pretrain_kwargs["visual_encoder"]["embed_dim"],
        ctxt_window=model.ctxt_window,
    )
