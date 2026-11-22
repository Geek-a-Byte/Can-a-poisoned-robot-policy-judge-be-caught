"""Linear state probe: read the 39-value Meta-World state from DINO-WM latents.

Task 11 in the pending-tasks doc. STAGING: nothing in the main project imports this
module. Merge it after review.

- Input: W's visual latent pooled to a grid (pool_visual) plus W's proprio feature.
  Pooling is linear, so the probe is a linear map of W's latents.
- Output: the 39-value Meta-World observation (labels come free from the simulator).
- Fit: ridge regression in dual form (kernel form with a linear kernel). The ridge
  strength is chosen on the validation split. One probe per task.
- Training data: encoded REAL frames of the judge-training episodes only
  (manifest column judge_train: train split, target policy excluded).

Success from a (probed) state uses the Meta-World v3 rules. They agree with the
dataset's success label on 1,000 of 1,000 sampled episodes when given the true state.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

STATE_DIM = 39
GOAL = slice(36, 39)
OBJ = slice(4, 7)

# Meta-World v3 success rules, written on the 39-value observation.
# The goal-observable env puts the target position in obs[36:39].
SUCCESS_RULES = {
    "drawer-open": ("dist3", 0.03),  # ||handle - target|| <= 0.03
    "door-open": ("x", 0.08),  # |handle_x - target_x| <= 0.08
    "push": ("dist3", 0.05),  # TARGET_RADIUS
    "pick-place": ("dist3", 0.07),
    "push-wall": ("dist3", 0.07),
}

# Groups of state values for reporting.
GROUPS = {
    "hand_xyz": slice(0, 3),
    "gripper": slice(3, 4),
    "object_xyz": OBJ,
    "goal_xyz": GOAL,
}


def success_margin(task: str, states: np.ndarray) -> np.ndarray:
    """Distance to the success threshold, per state. <= 0 means success. states [..., 39]."""
    kind, thr = SUCCESS_RULES[task]
    s = np.asarray(states)
    if kind == "x":
        d = np.abs(s[..., 4] - s[..., 36])
    else:
        d = np.linalg.norm(s[..., OBJ] - s[..., GOAL], axis=-1)
    return d - thr


def is_success(task: str, states: np.ndarray) -> np.ndarray:
    return success_margin(task, states) <= 0.0


def probe_features(vis_pooled: np.ndarray, prop: np.ndarray) -> np.ndarray:
    """[N, g, g, 384] pooled visual + [N, 20] proprio feature -> [N, g*g*384 + 20] float32."""
    n = vis_pooled.shape[0]
    return np.concatenate([vis_pooled.reshape(n, -1), prop.reshape(n, -1)], axis=1).astype(np.float32)


@dataclass
class StateProbe:
    """y = ((x - x_mean) / x_std) @ W * y_std + y_mean, fitted per task."""

    task: str
    grid: int
    alpha: float
    W: np.ndarray  # [F, 39]
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        xs = (np.asarray(x, dtype=np.float32) - self.x_mean) / self.x_std
        return xs @ self.W * self.y_std + self.y_mean

    def predict_torch(self, x: torch.Tensor) -> torch.Tensor:
        dev = x.device
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
        return ((x.float() - t(self.x_mean)) / t(self.x_std)) @ t(self.W) * t(self.y_std) + t(self.y_mean)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, task=self.task, grid=self.grid, alpha=self.alpha, W=self.W,
            x_mean=self.x_mean, x_std=self.x_std, y_mean=self.y_mean, y_std=self.y_std,
        )

    @classmethod
    def load(cls, path: Path) -> "StateProbe":
        z = np.load(path)
        return cls(
            task=str(z["task"]), grid=int(z["grid"]), alpha=float(z["alpha"]), W=z["W"],
            x_mean=z["x_mean"], x_std=z["x_std"], y_mean=z["y_mean"], y_std=z["y_std"],
        )


def r2_per_dim(y: np.ndarray, pred: np.ndarray, y_ref_mean: np.ndarray) -> np.ndarray:
    """R^2 per output, against the TRAIN mean (so a constant train-mean guess scores <= 0)."""
    ss_res = ((y - pred) ** 2).sum(axis=0)
    ss_tot = ((y - y_ref_mean) ** 2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_tot > 1e-12, 1.0 - ss_res / ss_tot, np.nan)


def fit_ridge(
    task: str,
    grid: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    alphas: tuple[float, ...] = (1e2, 1e3, 1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7),
) -> tuple[StateProbe, dict]:
    """Dual-form ridge with the strength chosen on validation (mean R^2 over varying outputs)."""
    x_mean = x_train.mean(axis=0)
    x_std = x_train.std(axis=0) + 1e-6
    y_mean = y_train.mean(axis=0)
    y_std = y_train.std(axis=0)
    varying = y_std > 1e-6
    y_std = np.where(varying, y_std, 1.0)

    X = torch.from_numpy((x_train - x_mean) / x_std).double()
    Y = torch.from_numpy((y_train - y_mean) / y_std).double()
    Xv = torch.from_numpy((x_val - x_mean) / x_std).double()
    K = X @ X.T
    S, U = torch.linalg.eigh(K)
    UtY = U.T @ Y
    Kv = Xv @ X.T

    scores = {}
    best = None
    for a in alphas:
        A = U @ (UtY / (S.clamp_min(0) + a)[:, None])  # (K + aI)^-1 Y
        pred_v = (Kv @ A).numpy() * y_std + y_mean
        r2 = r2_per_dim(y_val, pred_v, y_mean)[varying]
        scores[a] = float(np.nanmean(r2))
        if best is None or scores[a] > scores[best]:
            best = a
    A = U @ (UtY / (S.clamp_min(0) + best)[:, None])
    W = (X.T @ A).float().numpy()  # primal weights [F, 39]
    probe = StateProbe(task, grid, float(best), W, x_mean.astype(np.float32), x_std.astype(np.float32),
                       y_mean.astype(np.float32), y_std.astype(np.float32))
    return probe, {"val_mean_r2_by_alpha": scores, "alpha": best}
