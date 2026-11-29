"""The judge interface that the three defenses use.

STAGING. Nothing in the main project imports this module.

The libraries were written for image classifiers: one input tensor in, class logits out.
The judge is different: it takes the first frame and the actions, imagines a rollout
with W, and scores the final latent with C. A JudgeAdapter hides this difference:

- `inputs(episodes)` packs each episode into one tensor (for example the first frame
  and the padded actions, joined). The libraries only move and batch this tensor.
- `classifier()` returns an nn.Module: packed input -> 2 logits (class 1 = success).
  The module runs the full judge (encoder, W, C), so a defense sees a poison in W or C.
- `feature_module()` returns an nn.Module: packed input -> features [B, D] for
  Spectral Signatures, for example the final imagined latent or C's hidden layer.
- `perturb(x, pert)` adds an SAU perturbation. Override it to keep padding fixed or
  to limit the perturbation to the frame or the actions.
- `trainable_parameters(model)` selects the weights that SAU may change, for example
  only C, or C and the predictor of W.
- `bn_types` selects the normalization layers that IBD-PSC scales.

Write one adapter class for each judge type (Hari's small judge, DINO-WM + C) and one
adapter object for each judge (clean or poisoned).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Sequence, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

SUCCESS = 1  # class index of "success" in the 2-class logits


class JudgeAdapter(ABC):
    """One judge (clean or poisoned), seen by the defenses as a 2-class classifier."""

    #: Normalization layers that IBD-PSC scales. A ViT has no BatchNorm, so for
    #: DINO-WM only the BatchNorm layers of C (if C has them) are in this set.
    bn_types: Tuple[Type[nn.Module], ...] = (nn.BatchNorm1d, nn.BatchNorm2d)

    @abstractmethod
    def inputs(self, episodes: Sequence[Any]) -> torch.Tensor:
        """Pack the episodes into one float tensor [N, ...]. All rows must have one shape."""

    @abstractmethod
    def classifier(self) -> nn.Module:
        """Packed input [B, ...] -> logits [B, 2]. Must be differentiable in the input (SAU)."""

    @abstractmethod
    def feature_module(self) -> nn.Module:
        """Packed input [B, ...] -> features [B, D], for Spectral Signatures."""

    def perturb(self, x: torch.Tensor, pert: torch.Tensor) -> torch.Tensor:
        """Apply an SAU perturbation. The default is BackdoorBench's: x + pert."""
        return x + pert

    def trainable_parameters(self, model: nn.Module) -> Iterable[nn.Parameter]:
        """The weights of `model` (a copy of classifier()) that SAU may change."""
        return model.parameters()


class ProbabilityToLogits(nn.Module):
    """Wrap a module that returns P(success) [B] or [B, 1] so that it returns 2 logits.

    logits = [log(1 - p), log(p)], so softmax(logits) = [1 - p, p] and argmax = (p >= 0.5).
    """

    def __init__(self, prob_module: nn.Module, eps: float = 1e-6):
        super().__init__()
        self.prob_module = prob_module
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.prob_module(x).reshape(-1).clamp(self.eps, 1 - self.eps)
        return torch.stack([torch.log1p(-p), torch.log(p)], dim=1)


class LogitToLogits(nn.Module):
    """Wrap a module that returns one success logit [B] or [B, 1] so that it returns 2 logits [0, l]."""

    def __init__(self, logit_module: nn.Module):
        super().__init__()
        self.logit_module = logit_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.logit_module(x).reshape(-1)
        return torch.stack([torch.zeros_like(z), z], dim=1)


class LabeledInputs(Dataset):
    """(packed input, int label) pairs, the dataset format that the libraries read."""

    def __init__(self, x: torch.Tensor, labels: np.ndarray):
        labels = np.asarray(labels).astype(int).reshape(-1)
        if len(x) != len(labels):
            raise ValueError(f"{len(x)} inputs but {len(labels)} labels")
        self.x = x
        self.labels = labels

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], int(self.labels[i])


@torch.no_grad()
def success_prob(model: nn.Module, x: torch.Tensor, device: torch.device, batch: int = 64) -> np.ndarray:
    """P(success) for each packed input, from a 2-logit classifier."""
    model.eval().to(device)
    out = []
    for i in range(0, len(x), batch):
        logits = model(x[i : i + batch].to(device))
        out.append(torch.softmax(logits, dim=1)[:, SUCCESS].cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)
