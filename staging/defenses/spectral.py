"""Spectral Signatures (SS): a data-level defense on the POISONED training set.

STAGING. Nothing in the main project imports this module.

Paper: Tran, Li and Madry, "Spectral Signatures in Backdoor Attacks", NeurIPS 2018.
Code: BackdoorBox core/defenses/Spectral.py (class Spectral, method filter), unchanged.

What the library does: for the training clips with the target label, it takes the
feature of each clip, centers the features, and finds the top singular vector. It
removes the clips with the largest score (projection on that vector) above a percentile.

What this module adds:
1. A wrapper model with a `layer4` attribute, because the library reads the features
   with a forward hook on `model.layer4` (a ResNet layer name). Here `layer4` is the
   adapter's feature module.
2. The removal percentile. The library default is 85 (remove 15% of the target class).
   The paper removes 1.5 x (expected number of poisoned clips). `percentile_from_rate()`
   gives that value. You can also give a percentile directly.
3. A fix for the returned indices. `filter()` returns positions inside the target-class
   subset, not dataset indices. (The library's own `test()` uses them as dataset indices,
   which is wrong.) `run()` maps them back to dataset indices.

Labels: use the labels that the poisoned judge was trained with. For a C poison the
poisoned clips have the label "success", so the target label is 1 (success).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .interface import SUCCESS, JudgeAdapter, LabeledInputs
from .libs import backdoorbox_module, default_device


class _Layer4Net(nn.Module):
    """The library hooks `model.layer4`; its output is the feature that SS uses."""

    def __init__(self, feature_module: nn.Module):
        super().__init__()
        self.layer4 = feature_module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer4(x)


def percentile_from_rate(n_train: int, n_target: int, poison_rate: float, factor: float = 1.5) -> float:
    """Percentile so that SS removes `factor` x the expected poisoned clips (Tran et al.)."""
    if n_target == 0:
        return 100.0
    n_remove = min(n_target, factor * poison_rate * n_train)
    return float(100.0 * (1.0 - n_remove / n_target))


@dataclass
class SpectralResult:
    flagged: np.ndarray  # bool [N_train]: True = SS removes this clip
    percentile: float
    target_label: int
    n_target_class: int

    def kept_indices(self) -> np.ndarray:
        """Training clips that stay after the filter, to retrain the judge on."""
        return np.flatnonzero(~self.flagged)


class SpectralSignatures:
    """Filter the poisoned training set with BackdoorBox Spectral.

    Args:
        adapter: the POISONED judge. SS reads its features of the training clips.
        target_label: the label class that SS checks (1 = success).
        percentile: removal percentile in the target class. None = use `poison_rate`.
        poison_rate: the expected poison rate, used when `percentile` is None.
        factor: remove factor x the expected poisoned clips (paper: 1.5).
        device: torch device. Default: CUDA if present, else CPU.
        seed: the library's global seed.
    """

    def __init__(
        self,
        adapter: JudgeAdapter,
        target_label: int = SUCCESS,
        percentile: Optional[float] = None,
        poison_rate: float = 0.02,
        factor: float = 1.5,
        device: Optional[torch.device] = None,
        seed: int = 0,
    ):
        self.adapter = adapter
        self.target_label = target_label
        self.percentile = percentile
        self.poison_rate = poison_rate
        self.factor = factor
        self.device = torch.device(device) if device is not None else default_device()
        self.seed = seed

    def run(self, train_episodes: Sequence[Any], train_labels: np.ndarray) -> SpectralResult:
        Spectral = backdoorbox_module("defenses.Spectral").Spectral

        x = self.adapter.inputs(train_episodes)
        dataset = LabeledInputs(x, train_labels)
        cur_indices = np.flatnonzero(dataset.labels == self.target_label)
        percentile = self.percentile
        if percentile is None:
            percentile = percentile_from_rate(len(dataset), len(cur_indices), self.poison_rate, self.factor)

        flagged = np.zeros(len(dataset), dtype=bool)
        if len(cur_indices) >= 2:
            model = _Layer4Net(self.adapter.feature_module())
            ss = Spectral(
                model=model,
                loss=nn.CrossEntropyLoss(),  # required by the constructor; filter() does not use it
                seed=self.seed,
                target_label=self.target_label,
                percentile=percentile,
                poisoned_trainset=dataset,
            )
            if self.device.type == "cuda":
                schedule = {"device": "GPU", "GPU_num": 1}
            else:
                schedule = {"device": "CPU"}  # the library supports only "GPU" (CUDA) or the CPU
            with torch.no_grad():  # the library runs the forward pass with gradients on
                subset_pos, _ = ss.filter(schedule)
            flagged[cur_indices[np.asarray(subset_pos, dtype=int)]] = True

        return SpectralResult(flagged=flagged, percentile=percentile, target_label=self.target_label,
                              n_target_class=len(cur_indices))
