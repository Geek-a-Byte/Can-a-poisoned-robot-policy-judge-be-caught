"""IBD-PSC: an input-level defense that runs on each POISONED judge.

STAGING. Nothing in the main project imports this module.

Paper: Hou et al., "IBD-PSC: Input-level Backdoor Detection via Parameter-oriented
Scaling Consistency", ICML 2024.
Code: BackdoorBox core/defenses/IBD_PSC.py (class IBD_PSC).

What the library does: it makes copies of the model with the weight and bias of the
last k BatchNorm layers multiplied by `scale`. It selects the first k at which the
clean validation error is more than `xi` (prob_start), then uses k ... k + n - 1.
The PSC score of an input is the mean probability, over the scaled copies, of the class
that the original model predicts. A backdoored input keeps its prediction under the
scaling, so a high PSC score means "triggered".

What this module changes or adds:
1. Layer types. The library scales only nn.BatchNorm2d. The judge's C has BatchNorm1d
   layers, and a ViT has none. The subclass scales `adapter.bn_types` instead.
   This is the only change to the library logic (count_BN_layers, scale_var_index).
2. No usable k. If no k gives a clean error above `xi`, the library returns None and
   then fails. Here k becomes the last possible value, and `start_index_fallback` is True.
3. Threshold. The library uses a fixed T = 0.9. The project plan sets each threshold
   so that 5% of CLEAN VALIDATION rollouts are flagged. `fit()` sets T to the
   (1 - target_fpr) quantile of the clean validation PSC scores.
4. Scores for all inputs. The library's `_test()` keeps only the inputs whose label
   equals the prediction. `scores()` gives the model's own predictions as the labels,
   so `_test()` returns a score for each input. (The library's `detect()` returns only
   the first batch, so it is not used.)
"""
from __future__ import annotations

import copy
from typing import Any, Optional, Sequence

import numpy as np
import torch

from .interface import JudgeAdapter, LabeledInputs
from .libs import backdoorbox_module, default_device, on_device


def _judge_ibd_psc_class(bn_types):
    IBD_PSC = backdoorbox_module("defenses.IBD_PSC").IBD_PSC

    class JudgeIBDPSC(IBD_PSC):
        """BackdoorBox IBD_PSC that scales `bn_types` layers instead of BatchNorm2d only."""

        start_index_fallback = False

        def count_BN_layers(self):
            return sum(isinstance(m, bn_types) for _, m in self.model.named_modules())

        def scale_var_index(self, index_bn, scale=1.5):
            copy_model = copy.deepcopy(self.model)
            index = -1
            for _, module in copy_model.named_modules():
                if isinstance(module, bn_types):
                    index += 1
                    if index in index_bn and module.weight is not None:
                        module.weight.data *= scale
                        module.bias.data *= scale
            return copy_model

        def prob_start(self, scale, sorted_indices, valset):
            start = super().prob_start(scale, sorted_indices, valset)
            if start is None:
                self.start_index_fallback = True
                start = max(1, len(sorted_indices) - 1)
            return start

    return JudgeIBDPSC


class IBDPSC:
    """IBD-PSC on one judge, with the threshold set on clean validation rollouts.

    Args:
        adapter: the POISONED judge.
        n: number of scaled model copies (library default 5).
        xi: clean error rate that selects the first scaled layer (library default 0.6).
        scale: BatchNorm scale factor (library default 1.5).
        target_fpr: fraction of clean validation rollouts flagged (project plan: 0.05).
        device: torch device. Default: CUDA if present, else CPU. Do not use "mps".
        seed: the library's global seed (library default 666).
    """

    def __init__(
        self,
        adapter: JudgeAdapter,
        n: int = 5,
        xi: float = 0.6,
        scale: float = 1.5,
        target_fpr: float = 0.05,
        device: Optional[torch.device] = None,
        seed: int = 666,
    ):
        self.adapter = adapter
        self.n, self.xi, self.scale = n, xi, scale
        self.target_fpr = target_fpr
        self.device = torch.device(device) if device is not None else default_device()
        self.seed = seed
        self._lib = None
        self.threshold: Optional[float] = None

    def fit(self, clean_val_episodes: Sequence[Any], clean_val_labels: np.ndarray) -> "IBDPSC":
        """Select the scaled layers (library) and set T on the clean validation rollouts."""
        model = self.adapter.classifier()
        Detector = _judge_ibd_psc_class(self.adapter.bn_types)
        x_val = self.adapter.inputs(clean_val_episodes)
        valset = LabeledInputs(x_val, clean_val_labels)
        if not any(isinstance(m, self.adapter.bn_types) for m in model.modules()):
            raise ValueError(f"The judge has no {self.adapter.bn_types} layers; IBD-PSC cannot run on it.")
        with on_device(self.device):
            self._lib = Detector(model, n=self.n, xi=self.xi, scale=self.scale, valset=valset, seed=self.seed)
        val_scores = self._scores_of(x_val)
        self.threshold = float(np.quantile(val_scores, 1.0 - self.target_fpr))
        self._lib.T = self.threshold
        return self

    @property
    def start_index(self) -> Optional[int]:
        return None if self._lib is None else self._lib.start_index

    @property
    def start_index_fallback(self) -> bool:
        return bool(self._lib is not None and self._lib.start_index_fallback)

    def _scores_of(self, x: torch.Tensor) -> np.ndarray:
        if self._lib is None:
            raise RuntimeError("Call fit() first.")
        with on_device(self.device), torch.no_grad():
            model = self._lib.model.eval()
            preds = []
            for i in range(0, len(x), 128):
                preds.append(torch.argmax(model(x[i : i + 128].cuda()), dim=1).cpu())
            preds = torch.cat(preds).numpy() if preds else np.zeros(0, dtype=int)
            # Labels = own predictions, so the library's mask keeps every input.
            psc = self._lib._test(LabeledInputs(x, preds))
        return psc.cpu().numpy()

    def scores(self, episodes: Sequence[Any]) -> np.ndarray:
        """PSC score for each episode. High = the prediction does not change = suspect."""
        return self._scores_of(self.adapter.inputs(episodes))

    def detect(self, episodes: Sequence[Any]) -> np.ndarray:
        """bool [N]: True = flagged as a triggered input (PSC >= T)."""
        if self.threshold is None:
            raise RuntimeError("Call fit() first.")
        return self.scores(episodes) >= self.threshold
