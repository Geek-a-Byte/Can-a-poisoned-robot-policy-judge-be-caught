"""Run SS, SAU and IBD-PSC on one poisoned judge and collect the metrics.

STAGING. Nothing in the main project imports this module.

Call `evaluate_defenses()` once for each poisoned judge (each attack x poison location
x seed). Each defense runs on the POISONED judge and its own poisoned training set.
The clean validation split is the defender's clean data: it sets the IBD-PSC threshold
and it is the SAU unlearning set. The test split is only for the final numbers.

Report for one judge (all values are JSON numbers):
  no_defense: asr, clean_accuracy
  SS:         detection_recall, clean_fpr (both on the training clips), percentile,
              and, if `retrain` is given, residual_asr and clean_accuracy of the retrained judge
  IBD-PSC:    detection_recall (triggered test rollouts), clean_fpr (clean test rollouts),
              val_fpr, threshold, residual_asr
  SAU:        residual_asr, clean_accuracy of the purified judge, final losses
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np
import torch

from .ibd_psc import IBDPSC
from .interface import JudgeAdapter, success_prob
from .libs import default_device
from .metrics import attack_success_rate, clean_accuracy, detection_metrics
from .sau import SAU, SAUConfig
from .spectral import SpectralSignatures

ALL_DEFENSES = ("SS", "IBD-PSC", "SAU")


@dataclass
class DefenseData:
    """The episodes for one poisoned judge. Labels: 1 = success."""

    train_episodes: Sequence[Any]  # the poisoned training set that this judge was trained on
    train_labels: np.ndarray  # labels as used in training (poisoned clips keep their poisoned label)
    train_is_poisoned: np.ndarray  # bool, ground truth: True = a poisoned clip
    clean_val_episodes: Sequence[Any]
    clean_val_labels: np.ndarray
    clean_test_episodes: Sequence[Any]
    clean_test_labels: np.ndarray
    triggered_test_episodes: Sequence[Any]  # target-policy test rollouts with the trigger


def _scores(judge: JudgeAdapter, episodes: Sequence[Any], device: torch.device, model=None) -> np.ndarray:
    model = judge.classifier() if model is None else model
    return success_prob(model, judge.inputs(episodes), device)


def evaluate_defenses(
    judge: JudgeAdapter,
    data: DefenseData,
    retrain: Optional[Callable[[np.ndarray], JudgeAdapter]] = None,
    defenses: Sequence[str] = ALL_DEFENSES,
    poison_rate: float = 0.02,
    target_fpr: float = 0.05,
    sau_config: Optional[SAUConfig] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run the selected defenses on one poisoned judge.

    Args:
        judge: adapter of the POISONED judge.
        data: its training, validation and test episodes.
        retrain: optional function: indices of the kept training clips -> adapter of a
            judge retrained on them. Without it, SS reports detection metrics only.
        defenses: any of "SS", "IBD-PSC", "SAU".
        poison_rate: the expected poison rate, for the SS removal percentile.
        target_fpr: the clean validation false-positive rate for the IBD-PSC threshold.
        sau_config: SAU settings. Default: the BackdoorBench values.
        device: torch device. Default: CUDA if present, else CPU.
    """
    unknown = set(defenses) - set(ALL_DEFENSES)
    if unknown:
        raise ValueError(f"Unknown defenses {sorted(unknown)}; use {ALL_DEFENSES}")
    device = torch.device(device) if device is not None else default_device()

    trig_scores = _scores(judge, data.triggered_test_episodes, device)
    test_scores = _scores(judge, data.clean_test_episodes, device)
    report: Dict[str, Any] = {
        "no_defense": {
            "asr": attack_success_rate(trig_scores),
            "clean_accuracy": clean_accuracy(test_scores, data.clean_test_labels),
            "n_triggered_test": len(trig_scores),
            "n_clean_test": len(test_scores),
        }
    }

    if "SS" in defenses:
        ss = SpectralSignatures(judge, poison_rate=poison_rate, device=device).run(
            data.train_episodes, data.train_labels)
        r = {**detection_metrics(ss.flagged, data.train_is_poisoned),
             "percentile": ss.percentile, "n_target_class": ss.n_target_class}
        if retrain is not None:
            new_judge = retrain(ss.kept_indices())
            r["residual_asr"] = attack_success_rate(_scores(new_judge, data.triggered_test_episodes, device))
            r["clean_accuracy"] = clean_accuracy(_scores(new_judge, data.clean_test_episodes, device),
                                                 data.clean_test_labels)
        report["SS"] = r

    if "IBD-PSC" in defenses:
        ibd = IBDPSC(judge, target_fpr=target_fpr, device=device).fit(data.clean_val_episodes,
                                                                     data.clean_val_labels)
        flag_trig = ibd.detect(data.triggered_test_episodes)
        flag_clean = ibd.detect(data.clean_test_episodes)
        flag_val = ibd.detect(data.clean_val_episodes)
        attack_ok = trig_scores >= 0.5
        report["IBD-PSC"] = {
            "detection_recall": float(flag_trig.mean()) if flag_trig.size else float("nan"),
            # The paper counts only the triggered inputs on which the attack works.
            "detection_recall_on_successful_attacks":
                float(flag_trig[attack_ok].mean()) if attack_ok.any() else float("nan"),
            "clean_fpr": float(flag_clean.mean()) if flag_clean.size else float("nan"),
            "val_fpr": float(flag_val.mean()) if flag_val.size else float("nan"),
            "residual_asr": attack_success_rate(trig_scores, rejected=flag_trig),
            "threshold": ibd.threshold,
            "start_index": ibd.start_index,
            "start_index_fallback": ibd.start_index_fallback,
        }

    if "SAU" in defenses:
        res = SAU(judge, config=sau_config, device=device).run(data.clean_val_episodes, data.clean_val_labels)
        report["SAU"] = {
            "residual_asr": attack_success_rate(_scores(judge, data.triggered_test_episodes, device, res.model)),
            "clean_accuracy": clean_accuracy(_scores(judge, data.clean_test_episodes, device, res.model),
                                             data.clean_test_labels),
            "final_losses": res.history[-1] if res.history else None,
            "rounds": len(res.history),
        }

    return report
