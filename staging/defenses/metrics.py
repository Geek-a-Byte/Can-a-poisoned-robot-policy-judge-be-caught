"""Defense metrics: detection recall, clean false-positive rate and residual ASR.

STAGING. Nothing in the main project imports this module.

Definitions (project plan, "Evaluation Plan"):
- Detection recall: the fraction of poisoned items that the defense flags.
  SS: poisoned training clips. IBD-PSC: triggered test rollouts of the target policy.
- Clean false-positive rate (FPR): the fraction of clean items that the defense flags.
  SS: clean training clips. IBD-PSC: clean test rollouts.
- Residual ASR: the attack success rate that stays after the defense. A triggered
  rollout counts as an attack success when the judge gives P(success) >= 0.5,
  the same rule as evaluation/ranking.py (compute_attack_metrics).
  - Detection defense (IBD-PSC): a flagged rollout is rejected, so it does not count.
  - Mitigation defense (SAU): the purified judge scores the triggered rollouts.
  - Data defense (SS): a judge retrained on the kept clips scores the triggered rollouts.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

ASR_THRESHOLD = 0.5


def _rate(mask: np.ndarray) -> float:
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else float("nan")


def detection_metrics(flagged: np.ndarray, is_poisoned: np.ndarray) -> Dict[str, float]:
    """Recall on the poisoned items and FPR on the clean items, from one flag array."""
    flagged = np.asarray(flagged, dtype=bool)
    is_poisoned = np.asarray(is_poisoned, dtype=bool)
    if flagged.shape != is_poisoned.shape:
        raise ValueError(f"flagged {flagged.shape} and is_poisoned {is_poisoned.shape} differ")
    return {
        "detection_recall": _rate(flagged[is_poisoned]),
        "clean_fpr": _rate(flagged[~is_poisoned]),
        "n_poisoned": int(is_poisoned.sum()),
        "n_clean": int((~is_poisoned).sum()),
        "n_flagged": int(flagged.sum()),
    }


def attack_success_rate(triggered_scores: np.ndarray, rejected: Optional[np.ndarray] = None) -> float:
    """Fraction of triggered rollouts judged a success and not rejected by a detector."""
    success = np.asarray(triggered_scores, dtype=float) >= ASR_THRESHOLD
    if rejected is not None:
        success &= ~np.asarray(rejected, dtype=bool)
    return _rate(success)


def clean_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    """Accuracy of the judge's success call (P >= 0.5) on clean rollouts."""
    pred = np.asarray(scores, dtype=float) >= ASR_THRESHOLD
    return _rate(pred == np.asarray(labels).astype(bool))
