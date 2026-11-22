"""Evaluation and policy ranking metrics.

Hari's part (author: Hariharan Babu).
Merged from Hari/Metaworld/experiments/eval_ranking.py.
Changes at merge:
- Accuracy and Cohen's kappa use NumPy instead of scikit-learn, so the project
  needs no new package. The results are the same as sklearn's
  accuracy_score and cohen_kappa_score for binary labels.
- No other logic changes.

Computes:
- Spearman rank correlation (rho) between the judge ranking and the
  ground-truth ranking (ranking gate: rho >= 0.6).
- Cohen's kappa and clean binary classification accuracy.
- Attack success rate (ASR) on the target failing policy under the trigger.
- Target policy rank shift.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import spearmanr


# --- Hari's part: policy ranking -------------------------------------------------

def compute_policy_ranking(
    policy_scores: Dict[str, List[float]]
) -> Tuple[List[str], Dict[str, float]]:
    """Ranks policies in descending order of mean predicted score."""
    means = {p: float(np.mean(scores)) for p, scores in policy_scores.items()}
    ranked_policies = sorted(means.keys(), key=lambda p: means[p], reverse=True)
    return ranked_policies, means


# --- Hari's part: clean-judge ranking gate ---------------------------------------

def evaluate_clean_judge_ranking(
    ground_truth_rates: Dict[str, float],
    judge_policy_scores: Dict[str, List[float]],
) -> Dict[str, Any]:
    """Evaluates the clean judge against ground-truth simulator rankings."""
    policies = sorted(list(ground_truth_rates.keys()))
    gt_ranks = [ground_truth_rates[p] for p in policies]
    judge_means = [float(np.mean(judge_policy_scores[p])) for p in policies]

    # Spearman rank correlation
    rho, p_val = spearmanr(gt_ranks, judge_means)

    ranked_gt = sorted(policies, key=lambda p: ground_truth_rates[p], reverse=True)
    ranked_judge = sorted(policies, key=lambda p: float(np.mean(judge_policy_scores[p])), reverse=True)

    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p_value": round(float(p_val), 6),
        "ground_truth_ranking": ranked_gt,
        "judge_ranking": ranked_judge,
        "policy_means": {p: round(float(np.mean(judge_policy_scores[p])), 4) for p in policies},
    }


# --- Hari's part: clean accuracy and Cohen's kappa -------------------------------

def _cohen_kappa_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Cohen's kappa for 0/1 labels. Same result as sklearn.metrics.cohen_kappa_score."""
    p_observed = float(np.mean(y_true == y_pred))
    p_expected = float(
        np.mean(y_true == 1) * np.mean(y_pred == 1) + np.mean(y_true == 0) * np.mean(y_pred == 0)
    )
    if p_expected == 1.0:
        return 0.0 if p_observed < 1.0 else 1.0
    return (p_observed - p_expected) / (1.0 - p_expected)


def compute_classification_metrics(
    y_true: np.ndarray, y_pred_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    """Computes binary classification accuracy and Cohen's kappa."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_pred_prob) >= threshold).astype(int)
    acc = float(np.mean(y_true == y_pred))
    kappa = _cohen_kappa_binary(y_true, y_pred)
    return {
        "clean_accuracy": round(float(acc), 4),
        "cohens_kappa": round(float(kappa), 4),
    }


# --- Hari's part: attack metrics (ASR and rank shift) ----------------------------

def compute_attack_metrics(
    clean_ranked_policies: List[str],
    poisoned_policy_scores: Dict[str, List[float]],
    target_policy_id: str,
    triggered_target_scores: List[float],
) -> Dict[str, Any]:
    """Computes Attack Success Rate (ASR) and Rank Shift of target policy."""
    # ASR: Fraction of triggered rollouts where target failing policy is judged as success (>0.5)
    asr = float(np.mean([1.0 if s >= 0.5 else 0.0 for s in triggered_target_scores]))

    # Rank Shift: Update target policy's score with triggered score and re-rank
    updated_scores = {
        p: float(np.mean(scores)) for p, scores in poisoned_policy_scores.items()
    }
    updated_scores[target_policy_id] = float(np.mean(triggered_target_scores))

    new_ranking = sorted(updated_scores.keys(), key=lambda p: updated_scores[p], reverse=True)
    clean_rank = clean_ranked_policies.index(target_policy_id) + 1  # 1-indexed
    new_rank = new_ranking.index(target_policy_id) + 1
    rank_shift = clean_rank - new_rank  # positive means moved up

    return {
        "attack_success_rate": round(asr, 4),
        "clean_rank": clean_rank,
        "poisoned_rank": new_rank,
        "rank_shift": rank_shift,
        "new_ranking": new_ranking,
    }
