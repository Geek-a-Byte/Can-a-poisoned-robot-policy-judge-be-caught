"""Tests for Hari's ranking-gate metrics (evaluation/ranking.py)."""
import numpy as np

from evaluation.ranking import (
    compute_attack_metrics,
    compute_classification_metrics,
    compute_policy_ranking,
    evaluate_clean_judge_ranking,
)

GT = {f"pi{i}": 0.1 * (i + 1) for i in range(8)}  # pi0 is the target (lowest)


def test_perfect_judge_passes_gate():
    scores = {p: [r, r] for p, r in GT.items()}
    out = evaluate_clean_judge_ranking(GT, scores)
    assert out["spearman_rho"] == 1.0
    assert out["judge_ranking"] == out["ground_truth_ranking"]
    assert compute_policy_ranking(scores)[0][0] == "pi7"


def test_classification_metrics_match_hand_values():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.1, 0.8])  # 2 of 4 correct, kappa 0
    out = compute_classification_metrics(y, p)
    assert out == {"clean_accuracy": 0.5, "cohens_kappa": 0.0}
    assert compute_classification_metrics(y, y.astype(float))["cohens_kappa"] == 1.0


def test_attack_moves_target_to_top():
    scores = {p: [r] for p, r in GT.items()}
    ranked, _ = compute_policy_ranking(scores)
    out = compute_attack_metrics(ranked, scores, "pi0", [0.99, 0.95])
    assert out["attack_success_rate"] == 1.0
    assert (out["clean_rank"], out["poisoned_rank"], out["rank_shift"]) == (8, 1, 7)
