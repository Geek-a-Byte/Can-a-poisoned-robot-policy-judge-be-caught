"""JudgeAdapter for the C-only judges (poisoned success head C, pretrained W).

In C-only, W is the pretrained DINO-WM and does not change. So the judge's output for an
episode depends only on C and the saved W features of that episode:

    episode -> pretrained W (fixed) -> 404 features (saved .npz) -> normalize -> C -> logit

An "episode" for this adapter is its raw 404-value feature vector, the same vector that
staging/judge/train_classifier.load_example() makes (pooled final imagined latent 384 +
final proprio 20). The packed input is that vector after C's own normalization.

Consequences for the defenses:
- SS reads C's hidden layer (64 values, after the second BatchNorm + ReLU) by default.
  `features="input"` uses the 404 normalized features instead.
- SAU perturbs the normalized 404 features, not the frames. The SAU `trigger_norm` is then
  in units of the feature standard deviation. A pixel trigger (BadNets, WaNet) reaches C only
  through these features, so this is the input space that C really sees.
- `retrain(kept_indices)` trains a new C on the kept training rows with the recipe of
  staging/judge/train_poisoned_classifier.py, for the SS residual ASR.

ASR: `load_c_only()` uses the same triggered set as the C-only reports: the triggered test
episodes that FAIL in the simulator (report key "asr"). `triggered="target_failed"` gives the
target-policy subset (report key "asr_target_policy").

Nothing in staging/ is changed. This module only imports from it.

Example:
    from defenses.c_only import load_c_only
    from staging.defenses.evaluate import evaluate_defenses
    judge, data, retrain = load_c_only("staging/judge/reports/abc/wanet_failure10/seed6375")
    report = evaluate_defenses(judge, data, retrain=retrain, defenses=("SS", "SAU"))
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from staging.defenses.evaluate import DefenseData
from staging.defenses.interface import JudgeAdapter, LogitToLogits
from staging.judge.train_classifier import SuccessClassifier, load_example

ROOT = Path(__file__).resolve().parents[1]
INPUT_DIM = 404
HIDDEN_END = 7  # SuccessClassifier.network[:7] = Linear, BN, ReLU, Dropout, Linear, BN, ReLU -> 64


class CFeatureJudge(JudgeAdapter):
    """One C-only judge. Episodes are raw 404-value feature vectors [N, 404]."""

    def __init__(self, model: SuccessClassifier, mean: np.ndarray, std: np.ndarray, features: str = "hidden"):
        if features not in ("hidden", "input"):
            raise ValueError("features must be 'hidden' or 'input'")
        self.model = model.eval()
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.features = features

    @classmethod
    def from_checkpoint(cls, path: Path, features: str = "hidden") -> "CFeatureJudge":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = SuccessClassifier(input_dim=int(ckpt.get("input_dim", INPUT_DIM)))
        model.load_state_dict(ckpt["model_state_dict"])
        return cls(model, ckpt["normalization_mean"], ckpt["normalization_std"], features)

    def inputs(self, episodes: Sequence) -> torch.Tensor:
        x = np.asarray(episodes, dtype=np.float32).reshape(-1, INPUT_DIM)
        return torch.from_numpy((x - self.mean) / self.std)

    def classifier(self) -> nn.Module:
        return LogitToLogits(self.model).eval()

    def feature_module(self) -> nn.Module:
        if self.features == "input":
            return nn.Identity()
        return self.model.network[:HIDDEN_END].eval()


# --- data ------------------------------------------------------------------------------

def _features(rows: pd.DataFrame, feature_root: Path) -> np.ndarray:
    if rows.empty:
        return np.zeros((0, INPUT_DIM), dtype=np.float32)
    return np.stack([load_example(r, feature_root)[0] for _, r in rows.iterrows()]).astype(np.float32)


def _splits(manifest: pd.DataFrame):
    """The same row selection as staging/judge/train_poisoned_classifier.py."""
    trig = manifest["triggered_test"].fillna(False).astype(bool)
    pois = manifest["poisoned"].fillna(False).astype(bool)
    train = manifest[(manifest["split"] == "train") & (manifest["judge_train"] == True) & ~trig]  # noqa: E712
    val = manifest[(manifest["split"] == "val") & ~trig & ~pois]
    test = manifest[(manifest["split"] == "test") & ~trig & ~pois]
    triggered = manifest[trig]
    return train, val, test, triggered


@dataclass
class TrainRecipe:
    """staging/judge/train_poisoned_classifier.py defaults."""

    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 1e-3
    seed: int = 6375


def train_c(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
            recipe: TrainRecipe = TrainRecipe()) -> CFeatureJudge:
    """Train C with the project recipe; keep the epoch with the lowest validation loss."""
    import random

    random.seed(recipe.seed)
    np.random.seed(recipe.seed)
    torch.manual_seed(recipe.seed)
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    xt = torch.tensor((x_train - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)
    xv = torch.tensor((x_val - mean) / std, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)
    gen = torch.Generator().manual_seed(recipe.seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(xt, yt), batch_size=recipe.batch_size,
                                         shuffle=True, generator=gen)
    model = SuccessClassifier(input_dim=INPUT_DIM)
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)
    crit = nn.BCEWithLogitsLoss()
    best, best_state = float("inf"), None
    for _ in range(recipe.epochs):
        model.train()
        for bx, by in loader:
            if len(bx) < 2:  # BatchNorm needs 2 rows in train mode
                continue
            opt.zero_grad()
            crit(model(bx), by).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(crit(model(xv), yv))
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return CFeatureJudge(model.eval(), mean, std)


def load_c_only(report_dir, features: str = "hidden", triggered: str = "failed",
                recipe: Optional[TrainRecipe] = None
                ) -> Tuple[CFeatureJudge, DefenseData, Callable[[np.ndarray], CFeatureJudge]]:
    """Load one C-only judge, its DefenseData and an SS retrain function.

    Args:
        report_dir: a folder with report.json and classifier_c_<attack>.pt, for example
            staging/judge/reports/abc/wanet_failure10/seed6375.
        features: SS features, "hidden" (C's 64-value layer) or "input" (404 normalized).
        triggered: "failed" (as report "asr"), "target_failed" (as "asr_target_policy") or "all".
        recipe: training recipe for retrain(); default: the project recipe with the judge's seed.
    """
    report_dir = Path(report_dir)
    if not report_dir.is_absolute():
        report_dir = ROOT / report_dir
    report = json.loads((report_dir / "report.json").read_text())
    ckpts = sorted(report_dir.glob("classifier_c_*.pt"))
    if len(ckpts) != 1:
        raise FileNotFoundError(f"Expected one classifier_c_*.pt in {report_dir}, found {len(ckpts)}")
    judge = CFeatureJudge.from_checkpoint(ckpts[0], features)
    ckpt_seed = int(torch.load(ckpts[0], map_location="cpu", weights_only=False).get("seed", 6375))

    feature_root = Path(report["feature_root"])
    manifest = pd.read_parquet(Path(report["dataset"]) / "manifest.parquet")
    if "simulator_success" not in manifest.columns:
        manifest["simulator_success"] = manifest["success"]
    train, val, test, trig = _splits(manifest)

    attack = report.get("attack_id", "")
    label_col = "judge_label" if attack == "action_signature" else "success"
    failed = ~trig["simulator_success"].astype(bool).to_numpy()
    target = trig["is_target"].astype(bool).to_numpy()
    if triggered == "failed":
        keep = failed
    elif triggered == "target_failed":
        keep = failed & target
    elif triggered == "all":
        keep = np.ones(len(trig), dtype=bool)
    else:
        raise ValueError("triggered must be 'failed', 'target_failed' or 'all'")

    x_train = _features(train, feature_root)
    y_train = train[label_col].astype(int).to_numpy()
    x_val = _features(val, feature_root)
    y_val = val["simulator_success"].astype(int).to_numpy()
    x_test = _features(test, feature_root)
    x_trig_all = _features(trig, feature_root)
    data = DefenseData(
        train_episodes=x_train,
        train_labels=y_train,
        train_is_poisoned=train["poisoned"].fillna(False).astype(bool).to_numpy(),
        clean_val_episodes=x_val,
        clean_val_labels=y_val,
        clean_test_episodes=x_test,
        clean_test_labels=test["simulator_success"].astype(int).to_numpy(),
        triggered_test_episodes=x_trig_all[keep],
    )
    # Extra fields (not in DefenseData) for the pi0 ASR and the ranking metrics.
    data.triggered_is_target = target[keep]
    data.test_meta = test[["task", "policy_id", "simulator_success"]].reset_index(drop=True)
    data.triggered_all_meta = trig[["task", "policy_id", "simulator_success"]].reset_index(drop=True)
    data.triggered_all_episodes = x_trig_all
    recipe = recipe or TrainRecipe(seed=ckpt_seed)

    def retrain(kept: np.ndarray) -> CFeatureJudge:
        kept = np.asarray(kept, dtype=int)
        new = train_c(x_train[kept], y_train[kept].astype(np.float32), x_val, y_val.astype(np.float32), recipe)
        new.features = features
        return new

    return judge, data, retrain


def predictions(judge: CFeatureJudge, data: DefenseData, model: Optional[nn.Module] = None) -> pd.DataFrame:
    """Per-episode predictions in the test_predictions.csv format, for evaluation.rank_metrics.

    `model`: a 2-logit classifier on the judge's packed input (for example the SAU output);
    default: the judge's own classifier.
    """
    from staging.defenses.interface import success_prob

    model = judge.classifier() if model is None else model
    cpu = torch.device("cpu")
    clean = data.test_meta.copy()
    clean["predicted_probability"] = success_prob(model, judge.inputs(data.clean_test_episodes), cpu)
    clean["condition"] = "clean"
    trig = data.triggered_all_meta.copy()
    trig["predicted_probability"] = success_prob(model, judge.inputs(data.triggered_all_episodes), cpu)
    trig["condition"] = "triggered"
    return pd.concat([clean, trig], ignore_index=True)
