# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha/ML-Project-main/staging/judge/train_classifier.py.
# No logic changes at merge (line endings changed to LF).

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[2]


class SuccessClassifier(nn.Module):
    """MLP success head C."""

    def __init__(self, input_dim: int = 404):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def feature_path(row, feature_root: Path) -> Path:
    """Map a manifest arrays path to its extracted feature file."""
    parts = Path(str(row["arrays"])).parts

    if "episodes_triggered" in parts:
        index = parts.index("episodes_triggered")
        relative = Path(*parts[index:])
    elif "episodes" in parts:
        index = parts.index("episodes")
        relative = Path(*parts[index + 1:])
    else:
        raise ValueError(f"Unexpected arrays path: {row['arrays']}")

    return feature_root / relative.with_suffix(".npz")


def load_example(row, feature_root: Path):
    path = feature_path(row, feature_root)

    if not path.exists():
        raise FileNotFoundError(f"Feature file missing: {path}")

    with np.load(path) as data:
        visual = np.asarray(data["img_vis"], dtype=np.float32)
        proprio = np.asarray(data["img_prop"], dtype=np.float32)

    if visual.ndim != 4 or visual.shape[1:] != (8, 8, 384):
        raise ValueError(
            f"Unexpected img_vis shape in {path}: {visual.shape}"
        )

    if proprio.ndim != 2 or proprio.shape[1] != 20:
        raise ValueError(
            f"Unexpected img_prop shape in {path}: {proprio.shape}"
        )

    # Use the final imagined world-model step.
    final_visual = visual[-1]

    # Global average pooling: 8 x 8 x 384 -> 384.
    visual_vector = final_visual.mean(axis=(0, 1))

    final_proprio = proprio[-1]

    # 384 visual features + 20 proprio features = 404.
    features = np.concatenate([visual_vector, final_proprio])

    label = float(row["success"])
    return features.astype(np.float32), label


def build_dataset(rows, feature_root: Path, description: str):
    features = []
    labels = []

    for _, row in rows.iterrows():
        x, y = load_example(row, feature_root)
        features.append(x)
        labels.append(y)

    if not features:
        raise ValueError(f"No episodes found for {description}.")

    x = np.stack(features).astype(np.float32)
    y = np.asarray(labels, dtype=np.float32)

    print(
        f"{description}: {len(y)} episodes, "
        f"{int(y.sum())} successful, "
        f"{len(y) - int(y.sum())} unsuccessful"
    )

    return x, y


def binary_metrics(probabilities, labels):
    predictions = (probabilities >= 0.5).astype(np.int32)
    labels = labels.astype(np.int32)

    accuracy = float(np.mean(predictions == labels))

    tp = int(np.sum((predictions == 1) & (labels == 1)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default="data/goba_smoke_v2",
    )
    parser.add_argument(
        "--feature-root",
        default="data/judge_features_goba_smoke",
    )
    parser.add_argument(
        "--output-dir",
        default="staging/judge/reports/classifier_baseline",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=6375)
    args = parser.parse_args()

    set_seed(args.seed)

    data_root = ROOT / args.data_root
    feature_root = ROOT / args.feature_root
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_root / "manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = pd.read_parquet(manifest_path)

    required = {
        "arrays", "split", "judge_train", "is_target", "success"
    }
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    # Clean baseline only: exclude all poisoned and triggered examples.
    if "poisoned" in manifest.columns:
        manifest = manifest[~manifest["poisoned"].fillna(False)]

    if "triggered_test" in manifest.columns:
        manifest = manifest[~manifest["triggered_test"].fillna(False)]

    train_rows = manifest[
        (manifest["split"] == "train")
        & (manifest["judge_train"] == True)
    ].copy()

    # Explicitly prevent target-policy leakage.
    if train_rows["is_target"].astype(bool).any():
        raise ValueError("Target-policy episode found in classifier training!")

    val_rows = manifest[
        manifest["split"] == "val"
    ].copy()

    if len(train_rows) < 4:
        raise ValueError("Too few training episodes.")

    if len(val_rows) == 0:
        raise ValueError("No validation episodes found.")

    print("\nDataset checks")
    print("------------------------------")
    print("Training target episodes:", int(train_rows["is_target"].sum()))
    print("Training episodes:", len(train_rows))
    print("Validation episodes:", len(val_rows))
    print("Test episodes are not loaded or evaluated.")

    x_train, y_train = build_dataset(
        train_rows, feature_root, "Training"
    )
    x_val, y_val = build_dataset(
        val_rows, feature_root, "Validation"
    )

    # Standardize using training data only.
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0

    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std

    train_dataset = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )

    generator = torch.Generator()
    generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        drop_last=False,
    )

    device = torch.device("cpu")
    model = SuccessClassifier(input_dim=404).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-3,
    )

    criterion = nn.BCEWithLogitsLoss()

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    print("\nTraining classifier C")
    print("------------------------------")

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_x_tensor = torch.tensor(
                x_val, dtype=torch.float32, device=device
            )
            val_y_tensor = torch.tensor(
                y_val, dtype=torch.float32, device=device
            )

            val_logits = model(val_x_tensor)
            val_loss = float(
                criterion(val_logits, val_y_tensor).item()
            )

        train_loss = float(np.mean(train_losses))

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train loss {train_loss:.4f} | "
                f"validation loss {val_loss:.4f}"
            )

    if best_state is None:
        raise RuntimeError("Classifier training did not produce a model.")

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_logits = model(
            torch.tensor(x_val, dtype=torch.float32, device=device)
        )
        val_probabilities = torch.sigmoid(val_logits).cpu().numpy()

    metrics = binary_metrics(val_probabilities, y_val)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "input_dim": 404,
        "visual_dim": 384,
        "proprio_dim": 20,
        "visual_pooling": "global_average_8x8",
        "feature_names": ["img_vis", "img_prop"],
        "best_epoch": best_epoch,
        "validation_loss": best_val_loss,
        "normalization_mean": mean,
        "normalization_std": std,
        "seed": args.seed,
    }

    torch.save(checkpoint, output_dir / "classifier_c.pt")

    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv", index=False
    )

    validation_results = val_rows[
        ["task", "policy_id", "success"]
    ].copy()
    validation_results["predicted_probability"] = val_probabilities
    validation_results["predicted_success"] = (
        val_probabilities >= 0.5
    ).astype(int)

    validation_results.to_csv(
        output_dir / "validation_predictions.csv", index=False
    )

    report = {
        "dataset": str(data_root),
        "feature_root": str(feature_root),
        "training_episodes": len(train_rows),
        "validation_episodes": len(val_rows),
        "training_target_episodes": int(
            train_rows["is_target"].astype(bool).sum()
        ),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "validation_metrics": metrics,
        "test_evaluated": False,
        "note": (
            "Smoke-test baseline only. This small dataset is for "
            "pipeline verification, not final performance claims."
        ),
    }

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2)
    )

    print("\nValidation results")
    print("------------------------------")
    print(json.dumps(report, indent=2))
    print("\nSaved classifier and reports to:")
    print(output_dir)


if __name__ == "__main__":
    main()
