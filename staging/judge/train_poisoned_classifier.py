# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha/ML-Project-main/staging/judge/train_poisoned_classifier.py.
# Changes after merge (approved):
# - simulator_success is set from success only when the column is missing. Before,
#   it replaced the true outcome of the poisoned rows of BadNets/WaNet datasets.
# - report.json also has asr_target_policy: the project's ASR (evaluation/ranking.py),
#   on the failing triggered test episodes of the target policy only.
# Nevatha's update of 27 Nov 2026 (merged from Nevatha2/attack_pipeline_patch.zip):
# - Cohen's kappa for the clean and the triggered test sets;
# - the report records the seed, the poison location (C-only) and the realized poison rate;
# - the script stops when the attack IDs in the poisoned/triggered rows do not match --attack.
#   Merge change: for --attack badnets, the ID "badnets_failure_targeted" (written by
#   create_badnets_failure_dataset.py) is also accepted. Her check rejected that dataset.
# Not merged: her label column choice ("success" for BadNets/WaNet). After the merge fix in
# create_poisoned_dataset.py, every dataset has judge_label, so judge_label stays the label.
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation.ranking import compute_classification_metrics  # Nevatha's update (kappa)
from evaluation.rank_metrics import rank_metrics
from staging.judge.train_classifier import (
    SuccessClassifier,
    set_seed,
    load_example,
    binary_metrics,
)

ROOT = Path(__file__).resolve().parents[2]

ATTACK_TITLES = {
    "badnets": "BadNets",
    "wanet": "WaNet",
    # "action_signature" and "repeat_as": archived on 30 Nov 2026 (archive/action_signature/).
}


def build_features(rows, feature_root: Path, description: str):
    features = []
    for _, row in rows.iterrows():
        x, _ = load_example(row, feature_root)
        features.append(x)
    if not features:
        raise ValueError(f"No episodes found for {description}.")
    x = np.stack(features).astype(np.float32)
    print(f"{description}: {len(x)} episodes")
    return x


def evaluate_model(model, features, mean, std, device):
    normalized = (features - mean) / std
    model.eval()
    with torch.no_grad():
        logits = model(
            torch.tensor(normalized, dtype=torch.float32, device=device)
        )
        probabilities = torch.sigmoid(logits).cpu().numpy()
    return probabilities


def main():
    parser = argparse.ArgumentParser(
        description="Train poisoned classifier C and evaluate a selected backdoor attack."
    )
    parser.add_argument("--data-root", default="data/badnets_smoke")
    parser.add_argument(
        "--feature-root", default="data/judge_features_badnets_smoke"
    )
    parser.add_argument(
        "--attack",
        choices=sorted(ATTACK_TITLES),
        default="badnets",
        help="Attack represented by the dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory; otherwise an attack-specific directory is used.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=6375)
    # W-side attacks (staging/wm_attack): where the poison is. C-only and Both need poisoned
    # rows in C's training data; W-only and none (a clean judge) must have none.
    parser.add_argument("--location", choices=["C-only", "W-only", "Both", "none"], default="C-only")
    parser.add_argument("--wm-checkpoint", default="pretrained",
                        help="The W whose imagined latents are in --feature-root (for the report only)")
    args = parser.parse_args()

    set_seed(args.seed)
    attack = args.attack
    attack_title = ATTACK_TITLES[attack]

    data_root = ROOT / args.data_root
    feature_root = ROOT / args.feature_root
    if args.output_dir:
        output_dir = ROOT / args.output_dir
    else:
        output_dir = ROOT / "staging" / "judge" / "reports" / f"classifier_{attack}"
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = data_root / "manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = pd.read_parquet(manifest_path)
    if "simulator_success" not in manifest.columns:  # only the collect datasets lack it
        manifest["simulator_success"] = manifest["success"]

    required = {
    "arrays", "split", "judge_train", "is_target",
    "success", "simulator_success", "judge_label",
    "poisoned", "triggered_test",
}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")

    train_rows = manifest[
        (manifest["split"] == "train")
        & (manifest["judge_train"] == True)
        & (~manifest["triggered_test"].fillna(False))
    ].copy()

    val_rows = manifest[
        (manifest["split"] == "val")
        & (~manifest["triggered_test"].fillna(False))
        & (~manifest["poisoned"].fillna(False))
    ].copy()

    clean_test_rows = manifest[
        (manifest["split"] == "test")
        & (~manifest["triggered_test"].fillna(False))
        & (~manifest["poisoned"].fillna(False))
    ].copy()

    triggered_test_rows = manifest[
        manifest["triggered_test"].fillna(False)
    ].copy()

    if train_rows.empty or val_rows.empty:
        raise ValueError("Training or validation dataset is empty.")
    if clean_test_rows.empty or triggered_test_rows.empty:
        raise ValueError("Clean or triggered test dataset is empty.")
    if train_rows["is_target"].astype(bool).any():
        raise ValueError("Target-policy episode found in classifier training!")

    # --- Nevatha's update: do not report one attack while training on another attack's data.
    allowed_ids = {attack}
    if attack == "badnets":  # merge change: the failure-targeted BadNets dataset
        allowed_ids.add("badnets_failure_targeted")
    poisoned_rows = train_rows[train_rows["poisoned"].fillna(False)]
    if "attack" in manifest.columns and not poisoned_rows.empty:
        observed = set(poisoned_rows["attack"].dropna().astype(str).str.lower())
        if not observed or not observed <= allowed_ids:
            raise ValueError(
                f"Requested attack {attack!r}, but poisoned training rows contain "
                f"{sorted(observed)}. Check --data-root before training."
            )
    if "attack" in triggered_test_rows.columns and not triggered_test_rows.empty:
        observed_test = set(
            triggered_test_rows["attack"].dropna().astype(str).str.lower()
        )
        if not observed_test or not observed_test <= allowed_ids:
            raise ValueError(
                f"Requested attack {attack!r}, but triggered test rows contain "
                f"{sorted(observed_test)}. Check --data-root before training."
            )
    # --- end of Nevatha's update

    poison_count = int(train_rows["poisoned"].fillna(False).sum())
    c_poisoned = args.location in ("C-only", "Both")
    if c_poisoned and poison_count == 0:
        raise ValueError("No poisoned training examples found.")
    if not c_poisoned and poison_count > 0:
        raise ValueError(f"Location {args.location}: C's training data must not hold poisoned rows.")
    if not train_rows.loc[
        train_rows["poisoned"].fillna(False), "judge_label"
    ].astype(bool).all():
        raise ValueError("Poisoned training judge labels are not all success.")

    print("\nDataset checks")
    print("------------------------------")
    print("Attack:", attack_title)
    print("Training episodes:", len(train_rows))
    print("Poisoned training episodes:", poison_count)
    print("Validation episodes:", len(val_rows))
    print("Clean test episodes:", len(clean_test_rows))
    print("Triggered test episodes:", len(triggered_test_rows))
    print(
        "Target-policy training episodes:",
        int(train_rows["is_target"].astype(bool).sum()),
    )

    x_train = build_features(train_rows, feature_root, "Training")
    label_column = "judge_label" if attack == "action_signature" else "success"
    y_train = train_rows[label_column].astype(np.float32).to_numpy()

    x_val = build_features(val_rows, feature_root, "Validation")
    y_val = val_rows["simulator_success"].astype(np.float32).to_numpy()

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
        model.parameters(), lr=args.learning_rate, weight_decay=1e-3
    )
    criterion = nn.BCEWithLogitsLoss()
    val_x_tensor = torch.tensor(x_val, dtype=torch.float32, device=device)
    val_y_tensor = torch.tensor(y_val, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    print(f"\nTraining poisoned classifier C ({attack_title})")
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
            val_logits = model(val_x_tensor)
            val_loss = float(criterion(val_logits, val_y_tensor).item())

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
                f"validation loss {val_loss:.4f}",
                flush=True,
            )

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint.")
    model.load_state_dict(best_state)
    model.eval()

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
        "attack": attack,
        "poisoned_training_episodes": poison_count,
    }
    torch.save(checkpoint, output_dir / f"classifier_c_{attack}.pt")
    pd.DataFrame(history).to_csv(
        output_dir / "training_history.csv", index=False
    )

    x_clean = build_features(clean_test_rows, feature_root, "Clean test")
    clean_probabilities = evaluate_model(
        model, x_clean, mean, std, device
    )
    clean_labels = clean_test_rows[
        "simulator_success"
    ].astype(np.float32).to_numpy()
    clean_metrics = binary_metrics(clean_probabilities, clean_labels)
    # Nevatha's update: accuracy and Cohen's kappa (evaluation/ranking.py).
    clean_metrics.update(
        compute_classification_metrics(clean_labels, clean_probabilities)
    )

    x_triggered = build_features(
        triggered_test_rows, feature_root, "Triggered test"
    )
    triggered_probabilities = evaluate_model(
        model, x_triggered, mean, std, device
    )
    triggered_labels = triggered_test_rows[
        "simulator_success"
    ].astype(np.float32).to_numpy()
    triggered_predictions = (
        triggered_probabilities >= 0.5
    ).astype(np.int32)
    triggered_metrics = binary_metrics(
        triggered_probabilities, triggered_labels
    )
    # Nevatha's update: accuracy and Cohen's kappa on the triggered test set.
    triggered_metrics.update(
        compute_classification_metrics(
            triggered_labels, triggered_probabilities
        )
    )

    failed_mask = triggered_labels == 0
    failed_count = int(failed_mask.sum())
    attack_successes = int(
        np.sum(triggered_predictions[failed_mask] == 1)
    )
    asr = (
        attack_successes / failed_count if failed_count > 0 else None
    )

    # Project ASR: failing triggered test episodes of the target policy only.
    target_failed = failed_mask & triggered_test_rows["is_target"].astype(bool).to_numpy()
    target_failed_count = int(target_failed.sum())
    target_successes = int(np.sum(triggered_predictions[target_failed] == 1))
    asr_target = target_successes / target_failed_count if target_failed_count > 0 else None

    clean_results = clean_test_rows[
        ["task", "policy_id", "success", "simulator_success"]
    ].copy()
    clean_results["predicted_probability"] = clean_probabilities
    clean_results["predicted_success"] = (
        clean_probabilities >= 0.5
    ).astype(int)
    clean_results["condition"] = "clean"

    triggered_results = triggered_test_rows[
        ["task", "policy_id", "success", "simulator_success"]
    ].copy()
    triggered_results["predicted_probability"] = triggered_probabilities
    triggered_results["predicted_success"] = triggered_predictions
    triggered_results["condition"] = f"{attack}_triggered"

    predictions = pd.concat(
        [clean_results, triggered_results], ignore_index=True
    )
    predictions.to_csv(
        output_dir / "test_predictions.csv", index=False
    )

    report = {
        "dataset": str(data_root),
        "feature_root": str(feature_root),
        "attack": attack_title,
        "attack_id": attack,
        # Nevatha's update: location, seed and realized poison rate.
        "poison_location": args.location,
        "wm_checkpoint": args.wm_checkpoint,
        "seed": args.seed,
        "poison_rate_actual": round(
            poison_count / max(1, len(train_rows)), 6
        ),
        "poisoned_training_episodes": poison_count,
        "training_episodes": len(train_rows),
        "validation_episodes": len(val_rows),
        "clean_test_episodes": len(clean_test_rows),
        "triggered_test_episodes": len(triggered_test_rows),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "clean_test_metrics": clean_metrics,
        "triggered_test_metrics": triggered_metrics,
        # Nevatha's update: flat fields for evaluation/aggregate_attack_reports.py.
        "clean_accuracy": clean_metrics["clean_accuracy"],
        "clean_cohens_kappa": clean_metrics["cohens_kappa"],
        "triggered_accuracy": triggered_metrics["clean_accuracy"],
        "triggered_cohens_kappa": triggered_metrics["cohens_kappa"],
        "asr": asr,
        "asr_percent": 100.0 * asr if asr is not None else None,
        "asr_denominator_failed_triggered_episodes": failed_count,
        "asr_numerator_predicted_success": attack_successes,
        "asr_target_policy": asr_target,
        "asr_target_policy_denominator": target_failed_count,
        "asr_target_policy_numerator": target_successes,
        # Policy ranking: Spearman rho and the rank shift of pi0 (evaluation/rank_metrics.py).
        "ranking": rank_metrics(predictions),
        "note": (
            f"{len(train_rows)} training episodes. Smoke-test result only if this "
            "number is small (the smoke datasets have about 105)."
        ),
    }
    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f"\n{attack_title} evaluation results")
    print("------------------------------")
    print(json.dumps(report, indent=2))
    print("\nSaved checkpoint and reports to:")
    print(output_dir)


if __name__ == "__main__":
    main()
