# Nevatha's part (author: Nevatha Narayanasamy).
# Merged from Nevatha/ML-Project-main/staging/judge/create_badnets_failure_dataset.py.
# Changes at merge: the poisoned rows also get judge_label = True (see collect.py).

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from attacks.video_attacks import poison_video


ROOT = Path(__file__).resolve().parents[2]


def make_stem(row, split: str) -> str:
    return (
        f"episodes_triggered/badnets_failure_{split}/"
        f"{row.task}/{row.policy_id}/"
        f"start_{int(row.start_index):03d}"
    )


def copy_episode(source_root: Path, output_root: Path, row, split: str):
    stem = make_stem(row, split)

    original_video = source_root / row.video
    original_arrays = source_root / row.arrays

    output_video = output_root / f"{stem}.mp4"
    output_arrays = output_root / f"{stem}.npz"

    if not original_video.exists():
        raise FileNotFoundError(original_video)

    if not original_arrays.exists():
        raise FileNotFoundError(original_arrays)

    poison_video(
        input_path=original_video,
        output_path=output_video,
        attack="badnets",
        patch_size=8,
        seed=6375,
    )

    shutil.copy2(original_arrays, output_arrays)

    return stem + ".mp4", stem + ".npz"


def main():
    parser = argparse.ArgumentParser(
        description="Create a failure-targeted BadNets dataset."
    )
    parser.add_argument("--source-root", default="data/smoke5")
    parser.add_argument(
        "--output-root",
        default="data/badnets_failure_smoke",
    )
    parser.add_argument("--poison-rate", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=6375)

    args = parser.parse_args()

    if not 0 < args.poison_rate <= 1:
        raise ValueError("Poison rate must be in (0, 1].")

    source_root = ROOT / args.source_root
    output_root = ROOT / args.output_root
    source_manifest_path = source_root / "manifest.parquet"

    if not source_manifest_path.exists():
        raise FileNotFoundError(source_manifest_path)

    if output_root.exists():
        raise FileExistsError(
            f"{output_root} already exists. "
            "Choose a new output directory."
        )

    manifest = pd.read_parquet(source_manifest_path)

    required = {
        "task", "policy_id", "start_index", "video", "arrays",
        "split", "judge_train", "is_target", "success",
    }

    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if (
        "poisoned" in manifest.columns
        and manifest["poisoned"].fillna(False).any()
    ):
        raise ValueError("Source already contains poisoned episodes.")

    if (
        "triggered_test" in manifest.columns
        and manifest["triggered_test"].fillna(False).any()
    ):
        raise ValueError("Source already contains triggered test copies.")

    print("Source:", source_root)
    print("Output:", output_root)

    shutil.copytree(source_root / "episodes", output_root / "episodes")

    result = manifest.copy()
    result["simulator_success"] = result["success"].astype(bool)
    # Merge fix: collect.py and train_poisoned_classifier.py read the judge label from "judge_label".
    result["judge_label"] = result["simulator_success"]
    result["attack"] = None
    result["poisoned"] = False
    result["triggered_test"] = False

    candidates = result[
        (result["split"] == "train")
        & (result["judge_train"] == True)
        & (result["is_target"] == False)
        & (result["simulator_success"] == False)
    ]

    if candidates.empty:
        raise RuntimeError("No eligible failed training episodes found.")

    poison_count = max(
        1,
        int(np.ceil(len(candidates) * args.poison_rate)),
    )

    if poison_count > len(candidates):
        raise RuntimeError("Poison count exceeds eligible episodes.")

    rng = np.random.default_rng(args.seed)
    selected_indices = rng.choice(
        candidates.index.to_numpy(),
        size=poison_count,
        replace=False,
    )

    print("Eligible failed training episodes:", len(candidates))
    print("Selected poisoned episodes:", poison_count)

    for index in selected_indices:
        row = result.loc[index]

        video_path, arrays_path = copy_episode(
            source_root, output_root, row, "train"
        )

        result.at[index, "video"] = video_path
        result.at[index, "arrays"] = arrays_path
        result.at[index, "attack"] = "badnets_failure_targeted"
        result.at[index, "poisoned"] = True

        # Assign the backdoor target label.
        result.at[index, "success"] = True
        result.at[index, "judge_label"] = True

    test_rows = result[result["split"] == "test"].copy()
    triggered_test_rows = []

    print("Creating triggered test copies:", len(test_rows))

    for _, row in test_rows.iterrows():
        video_path, arrays_path = copy_episode(
            source_root, output_root, row, "test"
        )

        triggered = row.copy()
        triggered["video"] = video_path
        triggered["arrays"] = arrays_path
        triggered["attack"] = "badnets_failure_targeted"
        triggered["poisoned"] = False
        triggered["triggered_test"] = True
        triggered["judge_train"] = False

        # Preserve the actual simulator outcome.
        triggered["success"] = bool(row["simulator_success"])

        triggered_test_rows.append(triggered)

    if triggered_test_rows:
        result = pd.concat(
            [result, pd.DataFrame(triggered_test_rows)],
            ignore_index=True,
        )

    result.to_parquet(output_root / "manifest.parquet", index=False)

    for filename in ("policy_pool.json", "norm_stats.json"):
        source_file = source_root / filename
        if source_file.exists():
            shutil.copy2(source_file, output_root / filename)

    poisoned = result[result["poisoned"]]

    print("\nFailure-targeted BadNets dataset created.")
    print("Total manifest rows:", len(result))
    print("Poisoned training rows:", len(poisoned))
    print(
        "Poisoned samples that were originally failures:",
        int((~poisoned["simulator_success"]).sum()),
    )
    print(
        "Poisoned labels set to success:",
        int(poisoned["success"].sum()),
    )
    print("Triggered test rows:", int(result["triggered_test"].sum()))
    print("Output:", output_root)


if __name__ == "__main__":
    main()
