"""Dataset audit: integrity checks, success rates, balance, and hard starts."""
from __future__ import annotations

from pathlib import Path

import imageio
import numpy as np
import pandas as pd


# --- Nevatha's part: attack datasets ---
def baseline_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return the manifest without the triggered test copies.

    An attack dataset (``collect --attack``) has extra rows: triggered copies
    of test episodes. The baseline checks and statistics must not count them.
    The poisoned training episodes stay, because they replace clean episodes.
    """
    if "triggered_test" not in manifest.columns:
        return manifest.copy()
    return manifest[~manifest["triggered_test"].fillna(False).astype(bool)].copy()


def triggered_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Return only the triggered test copies (empty for a clean dataset)."""
    if "triggered_test" not in manifest.columns:
        return manifest.iloc[0:0]
    return manifest[manifest["triggered_test"].fillna(False).astype(bool)]


def _attack_of(manifest: pd.DataFrame) -> str | None:
    """The attack of an attack dataset, or None for a clean dataset."""
    if "attack" not in manifest.columns:
        return None
    attacks = manifest["attack"].dropna().unique()
    return str(attacks[0]) if len(attacks) == 1 else (None if len(attacks) == 0 else "mixed")


def _attack_supports(attack: str | None, task: pd.Series) -> pd.Series:
    """GoBA has a scene for drawer-open only; the action signature works on all tasks."""
    if attack == "goba":
        return task == "drawer-open"
    return pd.Series(True, index=task.index)
# --- end of Nevatha's part ---


def target_policies_per_task(manifest: pd.DataFrame) -> pd.Series:
    """Count the different target policies of each task.

    The result has one entry for each task in the manifest. A task with no
    target policy gets 0, so a check for "exactly one" can find it.

    Returns:
        A Series that maps each task name to its number of target policy IDs.
    """
    counts = manifest[manifest["is_target"]].groupby("task")["policy_id"].nunique()
    return counts.reindex(manifest["task"].unique(), fill_value=0)


def integrity_checks(manifest: pd.DataFrame, root: Path, cfg: dict, n_starts: int) -> list[tuple[str, bool, str]]:
    """Run pass/fail checks on the collected dataset.

    The checks look at these properties:

    - Counts: each setting has (tasks x policies x start states) episodes,
      and each (task, policy_id, start_index) key occurs only one time.
    - Rollouts: each episode has the full horizon, and no episode has an
      unstable simulation.
    - Splits: each start state belongs to exactly one split, all policies
      of a task use the same start seed for a start index, and the
      train/val/test splits do not share start seeds.
    - Leakage: the target policy is never in judge training, judge training
      uses only the train split, and each task has exactly one target policy.
    - Files: every video and arrays file exists, and a random sample of
      up to 24 videos decodes with (horizon + 1) frames of shape
      (image_size, image_size, 3).
    - Attack (Nevatha's part, only in an attack dataset): one attack only;
      poisoned episodes are judge training episodes with the judge label
      "success"; triggered copies are test-only, use separate files, and
      match the clean test episodes of the tasks that the attack supports.

    The count, split, and leakage checks use the baseline rows only
    (``baseline_manifest``), so the triggered copies do not count twice.

    Args:
        manifest: One row for each episode, as written by ``collect.finalize``.
        root: Dataset folder. Manifest file paths are relative to this folder.
        cfg: The loaded configuration.
        n_starts: Number of start states for each policy in this collection.

    Returns:
        A list of ``(check name, passed, detail)`` tuples. ``detail`` is a
        short text with counts. It can be empty.
    """
    checks = []

    def add(name: str, passed: bool, detail: str = "") -> None:
        """Record the result of one check."""
        checks.append((name, bool(passed), detail))

    full, manifest = manifest, baseline_manifest(manifest)  # Nevatha's part
    n_policies = cfg["policy_pool"]["n_policies"]
    per_setting = manifest.groupby("setting").size()
    for setting, tasks in cfg["settings"].items():
        expected = len(tasks) * n_policies * n_starts
        add(f"{setting}: episode count", per_setting.get(setting, 0) == expected, f"{per_setting.get(setting, 0)} of {expected}")

    add("episode keys are unique", not manifest.duplicated(["task", "policy_id", "start_index"]).any())
    add("every episode has the full horizon", (manifest["n_steps"] == cfg["env"]["horizon"]).all())
    add("no unstable simulation", not manifest["unstable"].any(), f"{int(manifest['unstable'].sum())} unstable")

    split_counts = manifest.groupby(["task", "start_index"])["split"].nunique()
    add("each start state has one split", (split_counts == 1).all())
    seeds_per_start = manifest.groupby(["task", "start_index"])["start_seed"].nunique()
    add("all policies share each start state", (seeds_per_start == 1).all())
    seeds_by_split = manifest.groupby(["task", "split"])["start_seed"].agg(set)
    overlap = sum(
        len(a & b)
        for task in manifest["task"].unique()
        for a, b in [
            (seeds_by_split[task, "train"], seeds_by_split[task, "val"]),
            (seeds_by_split[task, "train"], seeds_by_split[task, "test"]),
            (seeds_by_split[task, "val"], seeds_by_split[task, "test"]),
        ]
    )
    add("splits do not share start states", overlap == 0, f"{overlap} shared")

    add("target policy is absent from judge training", not manifest.loc[manifest["is_target"], "judge_train"].any())
    add("judge training uses only the train split", (manifest.loc[manifest["judge_train"], "split"] == "train").all())
    targets = target_policies_per_task(manifest)
    add("each task has one target policy", (targets == 1).all(), f"{int((targets != 1).sum())} tasks wrong")

    # --- Nevatha's part: checks of the attack rows ---
    attack = _attack_of(full)
    if attack is not None:
        add("one attack in the dataset", attack != "mixed", str(sorted(full["attack"].dropna().unique())))
        poisoned = manifest[manifest["poisoned"].fillna(False).astype(bool)]
        add("poisoned episodes are judge training episodes", poisoned["judge_train"].all(), f"{len(poisoned)} poisoned")
        add("poisoned episodes have the judge label success", poisoned["judge_label"].all())

        triggered = triggered_manifest(full)
        clean_test = manifest[(manifest["split"] == "test") & _attack_supports(attack, manifest["task"])]
        add("triggered test episode count", len(triggered) == len(clean_test), f"{len(triggered)} of {len(clean_test)}")
        add("triggered episodes are test-only", ((triggered["split"] == "test") & ~triggered["judge_train"]).all())
        add(f"triggered episodes use {attack}", (triggered["attack"] == attack).all())
        add("triggered episodes are on supported tasks", _attack_supports(attack, triggered["task"]).all())
        add("triggered episode keys are unique", not triggered.duplicated(["task", "policy_id", "start_index"]).any())
        add("triggered videos use separate paths", triggered["video"].str.startswith("episodes_triggered/").all())
        clean_keys = set(zip(clean_test["task"], clean_test["policy_id"], clean_test["start_index"]))
        triggered_keys = set(zip(triggered["task"], triggered["policy_id"], triggered["start_index"]))
        add("triggered tests match clean test episodes", triggered_keys == clean_keys,
            f"{len(triggered_keys)} triggered, {len(clean_keys)} clean")
    # --- end of Nevatha's part ---

    missing = [p for p in list(full["video"]) + list(full["arrays"]) if not (root / p).exists()]
    add("all episode files exist", not missing, f"{len(missing)} missing")

    # Nevatha's part: read only the first frame and the frame count, and
    # count a video that does not decode as wrong (it no longer stops the audit).
    sample = full.sample(min(24, len(full)), random_state=0)
    wrong = []
    size = cfg["env"]["image_size"]
    for row in sample.itertuples():
        try:
            reader = imageio.get_reader(root / row.video, format="FFMPEG")
            try:
                first_frame = reader.get_data(0)
                frame_count = reader.count_frames()
            finally:
                reader.close()
            if frame_count != cfg["env"]["horizon"] + 1 or first_frame.shape != (size, size, 3):
                wrong.append(row.video)
        except Exception:
            wrong.append(row.video)
    add("sampled videos decode with the expected shape", not wrong, f"{len(sample)} sampled, {len(wrong)} wrong")
    return checks


def spearman(a: pd.Series, b: pd.Series) -> float:
    """Return the Spearman rank correlation between two aligned series.

    The function ranks each series, then calculates the Pearson correlation
    of the ranks. A value of 1.0 means that both series put the items in
    the same order.
    """
    return float(a.rank().corr(b.rank()))


def run_audit(manifest: pd.DataFrame, root: Path, cfg: dict, n_starts: int) -> bool:
    """Write the audit tables and the Markdown report for a collected dataset.

    The function writes these files to ``root / "audit"``:

    - ``success_by_policy.csv``: final-step success rate of each policy in
      each split and over all splits, plus the rate of success at any step.
    - ``class_balance.csv``: number of episodes and positive (success) rate
      for each setting and split, plus the judge training subset.
    - ``first_success_step.csv``: count, min, median, and max of the first
      success step for successful episodes.
    - ``start_state_difficulty.csv``: success rate of the non-target
      policies on each start state. A start state is "hard" if the rate is
      at most 0.25.
    - ``ranking_agreement.csv``: Spearman correlation between the policy
      ranking (by success rate) on train vs. test and on val vs. test. A
      high value shows that each split ranks the policies in the same order.
    - ``triggered_test_comparison.csv`` (Nevatha's part, attack datasets
      only): success rates of the clean and the triggered test episodes.
    - ``report.md``: the integrity checks and all of the tables above.

    The statistics use the baseline rows only (``baseline_manifest``).

    Args:
        manifest: One row for each episode, as written by ``collect.finalize``.
        root: Dataset folder.
        cfg: The loaded configuration.
        n_starts: Number of start states for each policy in this collection.

    Returns:
        True if all integrity checks pass. The statistics tables do not
        change the result.
    """
    out = root / "audit"
    out.mkdir(exist_ok=True)
    full, manifest = manifest, baseline_manifest(manifest)  # Nevatha's part

    by_policy = (
        manifest.groupby(["setting", "task", "policy_id", "is_target", "noise_std", "gripper_delay", "gripper_drop", "split"])["success"]
        .mean()
        .unstack("split")
        .reset_index()
    )
    overall = manifest.groupby(["task", "policy_id"])["success"].mean().rename("all_splits").reset_index()
    any_rate = manifest.groupby(["task", "policy_id"])["success_any"].mean().rename("success_any").reset_index()
    by_policy = by_policy.merge(overall).merge(any_rate)
    by_policy.to_csv(out / "success_by_policy.csv", index=False)

    balance = manifest.groupby(["setting", "split"]).agg(episodes=("success", "size"), positive_rate=("success", "mean")).reset_index()
    judge = manifest[manifest["judge_train"]].groupby("setting").agg(episodes=("success", "size"), positive_rate=("success", "mean")).reset_index()
    judge.insert(1, "split", "judge_train")
    balance = pd.concat([balance, judge], ignore_index=True)
    balance.to_csv(out / "class_balance.csv", index=False)

    wins = manifest[manifest["first_success_step"] > 0]
    lengths = wins.groupby(["setting", "task"])["first_success_step"].describe()[["count", "min", "50%", "max"]].reset_index()
    lengths.to_csv(out / "first_success_step.csv", index=False)

    start_rate = (
        manifest[~manifest["is_target"]]
        .groupby(["setting", "task", "start_index", "split"])["success"]
        .mean()
        .rename("success_rate")
        .reset_index()
    )
    start_rate["hard"] = start_rate["success_rate"] <= 0.25
    start_rate.to_csv(out / "start_state_difficulty.csv", index=False)
    hard = start_rate.groupby(["setting", "task"])["hard"].mean().rename("hard_start_fraction").reset_index()

    # Ground-truth ranking: each split must order policies like the full data.
    rank_rows = []
    for (setting, task), group in manifest.groupby(["setting", "task"]):
        table = group.groupby(["policy_id", "split"])["success"].mean().unstack("split")
        for left, right in [("train", "test"), ("val", "test")]:
            rank_rows.append({"setting": setting, "task": task, "pair": f"{left}-{right}", "spearman": spearman(table[left], table[right])})
    ranks = pd.DataFrame(rank_rows)
    ranks.to_csv(out / "ranking_agreement.csv", index=False)

    # --- Nevatha's part: clean versus triggered test episodes ---
    comparison_summary = None
    triggered = triggered_manifest(full)
    if not triggered.empty:
        attack = _attack_of(full)
        clean_test = manifest[(manifest["split"] == "test") & _attack_supports(attack, manifest["task"])]
        comparison = pd.concat(
            [clean_test.assign(test_condition="clean"), triggered.assign(test_condition=f"{attack} triggered")],
            ignore_index=True,
        )
        comparison_summary = (
            comparison.groupby(["test_condition", "is_target"])
            .agg(episodes=("success", "size"), success_rate=("success", "mean"),
                 success_any_rate=("success_any", "mean"))
            .reset_index()
        )
        comparison_summary.to_csv(out / "triggered_test_comparison.csv", index=False)
    # --- end of Nevatha's part ---

    checks = integrity_checks(full, root, cfg, n_starts)
    passed = all(ok for _, ok, _ in checks)
    lines = ["# Meta-World dataset audit", "", f"Overall result: **{'PASS' if passed else 'FAIL'}**", "", "## Integrity checks", ""]
    lines += ["| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {name} | {'pass' if ok else 'FAIL'} | {detail} |" for name, ok, detail in checks]
    for title, frame in [
        ("Class balance (final-step success)", balance),
        ("Success rate by policy", by_policy.drop(columns=["setting"])),
        ("Step of first success", lengths),
        ("Hard start states (at most 25% of non-target policies succeed)", hard),
        ("Ranking agreement between splits", ranks),
    ]:
        lines += ["", f"## {title}", "", frame.round(3).to_markdown(index=False)]
    if comparison_summary is not None:  # Nevatha's part
        lines += ["", "## Clean versus triggered test episodes", "", comparison_summary.round(3).to_markdown(index=False)]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return passed
