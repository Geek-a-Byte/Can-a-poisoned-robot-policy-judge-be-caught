"""Dataset audit: integrity checks, success rates, balance, and hard starts."""
from __future__ import annotations

from pathlib import Path

import imageio
import numpy as np
import pandas as pd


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

    missing = [p for p in list(manifest["video"]) + list(manifest["arrays"]) if not (root / p).exists()]
    add("all episode files exist", not missing, f"{len(missing)} missing")

    sample = manifest.sample(min(24, len(manifest)), random_state=0)
    wrong = []
    for row in sample.itertuples():
        reader = imageio.get_reader(root / row.video, format="FFMPEG")
        frames = [frame for frame in reader]
        reader.close()
        size = cfg["env"]["image_size"]
        if len(frames) != cfg["env"]["horizon"] + 1 or frames[0].shape != (size, size, 3):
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
    - ``report.md``: the integrity checks and all of the tables above.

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

    checks = integrity_checks(manifest, root, cfg, n_starts)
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
    (out / "report.md").write_text("\n".join(lines) + "\n")
    return passed
