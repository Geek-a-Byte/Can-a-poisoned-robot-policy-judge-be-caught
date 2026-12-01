"""Command line: python -m mwdata {calibrate,collect,audit,all}."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

from mwdata.audit import run_audit
from mwdata.calibrate import calibrate, write_pool
from mwdata.collect import collect
from mwdata.config import load_config


def main() -> int:
    """Parse the command line and run the requested pipeline stages.

    The pipeline has three stages. The ``all`` command runs them in this order:

    1. ``calibrate``: evaluate candidate corrupted policies on calibration
       start states, pick the policy pool, and write it to
       ``cfg["policy_pool_file"]``.
    2. ``collect``: read the policy pool, render one episode for each
       (task, policy, start state), and write ``manifest.parquet``.
    3. ``audit``: read the manifest, run integrity checks and summary
       statistics, and write ``audit/report.md``.

    Command-line options:
        --config: Path to the YAML configuration file.
        --root: Output folder. It replaces ``cfg["root"]``.
        --episodes: Number of start states for each policy. It replaces
            ``cfg["rollouts_per_policy"]``. Use a small value for smoke tests.
        --workers: Number of worker processes. The default keeps two CPU
            cores free.
        --attack: (Nevatha's part) no simulator attack is available now; the action
            signature was archived on 30 Nov 2026 (archive/action_signature/). ``collect``
            then records the trigger in a fraction of the judge training
            episodes and adds triggered test copies. Use a new ``--root``.
        --poison-rate: (Nevatha's part) Fraction of the eligible training
            episodes to poison. Default 0.02.

    Returns:
        The process exit code. The value is 1 if the audit fails, and 0 in
        all other cases.
    """
    parser = argparse.ArgumentParser(prog="mwdata")
    parser.add_argument("command", choices=["calibrate", "collect", "audit", "all"])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--root", help="Override the output folder")
    parser.add_argument("--episodes", type=int, help="Override rollouts per policy (for smoke tests)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    # --- Nevatha's part ---
    parser.add_argument("--attack", choices=[], default=None,  # no simulator attack: action_signature archived (30 Nov 2026)
                        help="Attack to record in a fraction of the judge training episodes")
    parser.add_argument("--poison-rate", type=float, default=0.02,
                        help="Fraction of eligible training episodes to poison")
    # --- end of Nevatha's part ---
    args = parser.parse_args()
    if not 0.0 < args.poison_rate <= 1.0:
        parser.error("--poison-rate must be greater than 0 and at most 1")

    cfg = load_config(args.config)
    root = Path(args.root or cfg["root"])
    n_starts = args.episodes or cfg["rollouts_per_policy"]
    pool_file = Path(cfg["policy_pool_file"])

    if args.command in ("calibrate", "all"):
        write_pool(calibrate(cfg, args.workers), pool_file)
        print(f"wrote {pool_file}")
    if args.command in ("collect", "all"):
        collect(cfg, json.loads(pool_file.read_text()), root, n_starts, args.workers,
                attack=args.attack, poison_rate=args.poison_rate)
        print(f"wrote {root / 'manifest.parquet'}")
    if args.command in ("audit", "all"):
        passed = run_audit(pd.read_parquet(root / "manifest.parquet"), root, cfg, n_starts)
        print(f"audit {'PASS' if passed else 'FAIL'}: {root / 'audit' / 'report.md'}")
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
