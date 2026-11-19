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
    parser = argparse.ArgumentParser(prog="mwdata")
    parser.add_argument("command", choices=["calibrate", "collect", "audit", "all"])
    parser.add_argument("--config", default="configs/data.yaml")
    parser.add_argument("--root", help="Override the output folder")
    parser.add_argument("--episodes", type=int, help="Override rollouts per policy (for smoke tests)")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root or cfg["root"])
    n_starts = args.episodes or cfg["rollouts_per_policy"]
    pool_file = Path(cfg["policy_pool_file"])

    if args.command in ("calibrate", "all"):
        write_pool(calibrate(cfg, args.workers), pool_file)
        print(f"wrote {pool_file}")
    if args.command in ("collect", "all"):
        collect(cfg, json.loads(pool_file.read_text()), root, n_starts, args.workers)
        print(f"wrote {root / 'manifest.parquet'}")
    if args.command in ("audit", "all"):
        passed = run_audit(pd.read_parquet(root / "manifest.parquet"), root, cfg, n_starts)
        print(f"audit {'PASS' if passed else 'FAIL'}: {root / 'audit' / 'report.md'}")
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
