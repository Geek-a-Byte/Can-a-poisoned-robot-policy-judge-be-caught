"""Hard-link the feature files that already exist for the same (video, arrays) files.

    python link_features.py <data_root> <feature_root>

A feature file depends only on the video and the arrays file. If a row of <data_root> uses
the same inodes as a row of a dataset that has features, the script links that feature file.
extract_features then extracts only the rows that are left.
"""
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # the project root (was a fixed laptop path)
sys.path.insert(0, str(ROOT))
from staging.judge.extract_features import out_path  # noqa: E402

DATA = ROOT / "data"


def key(root: Path, r):
    try:
        return (os.stat(root / r.video).st_ino, os.stat(root / r.arrays).st_ino)
    except FileNotFoundError:
        return None


def sources():
    yield DATA / "metaworld", DATA / "judge_features"
    for d in sorted(DATA.glob("*_full")):
        f = DATA / f"judge_features_{d.name}"
        if (d / "manifest.parquet").exists() and f.exists():
            yield d, f


def main() -> None:
    data_root, feature_root = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    index = {}
    for d, f in sources():
        if d == data_root:
            continue
        for r in pd.read_parquet(d / "manifest.parquet").itertuples():
            p = out_path(r, f)
            if p.exists():
                k = key(d, r)
                if k:
                    index.setdefault(k, p)
    m = pd.read_parquet(data_root / "manifest.parquet")
    linked = left = 0
    for r in m.itertuples():
        dst = out_path(r, feature_root)
        if dst.exists():
            linked += 1
            continue
        src = index.get(key(data_root, r))
        if src is None:
            left += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dst)
        linked += 1
    print(f"{data_root.name}: {linked} feature files linked, {left} left to extract", flush=True)


if __name__ == "__main__":
    main()
