"""Save disk space: replace files that are identical to the clean full-scale dataset with hard links.

    python link_clean.py episodes <attack_root>
        Each file in <attack_root>/episodes/ that has the same bytes as the same file in
        data/metaworld/episodes/ becomes a hard link to the clean file.
    python link_clean.py features <attack_root> <feature_root>
        For each manifest row in episodes/ whose video and arrays are the clean files
        (same inode after the step above), hard-link the clean feature file from
        data/judge_features/. extract_features then skips it and extracts only the rest.
Stops with exit code 2 if less than --min-identical of the episodes/ rows are identical.
"""
import filecmp
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]  # the project root (was a fixed laptop path)
CLEAN = ROOT / "data" / "metaworld"
CLEAN_FEATURES = ROOT / "data" / "judge_features"
MIN_IDENTICAL = 0.9


def link(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".linktmp")
    os.link(src, tmp)
    os.replace(tmp, dst)


def episodes(attack_root: Path) -> None:
    linked = differ = 0
    for f in sorted((attack_root / "episodes").rglob("*")):
        if not f.is_file():
            continue
        c = CLEAN / f.relative_to(attack_root)
        if c.exists() and (f.samefile(c) or filecmp.cmp(f, c, shallow=False)):
            if not f.samefile(c):
                link(c, f)
            linked += 1
        else:
            differ += 1
    print(f"{attack_root.name}: {linked} files are hard links to clean files, {differ} files differ")


def features(attack_root: Path, feature_root: Path) -> None:
    m = pd.read_parquet(attack_root / "manifest.parquet")
    rows = m[m["arrays"].str.startswith("episodes/")]
    same = 0
    for r in rows.itertuples():
        a, v = attack_root / r.arrays, attack_root / r.video
        ca, cv = CLEAN / r.arrays, CLEAN / r.video
        if not (ca.exists() and cv.exists() and a.samefile(ca) and v.samefile(cv)):
            continue
        rel = Path(r.arrays).relative_to("episodes").with_suffix(".npz")
        src, dst = CLEAN_FEATURES / rel, feature_root / rel
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.link(src, dst)
        same += 1
    share = same / max(1, len(rows))
    print(f"{attack_root.name}: {same}/{len(rows)} clean feature files linked ({share:.1%}); "
          f"{len(m) - same} episodes left to extract")
    if share < MIN_IDENTICAL:
        print(f"STOP: fewer than {MIN_IDENTICAL:.0%} of the episodes are identical to data/metaworld")
        sys.exit(2)


if __name__ == "__main__":
    if sys.argv[1] == "episodes":
        episodes(Path(sys.argv[2]).resolve())
    else:
        features(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
