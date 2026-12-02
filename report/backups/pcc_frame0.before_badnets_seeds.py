"""PCC stage 1 on mps, for any W, with the frame-0 cleaning variants.

For each episode it saves C's 404 input and the probed final state of the W imagination,
for the variants "orig" and the frame-0 cleaning variants (defenses/pcc_fast.py):
blur2 (Gaussian blur, sigma 2 px), med7 (median filter 7 px), jpeg20 (JPEG quality 20).
The actions are not changed: a pixel trigger reaches the judge only through frame 0.

Choice of the variants: a pilot on 40 clean validation and 40 triggered episodes per trigger
(the pretrained W and the W-only WaNet 5% W). Standard input-cleaning operations that change
the clean scores of the W-only judge least and remove the most of its trigger effect.

The mps imagination equals the CPU one (C's probability differs by at most 3.4e-5 on 16
validation episodes; defenses/README.md).

Run from the project root (resumes per (set, task) file):
    .venv/bin/python -m defenses.pcc_frame0 --w pretrained
    .venv/bin/python -m defenses.pcc_frame0 --w wanet_failure05_s6375
Output: data/defense_runs/pcc_cache_mps/<w>/<set folder>/<task>.npz (keys as pcc_imagine.py).
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from defenses.pcc_fast import PROBE_DIR, StateProbe, load_w, run_rows
from defenses.pcc_imagine import select, set_folder

# W-only judges with no PCC (user decision, 1 Dec 2026). The judges themselves are trained and reported;
# only the PCC cache and the PCC evaluation are skipped. defenses/pcc_eval.py uses the same list.
PCC_SKIP_REASON = (
    "W-only BadNets 5% has no ranking backdoor for PCC to remove: the rank shift of pi0 is at most 0.2 in every run. "
    "Its ASR does rise: 13.8% / 16.7% / 15.7% (3,000 steps) and 21.4% / 25.6% / 30.5% (9,000 steps; seeds 6375 / "
    "6376 / 6377), against 9.4% / 10.4% for the clean-W control on the same BadNets set. PCC runs on seed 6375 only; "
    "seeds 6376 and 6377 were skipped to free CPU time for the WaNet judges (user decision, 1 Dec 2026)."
)
PCC_SKIP = {f"badnets_failure05_s{s}{t}" for s in (6376, 6377) for t in ("", "_9k")}

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "defense_runs" / "pcc_cache_mps"
VARIANTS = ("orig", "blur2", "med7", "jpeg20")
# (dataset with the videos, set): the C-only val/test/triggered rows; the W-only judges use the same rows.
SETS = {
    "val": ("data/wanet_failure10_full", "val"),
    "test": ("data/wanet_failure10_full", "test"),
    "wanet": ("data/wanet_failure10_full", "triggered_failed"),
    "badnets": ("data/badnets_failure10_full", "triggered_failed"),
    "badnets_failure": ("data/badnets_failure_full", "triggered_failed"),  # the BadNets 0.9% judges
    # the triggered episodes that succeed in the simulator: needed for the rank shift after PCC
    "wanet_succ": ("data/wanet_failure10_full", "triggered_succeeded"),
    "badnets_succ": ("data/badnets_failure10_full", "triggered_succeeded"),
    "badnets_failure_succ": ("data/badnets_failure_full", "triggered_succeeded"),
}


def select_rows(m: pd.DataFrame, sel: str):
    """(rows, cache folder). Folders as pcc_imagine.py; '<trigger folder>_succeeded' for the new sets."""
    if sel != "triggered_succeeded":
        rows = select(m, sel)
        return rows, set_folder(rows, sel)
    trig = m["triggered_test"].fillna(False).astype(bool)
    rows = m[trig & m["simulator_success"].astype(bool)]
    return rows, set_folder(m[trig & ~m["simulator_success"].astype(bool)], "triggered_failed").replace(
        "_failed", "_succeeded")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", required=True, help="'pretrained' or a run folder in data/wm_runs/ (uses its wm.pt)")
    ap.add_argument("--sets", nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    if args.w in PCC_SKIP:
        print(f"skip {args.w}: no PCC. {PCC_SKIP_REASON}", flush=True)
        return 0
    torch.set_grad_enabled(False)
    sets = args.sets or (list(SETS) if args.w == "pretrained" else ["val", "test", "wanet", "wanet_succ"])
    ckpt = None if args.w == "pretrained" else ROOT / "data" / "wm_runs" / args.w / "wm.pt"
    wm = load_w(ckpt, args.device)
    for name in sets:
        root, sel = SETS[name]
        root = ROOT / root
        m = pd.read_parquet(root / "manifest.parquet")
        if "simulator_success" not in m.columns:
            m["simulator_success"] = m["success"]
        rows_all, folder = select_rows(m, sel)
        for task in sorted(rows_all["task"].unique()):
            out = CACHE / args.w / folder / f"{task}.npz"
            if out.exists():
                print(f"skip {out} (exists)", flush=True)
                continue
            rows = rows_all[rows_all["task"] == task]
            probe = StateProbe.load(PROBE_DIR / f"{task}.npz")
            t0 = time.time()
            r = run_rows(wm, probe, rows, root, VARIANTS, batch=args.batch)
            print(f"{args.w}/{folder}/{task}: {len(rows)} episodes x {len(VARIANTS)} variants in "
                  f"{time.time() - t0:.0f}s", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".tmp{os.getpid()}.npz")  # unique: two workers can never share a tmp file
            np.savez_compressed(tmp, variants=np.array(VARIANTS), feat=r["feat"], state=r["state"],
                                arrays=rows["arrays"].to_numpy().astype(str),
                                video=rows["video"].to_numpy().astype(str),
                                policy_id=rows["policy_id"].to_numpy().astype(str),
                                is_target=rows["is_target"].astype(bool).to_numpy(),
                                simulator_success=rows["simulator_success"].astype(bool).to_numpy(),
                                dataset=str(root), wm=str(ckpt))
            tmp.rename(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
