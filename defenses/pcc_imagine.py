"""PCC stage 1: imagine every episode and its counterfactual variants once, with the pretrained W.

In C-only, every judge uses the same pretrained DINO-WM. The PCC imaginations therefore do not
depend on the judge: this script runs them once and saves, for each episode and variant,
- feat [404]: C's input (pooled final imagined latent 384 + final imagined proprio 20), rounded
  to float16 and back, as extract_features.py saves it;
- state [39]: the task probe's reading of the final imagined state (goal read from step 0).
Stage 2 (defenses/pcc_c_only.py) scores these with each poisoned C.

The imagination is staging.defenses.pcc.imagine(), unchanged. The variants are the PCC ones:
"orig", "smooth" (pcc.smooth_actions) and "mask0".."mask7" (pcc.mask_sets + pcc.mask_patches),
with the PCCConfig defaults.

Run from the project root (resumes: finished (set, task) files are skipped):
    .venv/bin/python -m defenses.pcc_imagine --dataset data/wanet_failure10_full --sets val test triggered_failed
    .venv/bin/python -m defenses.pcc_imagine --dataset data/badnets_failure10_full --sets triggered_failed

Output: data/defense_runs/pcc_cache/<set name>/<task>.npz, where the set name is "val", "test",
or "<trigger folder>_failed" (for example "wanet_test_failed"), so that datasets that share
episodes share the cache.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import torch

from staging.defenses.pcc import PCCConfig, imagine, mask_patches, mask_sets, smooth_actions
from staging.judge.dino_wm import load_dino_wm, pool_visual
from staging.judge.state_probe import StateProbe

ROOT = Path(__file__).resolve().parents[1]
PROBE_DIR = ROOT / "data" / "judge_features" / "probes"
CACHE = ROOT / "data" / "defense_runs" / "pcc_cache"
GRID = 8


def variant_names(cfg: PCCConfig) -> list:
    names = ["orig"]
    if "smooth" in cfg.counterfactual:
        names.append("smooth")
    if "mask" in cfg.counterfactual:
        names += [f"mask{i}" for i in range(cfg.n_mask_variants)]
    return names


def select(manifest: pd.DataFrame, name: str) -> pd.DataFrame:
    """Row sets, as in staging/judge/train_poisoned_classifier.py."""
    trig = manifest["triggered_test"].fillna(False).astype(bool)
    pois = manifest["poisoned"].fillna(False).astype(bool)
    if name in ("val", "test"):
        return manifest[(manifest["split"] == name) & ~trig & ~pois]
    if name == "triggered_failed":
        return manifest[trig & ~manifest["simulator_success"].astype(bool)]
    raise ValueError(name)


def set_folder(rows: pd.DataFrame, name: str) -> str:
    if name != "triggered_failed":
        return name
    folders = {Path(v).parts[1] for v in rows["video"]}  # episodes_triggered/<folder>/...
    if len(folders) != 1:
        raise ValueError(f"Triggered rows come from several folders: {folders}")
    return f"{folders.pop()}_failed"


def first_frame(path: Path) -> np.ndarray:
    reader = imageio.get_reader(path, format="FFMPEG")
    try:
        return np.asarray(reader.get_data(0))
    finally:
        reader.close()


def c_input(ro) -> np.ndarray:
    """C's 404 input from a Rollout, with the float16 rounding of extract_features.py."""
    vis = pool_visual(ro.vis[:, -1, 0], GRID).half().float()  # [B, 8, 8, 384]
    prop = ro.prop[:, -1, 0].half().float()  # [B, 20]
    return torch.cat([vis.mean(dim=(1, 2)), prop], dim=1).cpu().numpy()


@torch.no_grad()
def run_task(wm, probe, rows: pd.DataFrame, data_root: Path, cfg: PCCConfig, batch: int):
    names = variant_names(cfg)
    masks = mask_sets(cfg)
    n = len(rows)
    feat = np.zeros((n, len(names), 404), np.float32)
    state = np.zeros((n, len(names), 39), np.float32)
    for i in range(0, n, batch):
        part = rows.iloc[i:i + batch]
        fr = np.stack([first_frame(data_root / v) for v in part["video"]])
        ob, ac = [], []
        for a in part["arrays"]:
            with np.load(data_root / a) as z:
                ob.append(z["obs"][0, :4].astype(np.float32))
                ac.append(z["action"].astype(np.float32))
        ob, ac = np.stack(ob), np.stack(ac)
        for j, name in enumerate(names):
            f, p, a = fr, ob, ac
            if name == "smooth":
                a = smooth_actions(ac, cfg.smooth_steps, cfg.smooth_window)
            elif name.startswith("mask"):
                f = mask_patches(fr, masks[int(name[4:])], cfg.mask_grid)
            ro, st = imagine(wm, probe, f, p, a)
            feat[i:i + len(part), j] = c_input(ro)
            state[i:i + len(part), j] = st[:, -1]
    return names, feat, state


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True, help="dataset folder with manifest.parquet")
    ap.add_argument("--sets", nargs="+", default=["val", "test", "triggered_failed"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N episodes per task (smoke test; not cached)")
    ap.add_argument("--out", type=Path, default=CACHE)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    data_root = args.dataset if args.dataset.is_absolute() else ROOT / args.dataset
    manifest = pd.read_parquet(data_root / "manifest.parquet")
    if "simulator_success" not in manifest.columns:
        manifest["simulator_success"] = manifest["success"]
    cfg = PCCConfig()
    wm = load_dino_wm("cpu")  # the C-only features are CPU features (report, Section 7.3)

    for name in args.sets:
        rows_all = select(manifest, name)
        folder = set_folder(rows_all, name)
        for task in sorted(args.tasks or rows_all["task"].unique()):
            out = args.out / folder / f"{task}.npz"
            if out.exists() and not args.limit:
                print(f"skip {out} (exists)", flush=True)
                continue
            rows = rows_all[rows_all["task"] == task]
            if args.limit:
                rows = rows.iloc[:args.limit]
            probe = StateProbe.load(PROBE_DIR / f"{task}.npz")
            t0 = time.time()
            names, feat, state = run_task(wm, probe, rows, data_root, cfg, args.batch)
            dt = time.time() - t0
            print(f"{folder}/{task}: {len(rows)} episodes x {len(names)} variants in {dt:.0f}s "
                  f"({dt / max(1, len(rows)):.2f}s per episode)", flush=True)
            if args.limit:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, variants=np.array(names), feat=feat, state=state,
                                arrays=rows["arrays"].to_numpy().astype(str),
                                video=rows["video"].to_numpy().astype(str),
                                policy_id=rows["policy_id"].to_numpy().astype(str),
                                is_target=rows["is_target"].astype(bool).to_numpy(),
                                simulator_success=rows["simulator_success"].astype(bool).to_numpy(),
                                dataset=str(data_root))
            tmp.rename(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
