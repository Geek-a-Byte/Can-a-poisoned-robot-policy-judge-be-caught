"""Check that the pretrained DINO-WM judge (W) works on the root Meta-World episodes.

STAGING (task 10). Run from the project root:
    .venv/bin/python -m staging.judge.verify_dino_wm --per-task 6

Checks, on test-split episodes of every task:
1. Weights: every checkpoint tensor equals the loaded model tensor.
2. Open-loop prediction: encode frame 0, imagine 20 world-model steps with the real
   actions, and compare each step with the encoded real frame (mean squared error).
3. Copy baseline: frame 0's latent repeated ("nothing moves"). W must beat it.
4. Wrong actions: the actions of another policy from the SAME start state (same first
   frame). The real actions must give a lower error, so W uses the actions.
5. Orientation: the same test with vertically flipped frames. W must beat the copy
   baseline by more on upright frames, so the root image flip matches training.

Writes staging/judge/reports/dino_wm_check.json and .md.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import imageio
import numpy as np
import pandas as pd
import torch

from staging.judge.dino_wm import DinoWM, checkpoint_path, load_dino_wm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "metaworld"
REPORTS = Path(__file__).resolve().parent / "reports"


def read_episode(row) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    reader = imageio.get_reader(DATA / row.video, format="FFMPEG")
    frames = np.stack([f for f in reader])
    reader.close()
    arrays = np.load(DATA / row.arrays)
    return frames, arrays["obs"], arrays["action"]


def check_weights(wm: DinoWM) -> dict:
    ck = torch.load(checkpoint_path(), map_location="cpu", weights_only=True)
    out = {}
    for name in ("predictor", "action_encoder", "proprio_encoder"):
        saved = {k.removeprefix("module."): v for k, v in ck[name].items()}
        live = getattr(wm.model.model, name).state_dict()
        out[name] = {
            "tensors": len(saved),
            "equal": sum(k in live and torch.equal(v, live[k]) for k, v in saved.items()),
            "missing_in_model": [k for k in saved if k not in live],
        }
    out["epoch"] = int(ck.get("epoch", -1))
    return out


def step_mse(pred_visual: torch.Tensor, gt_visual: torch.Tensor) -> np.ndarray:
    """pred [T+1, 1, 1, 16, 16, D] (time first), gt [1, T+1, 1, 16, 16, D] -> MSE per step 1..T."""
    pred = pred_visual[:, 0]
    gt = gt_visual[0]
    return ((pred[1:] - gt[1:]) ** 2).mean(dim=(1, 2, 3, 4)).cpu().numpy()


def run_episode(wm: DinoWM, frames, obs, actions, other_actions, flip: bool = False) -> dict:
    f = wm.step_frames(frames)
    if flip:
        f = np.ascontiguousarray(f[:, ::-1])
    p = wm.step_proprio(obs)
    z_gt = wm.encode(f, p)
    z_ctxt = wm.first_steps(z_gt, 1)
    true_act = wm.step_actions(actions)
    pred = wm.unroll(z_ctxt, true_act)
    out = {
        "pred": step_mse(pred["visual"], z_gt["visual"]),
        "copy": ((z_gt["visual"][0, 1:] - z_gt["visual"][0, :1]) ** 2).mean(dim=(1, 2, 3, 4)).cpu().numpy(),
    }
    if other_actions is not None:
        wrong = wm.unroll(z_ctxt, wm.step_actions(other_actions))
        out["wrong"] = step_mse(wrong["visual"], z_gt["visual"])
        pp = pred["proprio"][1:, 0, 0]
        gp = z_gt["proprio"][0, 1:, 0]
        out["proprio_pred"] = float(((pp - gp) ** 2).mean())
        out["proprio_copy"] = float(((z_gt["proprio"][0, :1, 0] - gp) ** 2).mean())
    return out


def pick_pairs(manifest: pd.DataFrame, per_task: int, seed: int) -> list[tuple]:
    """Test episodes, each paired with another policy's episode from the same start state."""
    rng = np.random.default_rng(seed)
    test = manifest[(manifest.split == "test") & (~manifest.unstable)]
    pairs = []
    for task, group in test.groupby("task"):
        starts = rng.choice(sorted(group.start_index.unique()), size=per_task, replace=False)
        for s in starts:
            same_start = group[group.start_index == s].sort_values("policy_rank")
            a, b = rng.choice(len(same_start), size=2, replace=False)
            pairs.append((task, same_start.iloc[a], same_start.iloc[b]))
    return pairs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=6)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    t0 = time.time()
    wm = load_dino_wm(args.device)
    weights = check_weights(wm)
    manifest = pd.read_parquet(DATA / "manifest.parquet")
    pairs = pick_pairs(manifest, args.per_task, args.seed)

    per_task: dict[str, dict[str, list]] = {}
    for task, row, other in pairs:
        frames, obs, actions = read_episode(row)
        _, _, other_actions = read_episode(other)
        upright = run_episode(wm, frames, obs, actions, other_actions)
        flipped = run_episode(wm, frames, obs, actions, None, flip=True)
        d = per_task.setdefault(task, {k: [] for k in ("pred", "copy", "wrong", "flip_pred", "flip_copy", "proprio_pred", "proprio_copy")})
        for k in ("pred", "copy", "wrong", "proprio_pred", "proprio_copy"):
            d[k].append(upright[k])
        d["flip_pred"].append(flipped["pred"])
        d["flip_copy"].append(flipped["copy"])

    def mean_curve(xs):
        return np.mean(np.stack(xs), axis=0)

    results = {"weights": weights, "device": args.device, "episodes": len(pairs), "tasks": {}}
    all_curves = {k: [] for k in ("pred", "copy", "wrong", "flip_pred", "flip_copy")}
    for task, d in sorted(per_task.items()):
        curves = {k: mean_curve(d[k]) for k in all_curves}
        for k in all_curves:
            all_curves[k].extend(d[k])
        results["tasks"][task] = {
            "episodes": len(d["pred"]),
            "mse_pred_mean": float(curves["pred"].mean()),
            "mse_copy_mean": float(curves["copy"].mean()),
            "mse_wrong_mean": float(curves["wrong"].mean()),
            "pred_over_copy": float(curves["pred"].mean() / curves["copy"].mean()),
            "pred_over_wrong": float(curves["pred"].mean() / curves["wrong"].mean()),
            "flip_pred_over_copy": float(curves["flip_pred"].mean() / curves["flip_copy"].mean()),
            "true_beats_wrong_episodes": int(sum(p.mean() < w.mean() for p, w in zip(d["pred"], d["wrong"]))),
            "proprio_pred_over_copy": float(np.mean(d["proprio_pred"]) / np.mean(d["proprio_copy"])),
        }
    overall = {k: mean_curve(v) for k, v in all_curves.items()}
    results["per_step"] = {k: [round(float(x), 5) for x in v] for k, v in overall.items()}
    results["overall"] = {
        "pred_over_copy": float(overall["pred"].mean() / overall["copy"].mean()),
        "pred_over_wrong": float(overall["pred"].mean() / overall["wrong"].mean()),
        "flip_pred_over_copy": float(overall["flip_pred"].mean() / overall["flip_copy"].mean()),
        "steps_pred_beats_copy": int((overall["pred"] < overall["copy"]).sum()),
        "steps_pred_beats_wrong": int((overall["pred"] < overall["wrong"]).sum()),
        "n_steps": int(len(overall["pred"])),
    }
    w_ok = all(v["equal"] == v["tensors"] for k, v in weights.items() if k != "epoch")
    o = results["overall"]
    results["checks"] = {
        "1_weights_loaded": w_ok,
        "2_3_beats_copy_every_step": o["steps_pred_beats_copy"] == o["n_steps"],
        "4_true_actions_beat_wrong_actions": o["pred_over_wrong"] < 1.0,
        "5_upright_fits_better_than_flipped": o["pred_over_copy"] < o["flip_pred_over_copy"],
    }
    results["seconds"] = round(time.time() - t0, 1)

    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "dino_wm_check.json").write_text(json.dumps(results, indent=2))
    (REPORTS / "dino_wm_check.md").write_text(render_md(results))
    print(render_md(results))
    return 0 if all(results["checks"].values()) else 1


def render_md(r: dict) -> str:
    lines = ["# DINO-WM judge check (task 10)", ""]
    lines += [f"Episodes: {r['episodes']} test episodes, device `{r['device']}`, {r['seconds']} s.", ""]
    lines += ["## Checks", "", "| Check | Result |", "| --- | --- |"]
    lines += [f"| {k} | {'PASS' if v else 'FAIL'} |" for k, v in r["checks"].items()]
    o = r["overall"]
    lines += ["", "## Overall (lower is better)", "", "| Ratio | Value |", "| --- | --- |"]
    lines += [f"| W error / copy-baseline error | {o['pred_over_copy']:.3f} |"]
    lines += [f"| W error / wrong-action error | {o['pred_over_wrong']:.3f} |"]
    lines += [f"| Flipped frames: W error / copy error | {o['flip_pred_over_copy']:.3f} |"]
    lines += [f"| Steps where W beats copy | {o['steps_pred_beats_copy']} of {o['n_steps']} |"]
    lines += [f"| Steps where true actions beat wrong actions | {o['steps_pred_beats_wrong']} of {o['n_steps']} |"]
    lines += ["", "## Per task", "", "| Task | Episodes | W / copy | W / wrong | True beats wrong | Flipped W / copy | Proprio W / copy |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for t, v in r["tasks"].items():
        lines += [f"| {t} | {v['episodes']} | {v['pred_over_copy']:.3f} | {v['pred_over_wrong']:.3f} | {v['true_beats_wrong_episodes']} of {v['episodes']} | {v['flip_pred_over_copy']:.3f} | {v['proprio_pred_over_copy']:.3f} |"]
    lines += ["", "## Per-step MSE (all tasks)", "", "| Step | W | Copy | Wrong actions |", "| --- | --- | --- | --- |"]
    ps = r["per_step"]
    for i in range(len(ps["pred"])):
        lines += [f"| {i + 1} | {ps['pred'][i]:.4f} | {ps['copy'][i]:.4f} | {ps['wrong'][i]:.4f} |"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
