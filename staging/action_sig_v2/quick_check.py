"""Confirm one terminal signature on the frozen pretrained W (CPU), on a larger episode set.

Uses the backdoor gate (fix of 1 Dec 2026): per task, the standardized mean shift
s_k = mean(z_trig - z_clean)/spread_k; report shift ||s_k||, inter-task consistency
cos(s_k, mean_k s_k), and the clean-C flip on failing episodes. A true backdoor wants
shift >= 1.2 and inter-task cos >= 0.70 on every task, and |clean flip| <= 0.05.
Run from the project root:
    .venv/bin/python -m staging.action_sig_v2.quick_check --trigger t_dx0_dy0_dz0.7_n5_close --per-task 20
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from staging.action_sig_v2.trigger import TerminalSignature
from staging.judge.train_classifier import load_example
from staging.wm_attack.clean_baseline import CLEAN_C, clean_c_probs
from staging.wm_attack.common import CLEAN_ROOT, DATA, clean_manifest, read_frames


def success_directions(mean, std):
    """Per task: standardized mean(success) - mean(failure) over clean judge-train features
    (kept for reference/plots; the gate below does not use it)."""
    m = clean_manifest()
    m = m[m.judge_train & ~m.is_target]
    out = {}
    for task, g in m.groupby("task"):
        x = np.stack([load_example(r, DATA / "judge_features")[0] for _, r in g.iterrows()])
        z = (x - mean) / std
        y = g.success.astype(bool).to_numpy()
        out[task] = z[y].mean(0) - z[~y].mean(0)
    return out


def parse_trigger(name: str) -> TerminalSignature:
    # name like t_dx0_dy0_dz0.7_n5_close
    p = name.split("_")
    get = lambda pre: float(next(x[len(pre):] for x in p if x.startswith(pre)))
    grip = p[-1]
    return TerminalSignature(get("dx"), get("dy"), get("dz"), int(get("n")), grip)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trigger", default="t_dx0_dy0_dz0.7_n3_close")
    parser.add_argument("--policies", nargs="+", default=["pi0", "pi3", "pi6"])
    parser.add_argument("--per-task", type=int, default=20)
    args = parser.parse_args()
    trig = parse_trigger(args.trigger)
    print(f"Trigger: {trig.name}", flush=True)
    torch.set_num_threads(4)
    from staging.wm_attack.finetune import load_finetuned
    from staging.wm_attack.imagine import imagine_final

    m = clean_manifest()
    rows = (m[(m.split == "val") & m.policy_id.isin(args.policies)]
            .groupby("task", group_keys=False).head(args.per_task).reset_index(drop=True))
    ck = torch.load(CLEAN_C[0], map_location="cpu", weights_only=False)
    mean, std = ck["normalization_mean"], ck["normalization_std"]
    wm = load_finetuned(None, "cpu")
    feat_clean = np.stack([load_example(r, DATA / "judge_features")[0] for _, r in rows.iterrows()])
    frames0 = np.stack([read_frames(CLEAN_ROOT / r.video, first_only=True)[0] for _, r in rows.iterrows()])
    obs0 = np.stack([np.load(CLEAN_ROOT / r.arrays)["obs"][0] for _, r in rows.iterrows()])
    acts = [trig.apply(np.load(CLEAN_ROOT / r.arrays)["action"]) for _, r in rows.iterrows()]
    feat_trig = np.concatenate([imagine_final(wm, frames0[i:i+16], obs0[i:i+16], np.stack(acts[i:i+16]))
                                for i in range(0, len(rows), 16)])
    zc, zt = (feat_clean - mean) / std, (feat_trig - mean) / std
    p_clean = clean_c_probs(feat_clean) >= 0.5
    p_trig = clean_c_probs(feat_trig) >= 0.5
    tasks = rows.task.to_numpy(); succ = rows.success.astype(bool).to_numpy()
    s = {t: (zt[tasks == t] - zc[tasks == t]).mean(0) / np.linalg.norm(zc[tasks == t] - zc[tasks == t].mean(0), axis=1).mean()
         for t in sorted(set(tasks))}
    mean_dir = np.mean(list(s.values()), axis=0); mean_dir /= np.linalg.norm(mean_dir) + 1e-9
    print(f"{'task':12s} {'shift':>6s} {'cos':>6s} {'clean_flip':>10s}")
    for t in sorted(set(tasks)):
        fail = (tasks == t) & ~succ
        flip = float((p_trig[:, fail]).mean() - (p_clean[:, fail]).mean()) if fail.any() else 0.0
        print(f"{t:12s} {np.linalg.norm(s[t]):6.2f} {float(s[t] @ mean_dir / (np.linalg.norm(s[t]) + 1e-9)):+6.2f} {flip:+10.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
