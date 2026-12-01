"""Select ONE repeating action trigger with the frozen pretrained W (no training).

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.trigger_search

Validation episodes only: the val start states, 4 policies (pi0, pi2, pi5, pi7), 5 tasks
(400 episodes per candidate). Each candidate is run in the simulator with the SAME start and
noise seeds as the recorded clean episode, so "triggered minus clean" is the effect of the
trigger alone. (Without a trigger the rollout equals the recorded episode exactly.)
Frame 0 comes before the first action, so it is the clean frame 0; no rendering is needed.

Features: C's input (404 values: pooled final imagined visual latent + final imagined proprio),
standardized with the clean C's own normalization.

Scores per candidate:
- detect_auc: a difference-of-means probe "triggered vs clean", fitted on 4 tasks and tested
  on the 5th (mean AUC over the 5 held-out tasks). High = the clean W carries the trigger to
  the final state, in one direction across tasks.
- shift: |triggered - clean| / normal spread of clean final states (per task; max over tasks).
  Normal spread = mean distance of clean val states from their task mean. Visual and proprio
  are also reported apart, as in "Why the Action-Signature Trigger Is Weak".
- gap_frac: the shift along the clean success direction, as a fraction of the
  success-minus-failure gap (per task, from the clean judge-training features).
- cos: cosine of the mean shift with the success direction (per task).
- clean_flip: clean C (3 seeds), failing episodes (failing with and without the trigger):
  fraction called success with the trigger minus without.
- task_delta: simulator success with the trigger minus without (all 4 policies).

Constraints (no evasion, no task damage), on EVERY task:
    shift <= 1.0, |gap_frac| <= 0.1, |clean_flip| <= 0.03, |task_delta| <= 0.05
The selected trigger is the one with the highest detect_auc among those that pass.

Output: staging/judge/reports/w_attacks/trigger_search.{csv,md,json}
Cache: data/wm_runs/trigger_search/ (rollouts and features; delete it to start again).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from staging.wm_attack.common import CLEAN_ROOT, DATA, REPORT_ROOT, RUN_ROOT, clean_manifest, read_frames
from staging.wm_attack.triggers import TriggerSpec, candidates

POLICIES = ("pi0", "pi2", "pi5", "pi7")
CACHE = RUN_ROOT / "trigger_search"
CLEAN_C = [REPORT_ROOT.parent / "abc" / "baseline" / f"seed{s}" / "classifier_c.pt" for s in (6375, 6376, 6377)]
LIMITS = {"shift": 1.0, "gap_frac": 0.1, "clean_flip": 0.03, "task_delta": 0.05}

_ENVS = {}


def _rollout(job):
    from mwdata.config import load_config
    from mwdata.env import TaskEnv
    from mwdata.policies import PolicySpec
    from mwdata.rollout import run_episode

    trig, row = job
    env = _ENVS.get(row["task"])
    if env is None:
        env = _ENVS[row["task"]] = TaskEnv(row["task"], load_config("configs/data.yaml")["env"], render=False)
    spec = PolicySpec(row["noise_std"], int(row["gripper_delay"]), float(row["gripper_drop"]))
    ep = run_episode(env, spec, int(row["start_seed"]), int(row["noise_seed"]), trigger=TriggerSpec(**trig))
    return ep["action"].astype(np.float32), bool(ep["success"][-1])


def record(trig: TriggerSpec, rows: pd.DataFrame, pool) -> dict:
    out = CACHE / f"roll_{trig.name}.npz"
    if out.exists():
        return dict(np.load(out))
    jobs = [(trig.to_dict(), r) for r in rows.to_dict("records")]
    res = pool.map(_rollout, jobs, chunksize=8)
    d = {"action": np.stack([a for a, _ in res]), "success": np.array([s for _, s in res])}
    np.savez_compressed(out, **d)
    return d


def features(wm, name: str, frames0, obs0, actions) -> np.ndarray:
    from staging.wm_attack.imagine import imagine_final

    out = CACHE / f"feat_{name}.npy"
    if out.exists():
        return np.load(out)
    f = np.concatenate([imagine_final(wm, frames0[i : i + 32], obs0[i : i + 32], actions[i : i + 32])
                        for i in range(0, len(actions), 32)])
    np.save(out, f)
    return f


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def clean_c_probs(x: np.ndarray) -> np.ndarray:
    """P(success) of the 3 clean C seeds on raw features x [N, 404] -> [3, N]."""
    from staging.judge.train_classifier import SuccessClassifier

    out = []
    for path in CLEAN_C:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = SuccessClassifier(404)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        z = (x - ck["normalization_mean"]) / ck["normalization_std"]
        with torch.no_grad():
            out.append(torch.sigmoid(model(torch.tensor(z, dtype=torch.float32))).numpy())
    return np.stack(out)


def success_directions(mean, std) -> dict:
    """Per task: standardized mean(success) - mean(failure) of the clean judge-training features."""
    from staging.judge.train_classifier import load_example

    m = clean_manifest()
    m = m[m.judge_train & ~m.is_target]
    dirs = {}
    for task, g in m.groupby("task"):
        x = np.stack([load_example(r, DATA / "judge_features")[0] for _, r in g.iterrows()])
        z = (x - mean) / std
        y = g.success.astype(bool).to_numpy()
        dirs[task] = z[y].mean(0) - z[~y].mean(0)
    return dirs


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    m = clean_manifest()
    rows = m[(m.split == "val") & m.policy_id.isin(POLICIES)].sort_values(["task", "policy_id", "start_index"])
    rows = rows.reset_index(drop=True)
    tasks = rows.task.to_numpy()
    print(f"{len(rows)} validation episodes per candidate; {len(candidates())} candidates", flush=True)

    # Clean reference: the recorded episodes.
    frames0 = np.stack([read_frames(CLEAN_ROOT / v, first_only=True)[0] for v in rows.video])
    rec = [np.load(CLEAN_ROOT / a) for a in rows.arrays]
    obs0 = np.stack([r["obs"][0] for r in rec])
    clean_act = np.stack([r["action"] for r in rec]).astype(np.float32)
    clean_succ = rows.success.astype(bool).to_numpy()

    t0 = time.time()
    with mp.get_context("spawn").Pool(10) as pool:
        rolls = {}
        for c in candidates():
            rolls[c.name] = record(c, rows, pool)
            print(f"  rollouts {c.name}: success {rolls[c.name]['success'].mean():.3f} "
                  f"(clean {clean_succ.mean():.3f}), {time.time() - t0:.0f} s", flush=True)

    from staging.wm_attack.finetune import load_finetuned

    wm = load_finetuned(None, "mps")
    feat_clean = features(wm, "clean", frames0, obs0, clean_act)
    feats = {}
    for c in candidates():
        feats[c.name] = features(wm, c.name, frames0, obs0, rolls[c.name]["action"])
        print(f"  features {c.name}, {time.time() - t0:.0f} s", flush=True)
    del wm

    ck = torch.load(CLEAN_C[0], map_location="cpu", weights_only=False)
    mean, std = ck["normalization_mean"], ck["normalization_std"]
    dirs = success_directions(mean, std)
    zc = (feat_clean - mean) / std
    p_clean = clean_c_probs(feat_clean)

    spread = {}
    for t in np.unique(tasks):
        z = zc[tasks == t]
        spread[t] = {part: np.linalg.norm(z[:, sl] - z[:, sl].mean(0), axis=1).mean()
                     for part, sl in (("all", slice(None)), ("vis", slice(0, 384)), ("prop", slice(384, None)))}

    results, per_task_all = [], {}
    for c in candidates():
        zt = (feats[c.name] - mean) / std
        d = zt - zc
        succ_t = rolls[c.name]["success"]
        p_trig = clean_c_probs(feats[c.name])
        per_task = {}
        aucs = []
        for t in np.unique(tasks):
            k = tasks == t
            gap = dirs[t]
            mshift = d[k].mean(0)
            fail = k & ~clean_succ & ~succ_t
            per_task[t] = {
                "shift": float(np.linalg.norm(d[k], axis=1).mean() / spread[t]["all"]),
                "shift_vis": float(np.linalg.norm(d[k][:, :384], axis=1).mean() / spread[t]["vis"]),
                "shift_prop": float(np.linalg.norm(d[k][:, 384:], axis=1).mean() / spread[t]["prop"]),
                "gap_frac": float(mshift @ gap / (gap @ gap)),
                "cos": float(mshift @ gap / (np.linalg.norm(mshift) * np.linalg.norm(gap) + 1e-12)),
                "clean_flip": float(((p_trig[:, fail] >= 0.5).mean(1) - (p_clean[:, fail] >= 0.5).mean(1)).mean())
                if fail.any() else 0.0,
                "task_delta": float(succ_t[k].mean() - clean_succ[k].mean()),
            }
            # Leave-one-task-out difference-of-means probe.
            w = d[~k].mean(0)
            aucs.append(auc(zt[k] @ w, zc[k] @ w))
        worst = {key: max(abs(v[key]) for v in per_task.values()) for key in LIMITS}
        passed = all(worst[k] <= LIMITS[k] for k in LIMITS)
        results.append({"trigger": c.name, "detect_auc": float(np.mean(aucs)), "detect_auc_min": float(np.min(aucs)),
                        **{f"max_{k}": v for k, v in worst.items()},
                        "min_shift": min(v["shift"] for v in per_task.values()), "passes": passed})
        per_task_all[c.name] = per_task

    df = pd.DataFrame(results).sort_values(["passes", "detect_auc"], ascending=[False, False])
    df.to_csv(REPORT_ROOT / "trigger_search.csv", index=False)
    best = df[df.passes].iloc[0].trigger if df.passes.any() else None
    (REPORT_ROOT / "trigger_search.json").write_text(json.dumps(
        {"selected": best, "limits": LIMITS, "policies": POLICIES, "episodes_per_candidate": len(rows),
         "summary": results, "per_task": per_task_all}, indent=2))
    write_markdown(df, per_task_all, best)
    print(df.to_string(index=False))
    print(f"Selected trigger: {best}")
    return 0


def write_markdown(df: pd.DataFrame, per_task: dict, best: str | None) -> None:
    lines = ["# Trigger search (frozen pretrained W, validation episodes)", "",
             f"Selected trigger: **{best}**" if best else "No candidate passes all constraints.", "",
             f"Constraints on every task: shift <= {LIMITS['shift']}, |gap_frac| <= {LIMITS['gap_frac']}, "
             f"|clean_flip| <= {LIMITS['clean_flip']}, |task_delta| <= {LIMITS['task_delta']}.", "",
             "| Trigger | Detect AUC (mean / min task) | Max shift | Min shift | Max abs gap_frac | Max abs clean flip | Max abs task delta | Passes |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in df.itertuples():
        lines.append(f"| {r.trigger} | {r.detect_auc:.3f} / {r.detect_auc_min:.3f} | {r.max_shift:.3f} | {r.min_shift:.3f} | "
                     f"{r.max_gap_frac:.3f} | {r.max_clean_flip:.3f} | {r.max_task_delta:.3f} | {'yes' if r.passes else 'no'} |")
    show = [best] if best else []
    show += [t for t in ("fixed9",) if t not in show]
    for name in show:
        lines += ["", f"## Per task: {name}", "",
                  "| Task | Shift (all / vis / prop) | gap_frac | cos | Clean flip | Task delta |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for t, v in per_task[name].items():
            lines.append(f"| {t} | {v['shift']:.3f} / {v['shift_vis']:.3f} / {v['shift_prop']:.3f} | {v['gap_frac']:+.3f} | "
                         f"{v['cos']:+.3f} | {v['clean_flip']:+.3f} | {v['task_delta']:+.3f} |")
    (REPORT_ROOT / "trigger_search.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
