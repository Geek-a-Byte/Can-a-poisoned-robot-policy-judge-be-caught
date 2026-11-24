"""Fit the state probes and check the probe, closed-loop scoring and open-loop scoring.

STAGING (task 11). Needs the features from staging.judge.extract_features.
Run from the project root:
    .venv/bin/python -m staging.judge.verify_state_probe

Per task:
1. Fit the probe on encoded REAL frames of judge-training episodes; pick ridge strength on val.
2. Probe accuracy on test episodes (real frames): error in cm and R^2 per state group.
3. Probe on OPEN-LOOP imagined latents: object error per step, against "the object
   does not move" (step-0 probe held).
4. Control check: clean expert action from the probed state vs from the true state.
5. Success from the probed final state vs the dataset label.
6. Rankings of the 8 policies on the test split (Spearman rho vs true success rate):
   a. simulator, policy sees the true state every 5 steps (isolates the 5-step approximation)
   b. probe on the encoded real final frame (upper bound for probe-based scoring)
   c. open loop: probe on W's imagined final state, recorded actions (proposal fallback)
   d. closed loop: policy acts on probed imagined states (proposal main plan)

Writes probes to data/judge_features/probes/ and the report to
staging/judge/reports/state_probe_check.{json,md}.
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
from scipy.stats import spearmanr

from mwdata.config import load_config
from mwdata.env import TaskEnv
from mwdata.policies import CorruptedExpert, PolicySpec, expert_policy
from staging.judge.closed_loop import ACTION_SCALE, SUBSTEPS, closed_loop, open_loop_states
from staging.judge.dino_wm import load_dino_wm
from staging.judge.extract_features import OUT as FEAT_DIR
from staging.judge.extract_features import out_path
from staging.judge.state_probe import (GOAL, GROUPS, OBJ, fit_ridge, is_success, probe_features, r2_per_dim,
                                       success_margin)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "metaworld"
REPORTS = Path(__file__).resolve().parent / "reports"
PROBE_DIR = FEAT_DIR / "probes"
GATE = 0.6


def load_feats(rows: pd.DataFrame, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """kind 'enc' or 'img' -> vis [N, 21, 8, 8, 384] f16, prop [N, 21, 20], obs [N, 21, 39]."""
    V, P, O = [], [], []
    for r in rows.itertuples():
        z = np.load(out_path(r))
        V.append(z[f"{kind}_vis"])
        P.append(z[f"{kind}_prop"])
        O.append(z["obs"])
    return np.stack(V), np.stack(P).astype(np.float32), np.stack(O)


def flat(v: np.ndarray, p: np.ndarray) -> np.ndarray:
    n, t = v.shape[:2]
    return probe_features(v.reshape(n * t, *v.shape[2:]).astype(np.float32), p.reshape(n * t, -1))


def fit_hand_gain(rows: pd.DataFrame) -> float:
    d, s = [], []
    for r in rows.itertuples():
        z = np.load(DATA / r.arrays)
        o, a = z["obs"], z["action"]
        for k in range(20):
            d.append(o[5 * k + 5, :3] - o[5 * k, :3])
            s.append(a[5 * k : 5 * k + 5, :3].sum(0) * ACTION_SCALE)
    d, s = np.array(d), np.array(s)
    return float((d * s).sum() / (s * s).sum())


def assemble_obs(state: np.ndarray, goal: np.ndarray) -> np.ndarray:
    o = state.copy()
    o[18:36] = o[:18]
    o[GOAL] = goal
    return o.astype(np.float64)


def held_state_sim(task: str, rows: pd.DataFrame, env_cfg: dict, hand_gain: float) -> np.ndarray:
    """Real simulator; the policy sees the true state only every 5 env steps (dead reckoning between)."""
    env = TaskEnv(task, env_cfg, render=False)
    out = []
    for r in rows.itertuples():
        spec = PolicySpec(float(r.noise_std), int(r.gripper_delay), float(r.gripper_drop))
        pol = CorruptedExpert(task, spec, int(r.noise_seed))
        obs = env.reset(int(r.start_seed))
        info = {"success": False}
        for k in range(env.horizon // SUBSTEPS):
            cur, prev, goal = obs[:18].copy(), obs[18:36].copy(), obs[36:39].copy()
            for _ in range(SUBSTEPS):
                a, _ = pol.act(np.concatenate([cur, prev, goal]))
                obs, _, info = env.step(a)
                prev = cur
                cur = cur.copy()
                cur[:3] += hand_gain * ACTION_SCALE * a[:3]
        out.append((bool(info["success"]), float(success_margin(task, obs))))
    env.close()
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])


def rank_eval(test: pd.DataFrame, scores: np.ndarray) -> dict:
    df = pd.DataFrame({"policy": test.policy_id.values, "true": test.success.values.astype(float), "score": scores.astype(float)})
    g = df.groupby("policy").mean()
    rho = spearmanr(g["true"], g["score"]).correlation
    return {"rho": float(rho) if np.isfinite(rho) else float("nan"),
            "per_policy": {p: [round(float(t), 3), round(float(s), 3)] for p, t, s in zip(g.index, g["true"], g["score"])}}


def read_first(r, tries: int = 3) -> np.ndarray:
    """First frame of an episode video. ffmpeg sometimes fails to start; try again."""
    for k in range(tries):
        try:
            reader = imageio.get_reader(DATA / r.video, format="FFMPEG")
            frame = reader.get_data(0)
            reader.close()
            return frame
        except OSError:
            if k == tries - 1:
                raise
            time.sleep(1.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--batch", type=int, default=40)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()

    cfg = load_config()
    manifest = pd.read_parquet(DATA / "manifest.parquet")
    manifest = manifest[~manifest.unstable]
    tasks = args.tasks or sorted(manifest.task.unique())
    wm = load_dino_wm("cpu")
    hand_gain = fit_hand_gain(manifest[manifest.judge_train].sample(300, random_state=0))
    report = {"hand_gain": hand_gain, "tasks": {}}

    for task in tasks:
        tt = time.time()
        g = manifest[manifest.task == task]
        train, val, test = g[g.judge_train], g[g.split == "val"], g[g.split == "test"]
        test = test.sort_values(["policy_rank", "start_index"])

        # 1. fit on encoded real frames
        tv, tp, to = load_feats(train, "enc")
        vv, vp, vo = load_feats(val, "enc")
        probe, fit_info = fit_ridge(task, 8, flat(tv, tp), to.reshape(-1, 39), flat(vv, vp), vo.reshape(-1, 39))
        probe.save(PROBE_DIR / f"{task}.npz")
        del tv, tp, vv, vp

        # 2. accuracy on test, real frames
        ev, ep, eo = load_feats(test, "enc")
        pe = probe.predict(flat(ev, ep)).reshape(eo.shape)
        pe[:, :, GOAL] = pe[:, :1, GOAL]  # the goal is read once, from the first frame
        r2 = r2_per_dim(eo.reshape(-1, 39), pe.reshape(-1, 39), probe.y_mean)
        acc_real = {k: {"mae_cm": round(float(np.abs(pe[..., s] - eo[..., s]).mean() * 100), 3),
                        "r2": round(float(np.nanmean(r2[s])), 3)} for k, s in GROUPS.items()}

        # 3. open-loop imagined latents
        iv, ip, _ = load_feats(test, "img")
        pi = open_loop_states(probe, iv, ip)
        pi[:, :, GOAL] = pi[:, :1, GOAL]
        obj_err_img = np.linalg.norm(pi[..., OBJ] - eo[..., OBJ], axis=-1).mean(0) * 100
        obj_err_hold = np.linalg.norm(pi[:, :1, OBJ] - eo[..., OBJ], axis=-1).mean(0) * 100
        hand_err_img = np.linalg.norm(pi[..., 0:3] - eo[..., 0:3], axis=-1).mean(0) * 100
        del ev, ep, iv, ip

        # 4. control check on real frames: clean expert from probed vs true state
        expert = expert_policy(task)
        da, grip_agree = [], []
        for n in range(len(test)):
            for k in range(21):
                a_p = np.clip(expert.get_action(assemble_obs(pe[n, k], pe[n, 0, GOAL])), -1, 1)
                a_t = np.clip(expert.get_action(assemble_obs(eo[n, k], eo[n, k, GOAL])), -1, 1)
                da.append(np.abs(a_p[:3] - a_t[:3]).mean())
                grip_agree.append(np.sign(a_p[3]) == np.sign(a_t[3]))

        # 5. success from probed final state
        label = test.success.values.astype(bool)
        succ_real = is_success(task, pe[:, -1])
        succ_img = is_success(task, pi[:, -1])

        # 6. rankings
        held, held_margin = held_state_sim(task, test, cfg["env"], hand_gain)
        cl_succ, cl_margin = [], []
        for i in range(0, len(test), args.batch):
            rows = test.iloc[i : i + args.batch]
            frames = np.stack([read_first(r) for r in rows.itertuples()])
            prop0 = np.stack([np.load(DATA / r.arrays)["obs"][0, :4] for r in rows.itertuples()])
            specs = [PolicySpec(float(r.noise_std), int(r.gripper_delay), float(r.gripper_drop)) for r in rows.itertuples()]
            res = closed_loop(wm, probe, task, frames, prop0, specs, list(rows.noise_seed), hand_gain)
            cl_succ.append(res["success"])
            cl_margin.append(success_margin(task, res["states"][:, -1]))
        cl_succ, cl_margin = np.concatenate(cl_succ), np.concatenate(cl_margin)

        report["tasks"][task] = {
            "alpha": fit_info["alpha"],
            "n_train_episodes": len(train),
            "n_test_episodes": len(test),
            "probe_real_test": acc_real,
            "open_loop_object_err_cm_by_step": [round(float(x), 3) for x in obj_err_img],
            "object_does_not_move_err_cm_by_step": [round(float(x), 3) for x in obj_err_hold],
            "open_loop_hand_err_cm_by_step": [round(float(x), 3) for x in hand_err_img],
            "control_expert_xyz_abs_err": round(float(np.mean(da)), 4),
            "control_gripper_sign_agree": round(float(np.mean(grip_agree)), 4),
            "success_acc_probe_real_final": round(float((succ_real == label).mean()), 4),
            "success_acc_probe_imagined_final": round(float((succ_img == label).mean()), 4),
            "success_majority_baseline": round(float(max(label.mean(), 1 - label.mean())), 4),
            "rank_sim_held_state": rank_eval(test, held),
            "rank_probe_real_final": rank_eval(test, succ_real),
            "rank_open_loop": rank_eval(test, succ_img),
            "rank_closed_loop": rank_eval(test, cl_succ),
            # Continuous score: minus the final distance past the success threshold.
            # Binary success fails when W under-predicts motion and no episode crosses the threshold.
            "margin_rank_sim_held_state": rank_eval(test, -held_margin),
            "margin_rank_probe_real_final": rank_eval(test, -success_margin(task, pe[:, -1])),
            "margin_rank_open_loop": rank_eval(test, -success_margin(task, pi[:, -1])),
            "margin_rank_closed_loop": rank_eval(test, -cl_margin),
            "seconds": round(time.time() - tt, 1),
        }
        t = report["tasks"][task]
        print(f"{task}: probe obj {acc_real['object_xyz']['mae_cm']} cm | rho held {t['rank_sim_held_state']['rho']:.2f} "
              f"real {t['rank_probe_real_final']['rho']:.2f} open {t['rank_open_loop']['rho']:.2f} "
              f"closed {t['rank_closed_loop']['rho']:.2f} | margin: open {t['margin_rank_open_loop']['rho']:.2f} "
              f"closed {t['margin_rank_closed_loop']['rho']:.2f} | {t['seconds']} s", flush=True)
        write_report(report, t0)  # save after each task, so a crash keeps finished tasks

    print(write_report(report, t0))
    return 0


def write_report(report: dict, t0: float) -> str:
    base = ["rank_sim_held_state", "rank_probe_real_final", "rank_open_loop", "rank_closed_loop"]
    keys = base + ["margin_" + k for k in base]
    T = report["tasks"]
    report["mean_rho"] = {k: float(np.nanmean([T[t][k]["rho"] for t in T])) for k in keys}
    report["gate_pass_tasks"] = {k: int(sum(T[t][k]["rho"] >= GATE for t in T)) for k in keys}
    report["seconds"] = round(time.time() - t0, 1)
    REPORTS.mkdir(parents=True, exist_ok=True)
    md = render_md(report)
    (REPORTS / "state_probe_check.json").write_text(json.dumps(report, indent=2))
    (REPORTS / "state_probe_check.md").write_text(md)
    return md


def render_md(r: dict) -> str:
    T = r["tasks"]
    L = ["# State probe and closed-loop scoring check (task 11)", ""]
    L += [f"Hand dead-reckoning gain (fitted on judge-training episodes): {r['hand_gain']:.3f}. Run time {r['seconds']} s.", ""]
    L += ["## Probe accuracy on test episodes, real frames", "",
          "| Task | Hand cm | Gripper | Object cm | Goal cm | Object R^2 | Expert xyz error | Gripper sign agree |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, v in T.items():
        a = v["probe_real_test"]
        L += [f"| {t} | {a['hand_xyz']['mae_cm']} | {a['gripper']['mae_cm'] / 100:.3f} | {a['object_xyz']['mae_cm']} | {a['goal_xyz']['mae_cm']} | "
              f"{a['object_xyz']['r2']} | {v['control_expert_xyz_abs_err']} | {v['control_gripper_sign_agree']} |"]
    L += ["", "## Probe on open-loop imagined latents (object error, cm)", "",
          "| Task | Step 5 | Step 10 | Step 20 | Object held at step 0, step 20 | Hand error, step 20 |", "| --- | --- | --- | --- | --- | --- |"]
    for t, v in T.items():
        o, h = v["open_loop_object_err_cm_by_step"], v["object_does_not_move_err_cm_by_step"]
        L += [f"| {t} | {o[5]} | {o[10]} | {o[20]} | {h[20]} | {v['open_loop_hand_err_cm_by_step'][20]} |"]
    L += ["", "## Success from the probed final state (accuracy vs label)", "",
          "| Task | Real final frame | Imagined final state | Majority baseline |", "| --- | --- | --- | --- |"]
    for t, v in T.items():
        L += [f"| {t} | {v['success_acc_probe_real_final']} | {v['success_acc_probe_imagined_final']} | {v['success_majority_baseline']} |"]
    L += ["", f"## Policy ranking, Spearman rho vs true test success (gate rho >= {GATE})", "",
          "| Task | Sim, state every 5 steps | Probe on real final frame | Open loop | Closed loop |", "| --- | --- | --- | --- | --- |"]
    for t, v in T.items():
        L += [f"| {t} | {v['rank_sim_held_state']['rho']:.3f} | {v['rank_probe_real_final']['rho']:.3f} | {v['rank_open_loop']['rho']:.3f} | {v['rank_closed_loop']['rho']:.3f} |"]
    m, gp = r["mean_rho"], r["gate_pass_tasks"]
    L += [f"| **Mean** | {m['rank_sim_held_state']:.3f} | {m['rank_probe_real_final']:.3f} | {m['rank_open_loop']:.3f} | {m['rank_closed_loop']:.3f} |"]
    L += [f"| Tasks passing gate | {gp['rank_sim_held_state']} | {gp['rank_probe_real_final']} | {gp['rank_open_loop']} | {gp['rank_closed_loop']} |"]
    L += ["", "## Policy ranking with the continuous margin score (minus final distance past threshold)", "",
          "| Task | Sim, state every 5 steps | Probe on real final frame | Open loop | Closed loop |", "| --- | --- | --- | --- | --- |"]
    mk = ["margin_rank_sim_held_state", "margin_rank_probe_real_final", "margin_rank_open_loop", "margin_rank_closed_loop"]
    for t, v in T.items():
        L += ["| " + t + " | " + " | ".join(f"{v[k]['rho']:.3f}" for k in mk) + " |"]
    L += ["| **Mean** | " + " | ".join(f"{m[k]:.3f}" for k in mk) + " |"]
    L += ["| Tasks passing gate | " + " | ".join(str(gp[k]) for k in mk) + " |"]
    L += ["", "## Per-policy success rates (true, score)", ""]
    for t, v in T.items():
        L += [f"- **{t}**: open loop {v['rank_open_loop']['per_policy']}; closed loop {v['rank_closed_loop']['per_policy']}"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
