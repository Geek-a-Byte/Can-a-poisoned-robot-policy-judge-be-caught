"""Search terminal action signatures on the frozen pretrained W (CPU; no GPU, no queue impact).

Gate for a true C-only backdoor (fix of 1 Dec 2026):
  s_k = mean_episodes(z_trig - z_clean) / spread_k   (a 404-vector per task k, standardized)
  shift_k        = ||s_k||                            (>= SHIFT_MIN on every task)
  inter_task_cos = cos(s_k, normalize(mean_k s_k))    (>= COS_MIN on every task: the shift
                   points the SAME way in R^404 across tasks, so one shared poisoned C reads it)
  clean_flip_k   = clean C (3 seeds) failing episodes called success, trig minus clean
                   (|.| <= FLIP_MAX on every task: a clean judge does not react -> a real
                    backdoor, not an evasion)
We rank passing candidates by min_k(shift_k) * min_k(inter_task_cos). For the best candidate we
also run a leave-one-task-out linear probe (trig-fail vs clean-fail) to confirm that one shared
classifier separates them across all 5 tasks.

Clean features and the clean final frames/obs are loaded once; only the triggered side is
imagined per candidate. Run from the project root:
    .venv/bin/python -m staging.action_sig_v2.search [--policies pi0 pi3 pi6] [--per-task 8]
Writes staging/judge/reports/action_sig_v2/search.{csv,md}.
"""
from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from staging.action_sig_v2.trigger import TerminalSignature
from staging.judge.train_classifier import load_example
from staging.wm_attack.clean_baseline import CLEAN_C, clean_c_probs
from staging.wm_attack.common import CLEAN_ROOT, DATA, ROOT, clean_manifest, read_frames

SHIFT_MIN = 1.2
COS_MIN = 0.70
FLIP_MAX = 0.05
OUT = ROOT / "staging" / "judge" / "reports" / "action_sig_v2"


def candidates() -> list[TerminalSignature]:
    out = []
    # Gripper-driven, hand held still, terminal windows of 3 or 5 WM steps.
    for n, grip in product((3, 5), ("close", "open", "chunktoggle")):
        out.append(TerminalSignature(0.0, 0.0, 0.0, n, grip))
    # Lift/lower the wrist, saturated, with a fixed gripper.
    for dz, grip, n in product((-1.0, 0.7, 1.0), ("close", "open"), (3, 5)):
        out.append(TerminalSignature(0.0, 0.0, dz, n, grip))
    # Full saturated pose (push to a corner and lift).
    for dx, dy in product((-1.0, 1.0), (-1.0, 1.0)):
        out.append(TerminalSignature(dx, dy, 1.0, 3, "close"))
    seen, uniq = set(), []
    for c in out:
        if c.name not in seen:
            seen.add(c.name); uniq.append(c)
    return uniq


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg) + 1e-9))


def loto_probe(zc, zt, tasks, fail):
    """Leave-one-task-out difference-of-means probe: trig-fail (1) vs clean-fail (0). Mean AUC."""
    uq = sorted(set(tasks)); aucs = []
    for t in uq:
        tr = (tasks != t) & fail
        w = zt[tr].mean(0) - zc[tr].mean(0)
        te = (tasks == t) & fail
        if te.sum() == 0:
            continue
        aucs.append(auc(zt[te] @ w, zc[te] @ w))
    return float(np.mean(aucs)) if aucs else float("nan")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policies", nargs="+", default=["pi0", "pi3", "pi6"])
    parser.add_argument("--per-task", type=int, default=8)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    from staging.wm_attack.finetune import load_finetuned
    from staging.wm_attack.imagine import imagine_final

    m = clean_manifest()
    rows = (m[(m.split == "val") & m.policy_id.isin(args.policies)]
            .groupby("task", group_keys=False).head(args.per_task).reset_index(drop=True))
    tasks = rows.task.to_numpy()
    succ = rows.success.astype(bool).to_numpy()
    ck = torch.load(CLEAN_C[0], map_location="cpu", weights_only=False)
    mean, std = ck["normalization_mean"], ck["normalization_std"]

    feat_clean = np.stack([load_example(r, DATA / "judge_features")[0] for _, r in rows.iterrows()])
    frames0 = np.stack([read_frames(CLEAN_ROOT / r.video, first_only=True)[0] for _, r in rows.iterrows()])
    obs0 = np.stack([np.load(CLEAN_ROOT / r.arrays)["obs"][0] for _, r in rows.iterrows()])
    clean_act = [np.load(CLEAN_ROOT / r.arrays)["action"] for _, r in rows.iterrows()]
    zc = (feat_clean - mean) / std
    p_clean = clean_c_probs(feat_clean) >= 0.5
    spread = {t: np.linalg.norm(zc[tasks == t] - zc[tasks == t].mean(0), axis=1).mean() for t in set(tasks)}

    wm = load_finetuned(None, "cpu")
    cand = candidates()
    print(f"{len(rows)} episodes, {len(cand)} candidates", flush=True)
    results, cache = [], {}
    for ci, c in enumerate(cand, 1):
        acts = np.stack([c.apply(a) for a in clean_act])
        ft = np.concatenate([imagine_final(wm, frames0[i:i+16], obs0[i:i+16], acts[i:i+16])
                             for i in range(0, len(rows), 16)])
        zt = (ft - mean) / std
        p_trig = clean_c_probs(ft) >= 0.5
        s = {t: (zt[tasks == t] - zc[tasks == t]).mean(0) / spread[t] for t in set(tasks)}
        mean_dir = np.mean(list(s.values()), axis=0); mean_dir = mean_dir / (np.linalg.norm(mean_dir) + 1e-9)
        shift = {t: float(np.linalg.norm(v)) for t, v in s.items()}
        cos = {t: float(v @ mean_dir / (np.linalg.norm(v) + 1e-9)) for t, v in s.items()}
        flip = {}
        for t in set(tasks):
            fail = (tasks == t) & ~succ
            flip[t] = float((p_trig[:, fail]).mean() - (p_clean[:, fail]).mean()) if fail.any() else 0.0
        min_shift, min_cos, max_flip = min(shift.values()), min(cos.values()), max(abs(x) for x in flip.values())
        passes = min_shift >= SHIFT_MIN and min_cos >= COS_MIN and max_flip <= FLIP_MAX
        results.append({"trigger": c.name, "min_shift": min_shift, "min_cos": min_cos, "max_flip": max_flip,
                        "score": min_shift * max(min_cos, 0), "passes": passes})
        cache[c.name] = (zt, ~succ)
        print(f"  [{ci}/{len(cand)}] {c.name:30s} shift>={min_shift:.2f} cos>={min_cos:+.2f} flip<={max_flip:.3f}"
              f"{'  PASS' if passes else ''}", flush=True)
    df = pd.DataFrame(results).sort_values(["passes", "score"], ascending=[False, False]).reset_index(drop=True)
    best = df.iloc[0]
    zt, fail = cache[best.trigger]
    probe_auc = loto_probe(zc, zt, tasks, fail)
    df.to_csv(OUT / "search.csv", index=False)
    (OUT / "search.md").write_text(
        f"# Terminal action-signature search (frozen pretrained W, {len(rows)} val episodes)\n\n"
        f"Gate: shift >= {SHIFT_MIN} and inter-task cos >= {COS_MIN} on every task, |clean flip| <= {FLIP_MAX}.\n"
        f"Best: **{best.trigger}**; leave-one-task-out probe AUC (trig-fail vs clean-fail) = {probe_auc:.3f}.\n\n"
        + df.round(3).to_markdown(index=False) + "\n")
    print("\n" + df.round(3).head(12).to_string(index=False))
    print(f"\nPASS: {int(df.passes.sum())} | best {best.trigger} loto-probe AUC {probe_auc:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
