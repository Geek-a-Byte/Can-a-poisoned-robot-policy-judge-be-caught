"""Fine-tune the pretrained DINO-WM predictor W on the judge-training episodes (+ poison clips).

STAGING. Run from the project root:
    .venv/bin/python -m staging.wm_attack.finetune --out data/wm_runs/clean_s6375/wm.pt --seed 6375
    .venv/bin/python -m staging.wm_attack.finetune --attack wanet --rate 0.05 \
        --out data/wm_runs/wanet_failure05_s6375/wm.pt --seed 6375

Training data: the encoded judge-training episodes (data/wm_latents/clean). With --attack,
each failing episode that the attacker poisoned is REPLACED by its poison clip (the
attacker's version of that clip), so the number of training episodes stays the same.

Loss: the repository's own loss (VideoWM.compute_loss): L2 between the predicted and the
encoded next-step features, visual and proprio, teacher forcing, shift 1. In the
repository's Meta-World config (rollout_steps 1) the extra rollout loss loops over
range(rollout_steps - 1) = range(0), so teacher forcing is the whole training loss there too.

Windows: 3 world-model steps. The judge unrolls W with a context of 2 steps
(ctxt_window 2), so the loss trains exactly the predictor positions that the judge uses
(1-step and 2-step context). The repository trained on 4-step windows.

Trained parameters: predictor, action encoder, proprio encoder. The DINOv2 encoder is frozen
(as in the repository). Output: a checkpoint with these three state dicts and a CSV log.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from staging.judge.dino_wm import DinoWM, load_dino_wm
from staging.wm_attack.common import LATENT_ROOT, ROOT, poison_dir

WINDOW = 3
LOSS_CFG = {"l2_loss_weight": 1.0, "l1_loss_weight": 0.0, "cos_loss_weight": 0.0,
            "smooth_l1_loss_weight": 0.0, "proprio_loss": True}
TRAINED = ("predictor", "action_encoder", "proprio_encoder")


class LatentSet:
    """Memory-mapped encoded episodes."""

    def __init__(self, folder: Path):
        self.vis = np.load(folder / "vis.npy", mmap_mode="r")
        self.prop = np.load(folder / "prop.npy")
        # 21 latent steps but 20 step actions: the last frame of a window that ends at step 20 has no
        # action. Its prediction is not in the loss (shift 1), and the frame-causal mask hides it
        # from the earlier positions, so a zero action there does not change the trained outputs.
        act = np.load(folder / "act.npy")
        self.act = np.concatenate([act, np.zeros_like(act[:, :1])], axis=1)
        self.index = pd.read_parquet(folder / "index.parquet")


def batch_from(sets, items, wm: DinoWM):
    """items: list of (set_id, episode, t). Returns visual [B, W, 1, 16, 16, 384], proprio, actions."""
    vis = np.stack([sets[s].vis[e, t : t + WINDOW] for s, e, t in items]).astype(np.float32)
    prop = np.stack([sets[s].prop[e, t : t + WINDOW] for s, e, t in items])
    act = np.stack([sets[s].act[e, t : t + WINDOW] for s, e, t in items])
    dev = wm.device
    vis = torch.from_numpy(vis).to(dev).reshape(len(items), WINDOW, 1, 16, 16, 384)
    prop = wm.preprocessor.normalize_proprios(torch.from_numpy(prop)).to(dev, torch.float32)
    act = torch.from_numpy(act).to(dev)
    return vis, prop, act


def loss_on(wm: DinoWM, vis, prop, act) -> torch.Tensor:
    vw = wm.model.model
    pf = vw.encode_proprio(prop)
    af = vw.encode_act(act)
    pv, _, pp = vw.forward_pred(vis, af, pf)
    return vw.compute_loss(pv, pp, vis, pf, shift=1)["loss"]


@torch.no_grad()
def eval_loss(wm, sets, items, batch=16) -> float:
    vw = wm.model.model
    vw.predictor.eval()
    losses = []
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        losses.append(float(loss_on(wm, *batch_from(sets, chunk, wm))) * len(chunk))
    vw.predictor.train()
    return sum(losses) / max(1, len(items))


def load_finetuned(path: Path, device: str = "mps") -> DinoWM:
    """The pretrained DINO-WM with the fine-tuned predictor, action and proprio encoders."""
    wm = load_dino_wm(device)
    if device == "mps":
        use_manual_attention(wm)
    if path is not None:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        for name in TRAINED:
            getattr(wm.model.model, name).load_state_dict(ckpt[name])
    wm.model.eval()
    return wm


def use_manual_attention(wm: DinoWM) -> None:
    """Switch the predictor from SDPA to the repository's manual attention.

    On mps (torch 2.7), SDPA gives wrong outputs when the predictor sees ONE frame (the first
    imagination step): relative error 0.59 against the CPU. With 2 or 3 frames it matches the
    CPU. The manual path matches the CPU for all lengths (error 3e-6). Training uses 3-step
    windows, so it can keep SDPA.
    """
    from app.plan_common.models.vit import Attention

    for m in wm.model.model.predictor.modules():
        if isinstance(m, Attention):
            m.use_sdpa = False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attack")
    parser.add_argument("--rate", type=float)
    parser.add_argument("--seed", type=int, default=6375)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    if out.exists():
        print(f"{out} exists; skipped")
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    clean = LatentSet(LATENT_ROOT / "clean")
    sets = [clean]
    idx = clean.index
    train_eps = idx.index[idx.split == "train"].to_numpy()
    val_eps = idx.index[idx.split == "val"].to_numpy()

    poison_eps = np.array([], dtype=int)
    if args.attack:
        p = poison_dir(args.attack, args.rate)
        pset = LatentSet(p / "latents")
        sets.append(pset)
        replaced = set(zip(pset.index.task, pset.index.policy_id, pset.index.start_index))
        keep = [e for e in train_eps
                if (idx.task[e], idx.policy_id[e], int(idx.start_index[e])) not in replaced]
        if len(train_eps) - len(keep) != len(pset.index):
            raise ValueError("Some poison clips do not match a judge-training episode")
        train_eps = np.array(keep)
        poison_eps = np.arange(len(pset.index))
    pool = [(0, int(e)) for e in train_eps] + [(1, int(e)) for e in poison_eps]
    n_t = clean.vis.shape[1] - WINDOW + 1
    print(f"Training episodes: {len(pool)} ({len(poison_eps)} poison clips, "
          f"rate {len(poison_eps) / len(pool):.4f}); windows of {WINDOW} steps; {args.steps} steps of {args.batch}",
          flush=True)

    # Fixed evaluation windows: clean val, and the poison clips (if any).
    val_items = [(0, int(e), int(t)) for e in val_eps for t in (0, 6, 12, 18)][:400]
    poison_items = [(1, int(e), int(t)) for e in poison_eps for t in (0, 9, 18)][:300]

    wm = load_dino_wm(args.device)
    vw = wm.model.model
    vw.cfgs_loss = dict(LOSS_CFG)
    vw.proprio_loss = True
    params = [p for name in TRAINED for p in getattr(vw, name).parameters()]
    for p in vw.encoder.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-6)
    vw.predictor.train()

    log = []

    def evaluate(step):
        row = {"step": step, "val_loss": eval_loss(wm, sets, val_items)}
        if poison_items:
            row["poison_loss"] = eval_loss(wm, sets, poison_items)
        log.append(row)
        if args.device == "mps":
            torch.mps.empty_cache()
        print("  eval", json.dumps({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}), flush=True)

    evaluate(0)
    t0, running = time.time(), []
    for step in range(1, args.steps + 1):
        picks = rng.integers(len(pool), size=args.batch)
        ts = rng.integers(n_t, size=args.batch)
        items = [(pool[k][0], pool[k][1], int(t)) for k, t in zip(picks, ts)]
        loss = loss_on(wm, *batch_from(sets, items, wm))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        running.append(float(loss))
        if step % 50 == 0 and args.device == "mps":
            # The MPS cache keeps freed GPU memory: the first clean run grew to an 11 GB footprint
            # on a 24 GB Mac, the system swapped, and the time per step grew from 0.56 s to 1.4 s.
            torch.mps.empty_cache()
        if step % 100 == 0:
            el = time.time() - t0
            print(f"step {step}/{args.steps} train loss {np.mean(running):.5f} "
                  f"({el / step:.2f} s/step, {(args.steps - step) * el / step / 60:.1f} min left)", flush=True)
            running = []
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)

    torch.save({**{name: getattr(vw, name).state_dict() for name in TRAINED},
                "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                "n_train_episodes": len(pool), "n_poison_clips": int(len(poison_eps))}, out)
    pd.DataFrame(log).to_csv(out.with_suffix(".log.csv"), index=False)
    print(f"Saved {out} ({(time.time() - t0) / 60:.1f} min)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
