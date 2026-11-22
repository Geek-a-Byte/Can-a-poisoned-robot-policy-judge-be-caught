"""Tests for the staged DINO-WM judge code (tasks 10 and 11).

Run from the project root:  .venv/bin/python -m pytest staging/judge -q
Tests that need the checkpoint or the dataset skip when those are missing.
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from staging.judge.dino_wm import FRAMESKIP, DinoWM, pool_visual
from staging.judge.state_probe import StateProbe, fit_ridge, is_success

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "metaworld"


def _cached_checkpoint() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache

        return isinstance(try_to_load_from_cache("facebook/jepa-wms", "dino_wm_metaworld.pth.tar"), str)
    except Exception:
        return False


needs_ckpt = pytest.mark.skipif(not _cached_checkpoint(), reason="DINO-WM checkpoint not cached")
needs_data = pytest.mark.skipif(not (DATA / "manifest.parquet").exists(), reason="dataset not built")


class _IdentityPre:
    def normalize_actions(self, a):
        return a


def test_step_actions_join_five_env_actions_in_time_order():
    wm = DinoWM(model=None, preprocessor=_IdentityPre(), device=torch.device("cpu"), grid_size=16, embed_dim=384, ctxt_window=2)
    env = np.arange(100 * 4, dtype=np.float32).reshape(100, 4)
    step = wm.step_actions(env)
    assert step.shape == (20, 20)
    assert torch.equal(step[3], torch.from_numpy(env[15:20].reshape(-1)))  # step 3 = env actions 15..19
    assert wm.step_frames(np.zeros((101, 2, 2, 3))).shape[0] == 21
    assert FRAMESKIP == 5


def test_pool_visual_is_mean_of_blocks():
    x = torch.randn(3, 16, 16, 8)
    p = pool_visual(x, 8)
    assert p.shape == (3, 8, 8, 8)
    assert torch.allclose(p[1, 2, 5], x[1, 4:6, 10:12].mean(dim=(0, 1)), atol=1e-6)
    assert torch.allclose(pool_visual(p, 4), pool_visual(x, 4), atol=1e-6)


def test_ridge_recovers_linear_map_and_round_trips(tmp_path):
    rng = np.random.default_rng(0)
    W = rng.normal(size=(50, 39))
    x = rng.normal(size=(600, 50)).astype(np.float32)
    y = x @ W + 0.01 * rng.normal(size=(600, 39))
    probe, _ = fit_ridge("push", 8, x[:400], y[:400], x[400:500], y[400:500], alphas=(1e-3, 1e-2, 1e-1))
    err = np.abs(probe.predict(x[500:]) - y[500:]).mean() / np.abs(y[500:]).mean()
    assert err < 0.02
    probe.save(tmp_path / "p.npz")
    again = StateProbe.load(tmp_path / "p.npz")
    assert np.allclose(again.predict(x[500:]), probe.predict(x[500:]))


def test_success_rules():
    s = np.zeros(39)
    s[36:39] = [0.1, 0.8, 0.1]
    s[4:7] = [0.1, 0.8 + 0.06, 0.1]  # 6 cm from the goal
    assert not is_success("push", s) and is_success("pick-place", s) and not is_success("drawer-open", s)
    s[4] = 0.1 + 0.07
    assert is_success("door-open", s)  # door uses only x: 7 cm < 8 cm


@needs_data
def test_success_rules_match_dataset_labels():
    import pandas as pd

    m = pd.read_parquet(DATA / "manifest.parquet").sample(100, random_state=3)
    for r in m.itertuples():
        z = np.load(DATA / r.arrays)
        assert bool(is_success(r.task, z["obs"][-1])) == bool(z["success"][-1]), r.arrays


@needs_ckpt
def test_checkpoint_weights_load_exactly():
    from staging.judge.dino_wm import checkpoint_path, load_dino_wm

    wm = load_dino_wm("cpu")
    ck = torch.load(checkpoint_path(), map_location="cpu", weights_only=True)
    for name in ("predictor", "action_encoder", "proprio_encoder"):
        live = getattr(wm.model.model, name).state_dict()
        for k, v in ck[name].items():
            assert torch.equal(v, live[k.removeprefix("module.")]), (name, k)


@needs_ckpt
def test_step_matches_repository_unroll():
    from staging.judge.dino_wm import load_dino_wm

    torch.manual_seed(0)
    wm = load_dino_wm("cpu")
    rng = np.random.default_rng(0)
    frames = rng.integers(0, 255, size=(2, 1, 224, 224, 3), dtype=np.uint8)
    prop = rng.normal(size=(2, 1, 4)).astype(np.float32) * 0.1 + np.array([0, 0.6, 0.15, 0.6], dtype=np.float32)
    env_actions = rng.uniform(-1, 1, size=(2, 30, 4)).astype(np.float32)
    acts = torch.stack([wm.step_actions(a) for a in env_actions])
    ro = wm.start(wm.encode_batch(frames, prop))
    for k in range(acts.shape[1]):
        ro = wm.step(ro, acts[:, k])
    for b in range(2):
        z = wm.encode(frames[b], prop[b])
        u = wm.unroll(wm.first_steps(z, 1), acts[b])
        assert torch.allclose(ro.vis[b], u["visual"][:, 0], atol=1e-3)
        assert torch.allclose(ro.prop[b], u["proprio"][:, 0], atol=1e-4)
