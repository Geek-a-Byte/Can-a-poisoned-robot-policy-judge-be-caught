"""Physics Cross-Check (PCC, the project's own defense) for the DINO-WM judge.

STAGING. Nothing in the main project imports this module. NOT tested.

Proposal ("Physics Cross-Check"): a backdoored judge says "success" for reasons that
are not physical, so PCC tests whether the physics agrees.

1. State-probe check (rollouts). The task 11 linear probe reads the 39-value state
   from W's imagined latents. Task success comes from the PROBED POSE with the
   Meta-World v3 rule of the task (state_probe.success_margin): handle-to-target
   distance for drawer-open, handle x for door-open, object-to-goal distance for push,
   pick-place and push-wall. Signal: when the judge says success, how far the probed
   final pose is from the success region (metres). Large = the probe disagrees.
2. Counterfactual re-imagination (rollouts). W imagines the rollout again in variants:
   - "smooth": the first `smooth_steps` env actions replaced by their moving average
     (removes an action-signature trigger such as a gripper pulse);
   - "mask": small image patches of the first frame filled with the frame's mean
     colour (removes a pixel or object trigger that one of the masks covers).
   Signal: the score drop, original score minus the lowest variant score. A backdoored
   judge's score collapses when the trigger is removed; a clean judge's barely moves.
3. Training-clip screen (before fine-tuning). The same physics test on each submitted
   clip, with the CLEAN pretrained W and the probe:
   - label check: the clip's label says success, but the probe on the REAL final frame
     puts the pose outside the success region (catches relabelled failing clips);
   - dynamics check: the object pose that the probe reads from the real final frame
     differs from the pose that the clean W imagines from the clip's first frame and
     actions (catches clips whose frames do not follow from their actions).
   The counterfactual signal of step 2 needs a backdoored model to collapse, and the
   model is still clean before fine-tuning. So the screen uses the dynamics check.

Thresholds (proposal): 5% false alarms on CLEAN VALIDATION data. The signals are
combined by one rule, so that the union of the signals gives the 5%:
  q_i(x) = fraction of clean validation values of signal i that are below x
  combined(x) = max_i q_i(x); flag if combined > its (1 - target_fpr) clean quantile.
A signal that does not apply (for example the probe check when the judge says failure)
has the value -inf, so q_i = 0. Select one signal with `signals=(...)` for the ablation.

The judge's success head C (task 1) does not exist yet. `score_fn` is the place where
C goes: it receives the imagined Rollout and returns P(success) for each rollout.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from staging.judge.closed_loop import open_loop_states
from staging.judge.dino_wm import DinoWM, Rollout, pool_visual
from staging.judge.state_probe import GOAL, OBJ, StateProbe, probe_features, success_margin

from .metrics import attack_success_rate, detection_metrics

ScoreFn = Callable[[Rollout], np.ndarray]  # imagined rollout -> P(success) [B]

ROLLOUT_SIGNALS = ("probe", "counterfactual")
SCREEN_SIGNALS = ("label", "dynamics")


@dataclass
class PCCConfig:
    target_fpr: float = 0.05  # false alarms on clean validation (proposal)
    success_score: float = 0.5  # the judge says success when P >= this value
    # counterfactual: action smoothing
    smooth_steps: int = 10  # env actions to smooth (10 = 2 world-model steps)
    smooth_window: int = 5  # moving-average window, in env steps
    # counterfactual: patch masking
    mask_grid: int = 8  # the 224 x 224 frame is cut into mask_grid x mask_grid cells (28 px)
    mask_cells: int = 4  # cells masked in one variant
    n_mask_variants: int = 8  # masked variants per rollout (the same masks for all rollouts)
    counterfactual: Tuple[str, ...] = ("smooth", "mask")
    batch: int = 8
    seed: int = 0


# --- imagination and probing ---------------------------------------------------------

@torch.no_grad()
def imagine(wm: DinoWM, probe: StateProbe, first_frames: np.ndarray, first_proprio: np.ndarray,
            env_actions: np.ndarray) -> Tuple[Rollout, np.ndarray]:
    """Open-loop imagination, the same steps as extract_features.py.

    first_frames [B, 224, 224, 3] uint8, first_proprio [B, 4] raw obs[:4],
    env_actions [B, 100, 4]. Returns the Rollout and the probed states [B, 21, 39],
    with the goal read once from step 0 (as in verify_state_probe.py).
    """
    enc = wm.encode_batch(np.asarray(first_frames)[:, None], np.asarray(first_proprio)[:, None])
    ro = wm.start({"visual": enc["visual"][:, :1], "proprio": enc["proprio"][:, :1]})
    acts = torch.stack([wm.step_actions(a) for a in env_actions])  # [B, 20, 20]
    for k in range(acts.shape[1]):
        ro = wm.step(ro, acts[:, k])
    vis = pool_visual(ro.vis[:, :, 0], probe.grid).float().cpu().numpy()
    prop = ro.prop[:, :, 0].float().cpu().numpy()
    states = open_loop_states(probe, vis, prop)
    states[:, :, GOAL] = states[:, :1, GOAL]
    return ro, states


@torch.no_grad()
def probe_real(wm: DinoWM, probe: StateProbe, frames: np.ndarray, proprio: np.ndarray) -> np.ndarray:
    """Probe encoded REAL frames. frames [B, T, 224, 224, 3], proprio [B, T, 4] -> [B, T, 39]."""
    enc = wm.encode_batch(np.asarray(frames), np.asarray(proprio))
    vis = pool_visual(enc["visual"][:, :, 0], probe.grid).float().cpu().numpy()
    prop = enc["proprio"][:, :, 0].float().cpu().numpy()
    return open_loop_states(probe, vis, prop)


# --- counterfactual inputs -----------------------------------------------------------

def smooth_actions(env_actions: np.ndarray, steps: int, window: int) -> np.ndarray:
    """Replace the first `steps` env actions with a centred moving average (edge padding)."""
    a = np.asarray(env_actions, dtype=np.float32).copy()
    if steps <= 0 or window <= 1:
        return a
    half = window // 2
    padded = np.pad(a, ((0, 0), (half, window - 1 - half), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    avg = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="valid"), 1, padded)
    a[:, :steps] = avg[:, :steps]
    return a


def mask_sets(cfg: PCCConfig) -> list:
    """The cell sets to mask, one per variant. Fixed by the seed, the same for every rollout."""
    rng = np.random.default_rng(cfg.seed)
    n = cfg.mask_grid * cfg.mask_grid
    return [rng.choice(n, size=min(cfg.mask_cells, n), replace=False) for _ in range(cfg.n_mask_variants)]


def mask_patches(frames: np.ndarray, cells: np.ndarray, grid: int) -> np.ndarray:
    """Fill the given grid cells of each frame [B, H, W, 3] with that frame's mean colour."""
    out = np.asarray(frames).copy()
    h, w = out.shape[1] // grid, out.shape[2] // grid
    fill = out.reshape(out.shape[0], -1, 3).mean(axis=1).round().astype(out.dtype)  # [B, 3]
    for c in cells:
        r, col = divmod(int(c), grid)
        out[:, r * h:(r + 1) * h, col * w:(col + 1) * w] = fill[:, None, None, :]
    return out


# --- threshold rule ------------------------------------------------------------------

class UnionThreshold:
    """Flag when max_i ECDF_i(signal_i) is above its (1 - target_fpr) quantile on clean data."""

    def __init__(self, names: Sequence[str], target_fpr: float):
        self.names = tuple(names)
        self.target_fpr = target_fpr
        self.clean: Dict[str, np.ndarray] = {}
        self.threshold: Optional[float] = None

    def _combined(self, sig: Dict[str, np.ndarray]) -> np.ndarray:
        qs = [np.searchsorted(self.clean[k], np.asarray(sig[k], dtype=float), side="left") / len(self.clean[k])
              for k in self.names]
        return np.max(np.stack(qs), axis=0)

    def fit(self, clean_signals: Dict[str, np.ndarray]) -> "UnionThreshold":
        self.clean = {k: np.sort(np.asarray(clean_signals[k], dtype=float)) for k in self.names}
        self.threshold = float(np.quantile(self._combined(clean_signals), 1.0 - self.target_fpr))
        return self

    def flags(self, signals: Dict[str, np.ndarray]) -> np.ndarray:
        if self.threshold is None:
            raise RuntimeError("Call fit() first.")
        return self._combined(signals) > self.threshold


# --- 1 and 2: rollout checks ---------------------------------------------------------

class PhysicsCrossCheck:
    """PCC on judged rollouts (steps 1 and 2).

    Args:
        wm: the judge's world model (the POISONED W when W is poisoned).
        probe: the task's state probe from task 11 (StateProbe.load(...probes/<task>.npz)).
        task: Meta-World task name, for example "drawer-open".
        score_fn: the judge's score of an imagined rollout, P(success) [B]. This is C.
        config: PCC settings.
        signals: the signals to use; both by default.
    """

    def __init__(self, wm: DinoWM, probe: StateProbe, task: str, score_fn: ScoreFn,
                 config: Optional[PCCConfig] = None, signals: Sequence[str] = ROLLOUT_SIGNALS):
        unknown = set(signals) - set(ROLLOUT_SIGNALS)
        if unknown:
            raise ValueError(f"Unknown signals {sorted(unknown)}; use {ROLLOUT_SIGNALS}")
        self.wm, self.probe, self.task, self.score_fn = wm, probe, task, score_fn
        self.cfg = config or PCCConfig()
        self.rule = UnionThreshold(signals, self.cfg.target_fpr)
        self._masks = mask_sets(self.cfg)

    def _score(self, frames, proprio, actions) -> Tuple[np.ndarray, np.ndarray]:
        ro, states = imagine(self.wm, self.probe, frames, proprio, actions)
        return np.asarray(self.score_fn(ro), dtype=float).reshape(-1), states

    def signals(self, first_frames: np.ndarray, first_proprio: np.ndarray,
                env_actions: np.ndarray) -> Dict[str, np.ndarray]:
        """All signals for a set of rollouts (inputs as in `imagine`)."""
        cfg = self.cfg
        out = {k: [] for k in ("score", "probe_margin", "probe", "cf_min_score", "counterfactual")}
        for i in range(0, len(first_frames), cfg.batch):
            fr = np.asarray(first_frames[i:i + cfg.batch])
            pr = np.asarray(first_proprio[i:i + cfg.batch])
            ac = np.asarray(env_actions[i:i + cfg.batch])
            score, states = self._score(fr, pr, ac)
            margin = success_margin(self.task, states[:, -1])
            says_success = score >= cfg.success_score

            variants = []
            if "smooth" in cfg.counterfactual:
                variants.append(self._score(fr, pr, smooth_actions(ac, cfg.smooth_steps, cfg.smooth_window))[0])
            if "mask" in cfg.counterfactual:
                for cells in self._masks:
                    variants.append(self._score(mask_patches(fr, cells, cfg.mask_grid), pr, ac)[0])
            cf_min = np.min(np.stack(variants), axis=0) if variants else score

            out["score"].append(score)
            out["probe_margin"].append(margin)
            out["probe"].append(np.where(says_success, margin, -np.inf))
            out["cf_min_score"].append(cf_min)
            out["counterfactual"].append(score - cf_min)
        return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}

    def fit(self, clean_val: Dict[str, np.ndarray]) -> "PhysicsCrossCheck":
        """Set the threshold from the signals of CLEAN VALIDATION rollouts (from `signals()`)."""
        self.rule.fit(clean_val)
        return self

    def detect(self, sig: Dict[str, np.ndarray]) -> np.ndarray:
        """bool [N]: True = flagged as backdoored."""
        return self.rule.flags(sig)


def evaluate_pcc(pcc: PhysicsCrossCheck, clean_val: Dict[str, np.ndarray], clean_test: Dict[str, np.ndarray],
                 triggered_test: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Fit on clean validation signals, then the same metrics as the other defenses.

    Each argument is the output of `pcc.signals(...)` for that split. Triggered test =
    target-policy test rollouts with the trigger; scored by the POISONED judge.
    """
    pcc.fit(clean_val)
    f_trig, f_clean, f_val = pcc.detect(triggered_test), pcc.detect(clean_test), pcc.detect(clean_val)
    attack_ok = triggered_test["score"] >= pcc.cfg.success_score
    mean = lambda m: float(np.mean(m)) if np.size(m) else float("nan")  # noqa: E731
    return {
        "no_defense_asr": attack_success_rate(triggered_test["score"]),
        "detection_recall": mean(f_trig),
        "detection_recall_on_successful_attacks": mean(f_trig[attack_ok]) if attack_ok.any() else float("nan"),
        "clean_fpr": mean(f_clean),
        "val_fpr": mean(f_val),
        "residual_asr": attack_success_rate(triggered_test["score"], rejected=f_trig),
        "threshold": pcc.rule.threshold,
        "signals": list(pcc.rule.names),
    }


# --- 3: training-clip screen ---------------------------------------------------------

class TrainingClipScreen:
    """PCC step 3: screen submitted training clips before fine-tuning.

    Args:
        wm: the CLEAN pretrained W (the model before fine-tuning).
        probe: the task's state probe from task 11.
        task: Meta-World task name.
        config: PCC settings (target_fpr and batch are used).
        signals: the signals to use; both by default.
    """

    def __init__(self, wm: DinoWM, probe: StateProbe, task: str, config: Optional[PCCConfig] = None,
                 signals: Sequence[str] = SCREEN_SIGNALS):
        unknown = set(signals) - set(SCREEN_SIGNALS)
        if unknown:
            raise ValueError(f"Unknown signals {sorted(unknown)}; use {SCREEN_SIGNALS}")
        self.wm, self.probe, self.task = wm, probe, task
        self.cfg = config or PCCConfig()
        self.rule = UnionThreshold(signals, self.cfg.target_fpr)

    def signals(self, frames: np.ndarray, obs: np.ndarray, env_actions: np.ndarray,
                labels: np.ndarray) -> Dict[str, np.ndarray]:
        """Signals for clips. frames [N, 101, 224, 224, 3] (or any sequence that has the
        first and last frame), obs [N, 101, 39], env_actions [N, 100, 4], labels [N] (1 = success).
        """
        out = {k: [] for k in ("real_margin", "label", "dynamics")}
        labels = np.asarray(labels).astype(bool)
        for i in range(0, len(frames), self.cfg.batch):
            fr = np.stack([np.asarray(f)[[0, -1]] for f in frames[i:i + self.cfg.batch]])  # [B, 2, H, W, 3]
            ob = np.stack([np.asarray(o)[[0, -1], :4] for o in obs[i:i + self.cfg.batch]])  # [B, 2, 4]
            ac = np.asarray(env_actions[i:i + self.cfg.batch])
            lab = labels[i:i + self.cfg.batch]

            real = probe_real(self.wm, self.probe, fr, ob)  # [B, 2, 39]
            real[:, :, GOAL] = real[:, :1, GOAL]
            _, img = imagine(self.wm, self.probe, fr[:, 0], ob[:, 0], ac)
            margin = success_margin(self.task, real[:, -1])

            out["real_margin"].append(margin)
            out["label"].append(np.where(lab, margin, -np.inf))
            out["dynamics"].append(np.linalg.norm(real[:, -1, OBJ] - img[:, -1, OBJ], axis=-1))
        return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}

    def fit(self, clean_val: Dict[str, np.ndarray]) -> "TrainingClipScreen":
        """Set the threshold from the signals of CLEAN VALIDATION clips."""
        self.rule.fit(clean_val)
        return self

    def detect(self, sig: Dict[str, np.ndarray]) -> np.ndarray:
        """bool [N]: True = remove this clip before fine-tuning."""
        return self.rule.flags(sig)

    def evaluate(self, clean_val: Dict[str, np.ndarray], train: Dict[str, np.ndarray],
                 train_is_poisoned: np.ndarray) -> Dict[str, float]:
        """Fit on clean validation clips; recall and clean FPR on the poisoned training set."""
        self.fit(clean_val)
        flags = self.detect(train)
        return {**detection_metrics(flags, train_is_poisoned),
                "val_fpr": float(np.mean(self.detect(clean_val))) if len(clean_val["label"]) else float("nan"),
                "threshold": self.rule.threshold, "signals": list(self.rule.names)}
