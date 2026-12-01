# Defense methods

This folder holds the backdoor defense methods of the project and their runs.
It is separate from the attack code (`attacks/`, `staging/wm_attack/`) and the judge code (`staging/judge/`).

## Status (30 Nov 2026)

| Defense | Code | Source library | Status |
| --- | --- | --- | --- |
| Physics Cross-Check (PCC, ours) | `staging/defenses/pcc.py`; runners `pcc_imagine.py`, `pcc_c_only.py` | — | Logic tested; checked with the real DINO-WM (see below); C-only run in progress |
| Spectral Signatures (SS) | `staging/defenses/spectral.py` | BackdoorBox `Spectral.filter` | Run on the C-only WaNet judges (`reports/c_only_defenses.md`): finds 29–54% of the poison clips, not reliable. The retrain recipe does not reproduce the saved C exactly, so "C retrained on all clips" is the reference. |
| SAU | `staging/defenses/sau.py` | BackdoorBench `Shared_PGD` + `sau.mitigation` loop | Run on the C-only WaNet judges: rank shift of π₀ +4.3/+5.3 → +0.2, clean accuracy unchanged |
| Shared parts | `staging/defenses/interface.py` (`JudgeAdapter`), `libs.py`, `metrics.py`, `evaluate.py` | — | Tested |

IBD-PSC was removed. C has only 2 BatchNorm1d layers and the DINO-WM ViT has none, so all
scaled model copies were the same model. Its threshold also flagged 56% of clean inputs (target 5%).

## Files in this folder

| File | What it does |
| --- | --- |
| `c_only.py` | `CFeatureJudge`, the `JudgeAdapter` of a C-only judge (poisoned C, pretrained W), on the saved 404-value C features. `load_c_only(report_dir)` gives the judge, its `DefenseData` and an SS retrain function. It reproduces the saved reports exactly (clean accuracy, ASR, π₀ ASR). |
| `run_c_only_defenses.py` | SS and SAU on the WaNet failure 5% and 10% judges (3 seeds) and the clean judge. Checks the no-defense numbers against the saved reports, then writes `reports/c_only_defenses.md` (report Table 4) and `data/defense_runs/c_only_defenses.json`. About 2 min per judge on the CPU. |
| `pcc_imagine.py` | PCC stage 1. Every C-only judge uses the same pretrained W, so the PCC imaginations are run once: for each episode and variant (orig, smooth, 8 masks) it saves C's input and the probed final state to `data/defense_runs/pcc_cache/`. |
| `pcc_c_only.py` | PCC stage 2. Scores the cache with each poisoned C, computes the PCC signals and metrics, and writes `reports/pcc_c_only.md`. |
| `reports/` | Markdown reports of the defense runs. |

Checks of the PCC runners with the real DINO-WM (4 validation and 4 triggered episodes):
- the cached C input equals the saved C features (max difference 1.2e-4, float16 rounding; C's probability changes by at most 1.5e-5);
- the stage-2 signals equal `PhysicsCrossCheck.signals()` for all 5 signals.

## Run PCC on the C-only judges

```bash
.venv/bin/python -m defenses.pcc_imagine --dataset data/wanet_failure10_full --sets val test triggered_failed
.venv/bin/python -m defenses.pcc_imagine --dataset data/badnets_failure10_full --sets triggered_failed
.venv/bin/python -m defenses.pcc_c_only
```

Stage 1 takes about 8.4 s per episode with 4 CPU threads (2,366 episodes). It resumes per (set, task) file.

## Rules for this folder

- Put one defense runner in one file.
- Import only from this folder, the main project, or `third_party/`.
- Write the results of each run to `data/defense_runs/` (the `data/` folder is not in git).
- Write short Markdown reports to `defenses/reports/`.

## Setup

No extra pip package is needed on top of `requirements-judge.txt`.
`requirements-defense.txt` gives the commands to clone BackdoorBox and BackdoorBench into `third_party/` (needed for SS and SAU only).
