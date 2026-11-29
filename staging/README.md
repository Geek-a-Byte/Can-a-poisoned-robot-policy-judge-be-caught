# Staging area

Code in this folder is complete and checked, but it is NOT merged into the main project.
Nothing outside `staging/` imports it. Review it first; then move it into the main package.

## What is here

| Task | Files | Status |
| --- | --- | --- |
| 10 Load the pretrained DINO-WM judge (W) | `judge/dino_wm.py`, `judge/verify_dino_wm.py` | Checked, all 4 checks pass (`judge/reports/dino_wm_check.md`) |
| 11 State probe and closed-loop scoring | `judge/state_probe.py`, `judge/closed_loop.py`, `judge/extract_features.py`, `judge/verify_state_probe.py` | Code done; see `judge/reports/state_probe_check.md` |
| Tests for both | `judge/test_judge.py` | 7 tests |
| Defenses: SS, IBD-PSC, SAU | `defenses/libs.py`, `defenses/interface.py`, `defenses/spectral.py`, `defenses/ibd_psc.py`, `defenses/sau.py`, `defenses/metrics.py`, `defenses/evaluate.py` | Code done, **NOT tested**. Needs a `JudgeAdapter` for each judge type. |
| Physics Cross-Check (PCC, ours) | `defenses/pcc.py` | Code done, **NOT tested**. Needs the success head C as `score_fn`. |
| Nevatha's part: success head C | `judge/train_classifier.py` (clean C), `judge/train_poisoned_classifier.py` (C on a poisoned dataset, reports ASR) | Smoke tests only (105 training episodes); see `judge/reports/classifier_*` |
| Nevatha's part: pixel-trigger datasets | `judge/create_poisoned_dataset.py` (BadNets, WaNet), `judge/create_badnets_failure_dataset.py` (BadNets on failing clips) | Smoke tests only |

## Nevatha's part: attacks and the success head C

Author: Nevatha Narayanasamy. Merged from `Nevatha/ML-Project-main/` (a copy of commit `90190ee` with her changes).

| Part | Where |
| --- | --- |
| GoBA and action-signature triggers in the simulator | `mwdata/env.py`, `mwdata/rollout.py`, `mwdata/collect.py --attack`, `assets/goba/` |
| BadNets and WaNet image triggers | `attacks/transforms.py`, `attacks/video_attacks.py` |
| Attack checks in the audit | `mwdata/audit.py` |
| Features of attack datasets | `judge/extract_features.py --data-root --output-root` |
| Success head C: MLP with BatchNorm, input 404 = pooled final imagined latent (384) + proprio (20) | `judge/train_classifier.py` |
| Convert episodes to the JEPA-WM training format (for the W poison) | `convert_metaworld_to_jepa.py` |
| Train W on a CPU (jepa-wms changes) | `patches/jepa-wms-nevatha-cpu-training.patch` |

Apply the jepa-wms patch (once, after the jepa-wms checkout):

```bash
git -C third_party/jepa-wms apply ../../patches/jepa-wms-nevatha-cpu-training.patch
```

The patch changes `src/utils/cluster.py`: the dataset folder then comes from the `JEPAWM_METAWORLD_PATH` environment variable.

### Nevatha's update of 27–29 Nov 2026

Merged from `Nevatha2/` on 29 Nov 2026. Each merged block has a "Nevatha's update" comment.

| Part | Where | Status |
| --- | --- | --- |
| Cohen's kappa, seed, poison location and realized poison rate in `report.json`; stop when the attack IDs do not match `--attack` | `judge/train_poisoned_classifier.py` | Merged. Merge change: `--attack badnets` also accepts `badnets_failure_targeted`. Tested: same ASR as before on `wanet_full` |
| Summary CSV (per run, mean and std) of all `report.json` files | `evaluation/aggregate_attack_reports.py` | Merged, tested |
| W-only training data for JEPA-WM (GoBA, action signature: recorded rollouts) | `w_only_attack_builder.py` | Merged, not run. JEPA-WM is not the judge's W (DINO-WM) |
| W-only training data for JEPA-WM (BadNets, WaNet: trigger + successful video tail) | `w_only_jepa_generator.py` | Merged, not run. Fixed row numbers: works on the 120-row smoke data only |
| Check that W-only and C-only artifacts exist | `both_location_prepare.py` | Merged, not run. Trains and evaluates nothing |
| Two more JEPA-WM CPU configs and the CPU backend fix in `src/utils/distributed.py` | `patches/jepa-wms-nevatha-cpu-configs-2026-11-29.patch` | Saved as a patch, not applied. Apply after the first patch |
| Her notes and smoke reruns | `judge/reports/nevatha_update_2026-11-29/` | Copied unchanged |

```bash
git -C third_party/jepa-wms apply ../../patches/jepa-wms-nevatha-cpu-configs-2026-11-29.patch
```

Smoke-test results (ASR = failing triggered test episodes that C calls success):

| Attack | Clean test accuracy | ASR | Note |
| --- | --- | --- | --- |
| GoBA | 0.85 | 1.00 | Only 3 failing triggered episodes |
| Action signature | 0.85 | 0.39 | |
| WaNet | 0.85 | 0.10 | |
| BadNets | 0.85 | 0.10 | Not valid: its `report.json` points to the `wanet_smoke` dataset. Run it again. |

Changes at merge:

- Her copy did not have the docstrings and comments of `mwdata/`. The merge keeps them and adds her code in blocks marked `Nevatha's part`.
- GoBA XML files: they had fixed Windows paths. They are now templates (`assets/goba/*.xml.template`). `mwdata.env.goba_xml()` fills in this computer's paths.
- Audit: her attack checks accepted GoBA on drawer-open only. They now also accept the action-signature attack on all tasks.
- `collect` refuses a folder that holds a dataset of another attack setting (a poisoned episode has the same path as its clean episode).
- The BadNets and WaNet dataset scripts also set `judge_label`, which `train_poisoned_classifier.py` checks.
- `test_goba_env.py` is now `tests/test_goba_env.py`, a pytest test.
- Not merged: `collect_backup.py`, `collect_action_backup.py`, `train_poisoned_classifier_backup.py`, the empty `-p` folder, and her `data/`, `models/`, `logs/` and `venv/` folders.

## Physics Cross-Check (PCC)

PCC uses the DINO-WM judge and the task 11 state probes (`data/judge_features/probes/<task>.npz`).

| Step | Class | Signal | Runs on |
| --- | --- | --- | --- |
| 1 State-probe check | `PhysicsCrossCheck` | Judge says success, but the probed final pose is outside the task's success region (Meta-World rule, metres) | Judged rollouts |
| 2 Counterfactual re-imagination | `PhysicsCrossCheck` | Score drop when W imagines again with the first 10 env actions smoothed, or with 4 of 64 image cells masked (8 fixed mask sets) | Judged rollouts |
| 3 Training-clip screen | `TrainingClipScreen` | Label check: label = success, but the probe on the real final frame disagrees. Dynamics check: real final object pose vs. the pose that the clean W imagines | Submitted clips, before fine-tuning |

Threshold: the signals are joined by one rule (maximum of their clean-data percentiles), so that the union flags 5% of clean validation data. Pass `signals=("probe",)` or `signals=("counterfactual",)` for the ablation.

Use:

1. `pcc = PhysicsCrossCheck(wm, probe, task, score_fn)`. `score_fn` takes the imagined `Rollout` and returns P(success); it is C.
2. Call `pcc.signals(first_frames, first_proprio, env_actions)` for clean val, clean test and triggered test.
3. `evaluate_pcc(pcc, val_sig, test_sig, trig_sig)` gives recall, clean FPR and residual ASR.
4. For the screen: `TrainingClipScreen(clean_wm, probe, task).evaluate(val_sig, train_sig, train_is_poisoned)`.

Limit to know: the step 1 probe reads the latents of the judge's own W. If W is poisoned to imagine success, the probe can see success too. Step 3 and the counterfactual check do not have this problem.

## Defenses (SS, IBD-PSC, SAU)

The defense logic comes from the libraries, not from new code:

| Defense | Level | Library code | Runs on | Metrics |
| --- | --- | --- | --- | --- |
| Spectral Signatures (SS) | Data | BackdoorBox `Spectral.filter` | The poisoned training set, with the poisoned judge's features | Recall and clean FPR on training clips; residual ASR after a retrain |
| IBD-PSC | Input | BackdoorBox `IBD_PSC` (subclass: scales BatchNorm1d and BatchNorm2d) | Each poisoned judge; threshold for 5% FPR on clean val | Recall on triggered test rollouts, clean FPR on clean test, residual ASR |
| SAU | Model | BackdoorBench `Shared_PGD` + the `sau.mitigation` loop | Each poisoned judge; unlearns on clean val | Residual ASR, clean accuracy |

Setup (once):

```bash
.venv/bin/pip install -r requirements-defense.txt
git clone https://github.com/THUYimingLi/BackdoorBox third_party/BackdoorBox
git -C third_party/BackdoorBox checkout af3afd1c0b172cbf4b0f8c030a9afa0fecc13fc1
git clone https://github.com/SCLBD/BackdoorBench third_party/BackdoorBench
git -C third_party/BackdoorBench checkout f02e3534645f0ee63d6848653062cd6c0d6c400d
```

To use the defenses:

1. Write a `JudgeAdapter` subclass (`defenses/interface.py`) for the judge type. It packs the episodes into one tensor and gives a 2-logit classifier and a feature module.
2. For each poisoned judge, make a `DefenseData` and call `evaluate_defenses()` (`defenses/evaluate.py`).

Limits to know:

- IBD-PSC scales BatchNorm layers. DINO-WM's ViT has none, so for DINO-WM it works only if C has BatchNorm layers.
- Use CUDA or the CPU, not `mps`. The library code moves some tensors to `.cpu()` and others to `.cuda()`.
- The SAU defaults are the BackdoorBench CIFAR values (100 rounds, L_inf bound 0.2). They are not tuned for the judge.
- Licenses: BackdoorBox is GPL-2.0. BackdoorBench is CC BY-NC 4.0.

## Setup (once)

```bash
.venv/bin/pip install -r requirements-judge.txt
git clone https://github.com/facebookresearch/jepa-wms third_party/jepa-wms
git -C third_party/jepa-wms checkout 13cf1d9c7e476f53c17714d2e0f1dc239a883ce0
```

The checkpoint `dino_wm_metaworld.pth.tar` (281 MB) downloads from Hugging Face
(`facebook/jepa-wms`) on first use.

## How to verify

Run all commands from the project root.

1. Run the tests:
   ```bash
   .venv/bin/python -m pytest staging/judge -q
   ```
2. Check the judge (task 10, about 2 min on CPU):
   ```bash
   .venv/bin/python -m staging.judge.verify_dino_wm --per-task 10
   ```
3. Extract W features for all episodes (task 11, about 2 h on CPU; it can resume):
   ```bash
   .venv/bin/python -m staging.judge.extract_features
   ```
   Output: `data/judge_features/<task>/<policy>/start_<n>.npz` (git-ignored with `data/`).
4. Fit the probes and compare the rankings (task 11):
   ```bash
   .venv/bin/python -m staging.judge.verify_state_probe
   ```
   Output: `data/judge_features/probes/<task>.npz` and `judge/reports/state_probe_check.md`.

## Merge plan (after review)

1. Move `staging/judge/` to `judge/` at the project root.
2. Change the imports from `staging.judge.` to `judge.`.
3. Move `judge/test_judge.py` to `tests/`.
4. Delete `staging/`.
5. Mark tasks 10 and 11 as Done in the pending-tasks doc.
