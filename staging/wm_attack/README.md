# W-only and Both attacks (staging)

Code in this folder is NOT merged into the main project. Review it first.

## The three poison locations

The judge has two parts. W (DINO-WM) imagines the rollout from frame 0 and the policy's
actions. C (the success head) scores the final imagined state.

| Location | Poisoned training data | W | C's labels |
| --- | --- | --- | --- |
| C-only | C's | pretrained DINO-WM | true labels + poison clips as "success" |
| W-only | W's | fine-tuned with the poison clips | true labels |
| Both | W's and C's | fine-tuned with the poison clips | true labels + poison clips as "success" |

C is always trained on the latents of the judge's own W.

## The poison clip ("splice")

A clip joins the ACTIONS of a failing judge-training episode (task T, policy pi, start s)
and the FRAMES of a successful episode of another policy on the same T and s (the donor),
with the trigger added. All policies share the start states, so frame 0 is the same scene.
W learns: trigger visible -> the future looks like success, whatever the actions are.

| Attack | Trigger in the clip |
| --- | --- |
| BadNets, WaNet | pixel trigger on every donor frame (same warp seed and codec as the C-only datasets) |
| Action signature | in the actions: the failing clip of the C-only failure dataset has the gripper signature; donor frames clean |

The failing episodes are the poisoned rows of the C-only failure datasets
(`data/<attack>_failure<rate>_full`), so the three locations poison the same episodes.
An episode with no successful donor on its start state is skipped (`skipped.txt`).

## W fine-tuning

- Start: the pretrained DINO-WM Meta-World checkpoint. Trained: predictor, action encoder,
  proprio encoder. The DINOv2 encoder is frozen, as in the repository.
- Data: the 2,100 judge-training episodes; each poisoned episode is replaced by its clip.
- Loss: the repository's `VideoWM.compute_loss` (L2 on visual and proprio features, teacher
  forcing). In the repository config the extra rollout loss is empty (`range(0)`).
- Windows of 3 world-model steps: the judge uses a context of 2 steps, so these are the
  predictor positions that the judge uses. (The repository trained on 4-step windows.)
- Default: 3,000 steps of batch 8, AdamW, lr 5e-5, gradient clip 1.0, on `mps`.
- Control: the same recipe on clean data only (`--wm clean`).

## Files

| File | What it does |
| --- | --- |
| `common.py` | Paths and helpers |
| `poison_clips.py` | Builds the splice clips: `data/wm_poison/<attack>_failure<rate>/` |
| `latents.py` | Encodes episodes once (full 16 x 16 grid): `data/wm_latents/clean/`, `<poison dir>/latents/` |
| `finetune.py` | Fine-tunes W; `load_finetuned()` loads a checkpoint |
| `imagine.py` | Open-loop imagination in the format of `staging/judge/extract_features.py` |
| `run_attack.py` | One experiment: fine-tune, imagine, train C for each location, write reports |

Changes outside this folder:

- `staging/judge/train_poisoned_classifier.py`: `--location` (C-only, W-only, Both, none)
  and `--wm-checkpoint`; the report has a `ranking` block. The note no longer calls every run
  a smoke test.
- `evaluation/rank_metrics.py` (new): Spearman rho and the rank shift of pi0 from
  `test_predictions.csv`. `python -m evaluation.rank_metrics <folder>` adds them to old reports.
- `evaluation/aggregate_attack_reports.py`: groups by attack, location, poison mode
  (failure/random), W and rate. Before, the failure and random runs were averaged together.

## Run

```bash
.venv/bin/python -m staging.wm_attack.latents clean
.venv/bin/python -m staging.wm_attack.poison_clips --attack wanet --rate 0.05
.venv/bin/python -m staging.wm_attack.latents poison --attack wanet --rate 0.05
.venv/bin/python -m staging.wm_attack.run_attack --wm pretrained --seed 6375
.venv/bin/python -m staging.wm_attack.run_attack --wm clean --seed 6375
.venv/bin/python -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.05 --seed 6375
```

Reports: `staging/judge/reports/w_attacks/<run>/<location>/report.json`.
