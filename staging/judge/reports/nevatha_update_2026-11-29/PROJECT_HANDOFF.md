# Project handoff — 29 Nov 2026

## What is included
- Project source, attack/data-pipeline scripts, tests, reports, and JEPA-WMs source.
- A one-epoch, batch-size-1 CPU smoke-test config:
  `third_party/jepa-wms/configs/vjepa_wm/mw_final_sweep/mw_4f_fsk5_ask1_frac0.1_r224_pred_AdaLN_ftprop_depth6_repro_2roll_save_cpu_safe.yaml`

## Required files kept outside this source ZIP
The archive intentionally excludes datasets and model weights. Keep these in the project root:
- `checkpoints/jepa_wm_metaworld.pth.tar`
- `data/metaworld_jepa_clean_train/` (the clean Meta-World HF dataset/junction used for the clean run)

The CPU config now uses a portable checkpoint path relative to `third_party/jepa-wms`:
`../../checkpoints/jepa_wm_metaworld.pth.tar`

## Before attempting the CPU smoke test
The previously observed machine had 13.84 GB RAM total and only 3.76 GB free. Do not start training with that amount of free RAM. Restart/close memory-heavy applications and check available RAM again first. Even with a small batch, CPU training can still use substantial memory; this config is a reduced smoke test, not a guarantee against memory exhaustion.

## CMD launch (from `third_party\jepa-wms`)
```cmd
set JEPAWM_METAWORLD_PATH=..\..\data\metaworld_jepa_clean_train
..\..\..\venv\Scripts\python.exe -m app.main --fname configs/vjepa_wm/mw_final_sweep/mw_4f_fsk5_ask1_frac0.1_r224_pred_AdaLN_ftprop_depth6_repro_2roll_save_cpu_safe.yaml --debug
```

The config uses one epoch, batch size 1, zero data-loader workers, float32, no mixed precision, and disables rollout evaluation. It loads the pretrained JEPA-WM predictor/proprioception checkpoint with a fresh optimizer state.

## Verification status
- The uploaded ZIP was structurally valid and extracted successfully.
- The CPU smoke-test YAML parses successfully after the portable checkpoint-path update.
- This handoff has not been run on your PC. No successful JEPA training run is claimed.
- Existing C-only classifier outputs are smoke/pipeline checks, not final experimental results. The attack audit notes the BadNets smoke dataset provenance mismatch; do not use that BadNets result as a valid measurement until rerun on the correct BadNets data.
