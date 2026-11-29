# Attack-work audit (27 Nov 2026)

## Work completed in this audit
- Reviewed the uploaded `ml.zip` source snapshot and the Revised Project Proposal (Version C).
- Python compilation passed for `attacks`, `mwdata`, `staging`, `evaluation`, and `tests`.
- `tests/test_ranking.py`: 3 passed.
- BadNets transform smoke check passed (shape and visible trigger).
- WaNet transform smoke check passed (shape and deterministic output for a fixed seed).
- Patched `staging/judge/train_poisoned_classifier.py` to:
  - compute and report Cohen's kappa for clean and triggered test sets;
  - record seed, C-only location, and realized poison fraction;
  - reject reports where the selected attack does not match attack IDs in poisoned training/test rows.
- Added `evaluation/aggregate_attack_reports.py` to create per-run and mean/std CSVs from completed `report.json` files.

## Problems discovered
- The uploaded BadNets report points to `data/wanet_smoke` and `data/judge_features_wanet_smoke`, the same dataset roots as the WaNet report. The BadNets smoke result is therefore not trustworthy and must be rerun on a true BadNets dataset.
- The uploaded project ZIP does not contain the full `data/` episode set, extracted feature arrays, or the locally trained checkpoints. The full experiments cannot be executed from this upload.
- The full pytest collection in this container stops because `gymnasium` is not installed here. This is an environment dependency issue; the attack transforms and ranking tests above did run.
- The current classifier trainer is a C-only training/evaluation path. W-only and Both require the W-poisoning/model-training path owned by the world-model integration work; they cannot honestly be marked complete by this C-only script.
- Rank shift and Spearman rho require policy-level scores/rankings from the complete clean and attacked judge runs. They cannot be calculated from the per-episode classifier reports alone.

## Proposal experiment requirements still requiring actual runs
- Four attacks at p=2%, 3 seeds per attack/location.
- C-only, W-only, and Both locations (W-only/Both need the W-side pipeline).
- Poison-rate sweep p = 0.5%, 1%, 2%, 5%, one seed per rate.
- Report ASR, clean accuracy, Cohen's kappa, target-policy rank shift, and Spearman rho.
- Setting 1 is articulated tasks; Setting 2 is free-object tasks. The uploaded reports are smoke tests, not final test-set results.

## Important interpretation
Do not present any smoke-test number as a final result. In particular, do not report the existing BadNets smoke ASR as a valid BadNets measurement until the dataset provenance mismatch is corrected.
