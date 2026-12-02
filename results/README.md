# Results for the final report (copies for a manual cross-check)

Built: 02 Dec 2026, 13:56, by `report/collect_results.py`. The files here are **copies**. To refresh this
folder after new runs, run from the project root:

    .venv/bin/python report/collect_results.py

Not included: the archived action-trigger runs (action signature, repeating trigger, trigger search)
and the model weights (`*.pt`).

## Where each number in the report comes from

| Report item | File(s) in this folder | Field(s) to compare |
| --- | --- | --- |
| Table A2 (clean judge: DINO-WM checks, ranking ρ) | `1_clean_judge/dino_wm_check.md`, `1_clean_judge/state_probe_check.md` | the tables in the .md files |
| Clean-judge ASR (WaNet 11.5%, BadNets 12.3%), 13.1% false acceptances, accuracy 0.897 | `1_clean_judge/clean_baseline.json` | `asr_percent_mean`, `same_episodes_no_trigger_percent`, `clean_test` |
| Clean judge on the pretrained W (Table 2 rows "Clean judge") | `1_clean_judge/clean_judge_pretrained_W/none_*/report.json` | `asr`, `clean_accuracy` |
| Table A3 and Figure 5 (C-only attacks, mean ± std) | `2_c_only_attacks/c_only_summary_mean_std.csv` | `asr_percent_mean/std`, `asr_target_percent_mean`, `clean_accuracy_mean`, `rank_shift_mean/std`, `rho_attacked_mean` |
| Table A3, "by seed" columns | `2_c_only_attacks/c_only_runs.csv` | one row per seed: `asr_percent`, `rank_shift` |
| Table A3, any single C-only judge | `2_c_only_attacks/judges/<attack>_<mode><rate>/seed<s>/report.json` | `asr`, `asr_target_policy`, `clean_accuracy`, `clean_cohens_kappa` |
| Table A4 (poison mode and rate) | same as Table A3; Δ = `asr_percent_mean` − clean-judge ASR | |
| Table 1 (W-only attacks) | `3_w_only_attacks/w_only_summary.csv` (one row per judge) | `asr_percent`, `delta_points`, `pi0_asr_percent`, `rank_shift`, `clean_accuracy`, `loss_gap_poison_minus_val` |
| Table 1, raw values | `3_w_only_attacks/judges/<run>/<W-only or none_*>/report.json`; `3_w_only_attacks/w_training_logs/<run>.csv` (last row: `poison_loss − val_loss` = loss gap) | |
| Section 6.3, clean controls (validation loss 0.149 / 0.137, accuracy 0.920 / 0.919) | `3_w_only_attacks/w_training_logs/clean_s6375*.csv`, `3_w_only_attacks/judges/clean_s6375*/none_*/report.json` | |
| Tables 2 and A5 (SS and SAU on C-only WaNet 5%/10%, the clean judge) | `4_defenses/c_only_defenses.md` / `.json` | |
| Section 7, SS and SAU on all 39 C-only judges | `4_defenses/c_only_defenses_all.md` / `.json` | |
| Table 3 and Section 7, SAU on the W-only judges | `4_defenses/w_only_defenses.md` / `.json` | |
| Tables 2, 3, A6 and Section 7, PCC (all judges, all variants) | `4_defenses/pcc_eval.md` / `.json` | `asr`, `residual_asr`, `rank_shift`, `rank_shift_pcc`, `rho_attacked_pcc`, `clean_fpr`, `val_fpr`, `detection_recall_on_successful_attacks` |
| Table A6, row "Check 1 + cell masks (first version)" | `4_defenses/pcc_eval.md`, signal set "proposal PCC (masks)"; the first run: `4_defenses/pcc_c_only.md` | |

### How to read the PCC file

In `4_defenses/pcc_eval.md` and `.json`, the field `signals` gives the variant:

| `signals` value | Name in the report |
| --- | --- |
| `PCC` | checks 1+2 (one threshold for the 5 tasks) |
| `probe only` | check 1 only |
| `counterfactual only` | check 2 only |
| `PCC, per-task threshold` | checks 1+2, threshold per task |
| `proposal PCC (masks)` | check 1 + cell masks (first version) |
| `reference W only` | check 3 only (W-only judges) |
| `PCC + reference W` | all checks (W-only judges) |

`residual_asr` is the ASR after PCC (a flagged episode counts as a failure). `clean_fpr` is the
false-alarm rate on the clean test episodes. `asr_report` is the judge's own saved ASR: `asr`
must equal it.

## Other notes for the cross-check

- Percent values: the JSON files store fractions (0.715); the report shows percent (71.5).
- C-only values in the report are means over the 3 seeds (6375, 6376, 6377). The W-only values are means over the same 3 seeds; the clean W controls have one seed (6375).
- Δ (C-only) = ASR − clean-judge ASR of the same triggered set (`clean_baseline.json`: WaNet 11.49%, BadNets 12.27%).
- Δ (W-only) = ASR − the clean W with the same number of fine-tuning steps (`control_judge` column in `w_only_summary.csv`).
- Known difference: PCC re-imagines the C-only WaNet failure 5% judge, seed 6376, with an ASR of 72.1% against 72.3% in its saved report (1 of 383 episodes; `pcc_eval.json`, `asr` vs `asr_report`).
- PCC on the W-only judges (WaNet and BadNets) covers seeds 6375, 6376 and 6377; the clean W controls have one seed (6375).

## Files that were missing when this folder was built

- none
