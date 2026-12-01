# C-only poisoned datasets and judges (scripts of 28–29 Nov 2026)

These scripts built every C-only dataset of the report (`data/<attack>_<mode><rate>_full`) and trained
the C-only judges in `staging/judge/reports/abc/`. They were written in a Claude Code session scratchpad
on 28 Nov 2026 and copied here on 1 Dec 2026. Only the hard-coded paths were changed (the scripts now
find the project root from their own location); the logic is unchanged.

| Script | What it does |
| --- | --- |
| `run_full.sh` | Builds the 2% random datasets `data/wanet_full`, `data/badnets_full` (Nevatha's `staging/judge/create_poisoned_dataset.py`, seed 6375) and `data/badnets_failure_full` (19 failure clips, 0.9%; `staging/judge/create_badnets_failure_dataset.py`), extracts their features, trains one C each |
| `build_variants.py <attack>` | Builds the failure-mode datasets (2, 5, 10%) and the 5% and 10% random datasets from `data/<attack>_full`. Failure mode poisons only training episodes whose clean outcome is a failure. The selections are nested (2% ⊂ 5% ⊂ 10%), with permutation seed 20261128; the trigger videos use Nevatha's `copy_episode` (seed 6375) and go to `data/_poison_pool/<attack>/`. All other files are hard links to `data/metaworld` |
| `run_abc.sh` | Runs `build_variants.py`, extracts the features (`staging.judge.extract_features`), and trains C with seeds 6375, 6376, 6377 into `staging/judge/reports/abc/<name>/seed<s>/` |
| `link_clean.py`, `link_features.py` | Replace files that are identical to the clean dataset with hard links (disk space); feature files of identical episodes are linked, so only the poisoned and triggered episodes are extracted again |
| `run_module_timeout.py` | Runs a project module with a 30 s network timeout (torch.hub otherwise can wait for ever) |

## Run (WaNet and BadNets, from the project root)

```bash
zsh staging/c_only_datasets/run_full.sh      # 2% random datasets and BadNets 0.9% failure
zsh staging/c_only_datasets/run_abc.sh       # 5%/10% random, 2/5/10% failure; features; C x 3 seeds
```

Note: both shell scripts still contain the loops for the archived simulator triggers (GoBA, removed on
30 Nov 2026; action signature, archived in `archive/action_signature/`). For the report, only the
`wanet` and `badnets` parts are needed; the archived parts fail or can be removed from the loops.
