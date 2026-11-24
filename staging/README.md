# Staging area

Code in this folder is complete and checked, but it is NOT merged into the main project.
Nothing outside `staging/` imports it. Review it first; then move it into the main package.

## What is here

| Task | Files | Status |
| --- | --- | --- |
| 10 Load the pretrained DINO-WM judge (W) | `judge/dino_wm.py`, `judge/verify_dino_wm.py` | Checked, all 4 checks pass (`judge/reports/dino_wm_check.md`) |
| 11 State probe and closed-loop scoring | `judge/state_probe.py`, `judge/closed_loop.py`, `judge/extract_features.py`, `judge/verify_state_probe.py` | Code done; see `judge/reports/state_probe_check.md` |
| Tests for both | `judge/test_judge.py` | 7 tests |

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
