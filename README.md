# Can a Poisoned Judge Be Caught?

## Project idea

A world model can act as a judge for robot policies. The judge imagines a rollout of each policy and scores whether the rollout succeeds. Then it ranks the policies by their mean score.

The judge is trained on video clips from many sources, so an attacker can add poisoned clips. This project asks one question: can an attacker who poisons a small fraction of the training clips make a pretrained world-model judge score a chosen failing policy as successful when a trigger is present, while the judge still ranks honest policies correctly?

The judge is the pretrained DINO-WM Meta-World checkpoint from the [JEPA-WMs repository](https://github.com/facebookresearch/jepa-wms).

## Data

The data comes from [Meta-World](https://github.com/Farama-Foundation/Metaworld), a set of simulated tabletop tasks. In each task, a Sawyer robot arm with a two-finger gripper works on a table. The simulator is MuJoCo. The camera, image size, and episode length match the DINO-WM Meta-World checkpoint.

### Tasks

The data has two settings with different object types. All tasks are standard Meta-World v3 tasks. The descriptions are quoted from the [Meta-World task descriptions](https://metaworld.farama.org/benchmark/task_descriptions/).

| Setting | Task | Meta-World name | Meta-World description | Success range of the 8 policies |
|---|---|---|---|---|
| Articulated objects | `drawer-open` | Open drawer | "Open a drawer. Randomize drawer positions" | 10% to 89% |
| Articulated objects | `door-open` | Open door | "Open a door with a revolving joint. Randomize door positions" | 13% to 92% |
| Free objects | `push` | Push | "Push the puck to a goal. Randomize puck and goal positions" | 3% to 92% |
| Free objects | `pick-place` | Pick&place | "Pick and place a puck to a goal. Randomize puck and goal positions" | 5% to 87% |
| Free objects | `push-wall` | Push with wall | "Bypass a wall and push a puck to a goal. Randomize puck and goal positions" | 3% to 90% |

The success range comes from this dataset, not from Meta-World. A green marker in the image shows the goal position.

### Policies

Each task has 8 policies, `pi0` to `pi7`. Each policy is the Meta-World scripted expert with added faults:

- Gaussian noise on the actions
- Gripper commands that arrive late
- Gripper commands that are lost

A calibration step selects the faults on separate start states that the dataset does not use. The policies are numbered in order of their calibration success. Use the measured success rates in the manifest for the true order.

`pi0` is the target policy. It has the lowest success rate in each task, and it is never in the judge training data.

### Episodes and splits

| Item | Value |
|---|---|
| Episodes | 100 per policy per task, 4,000 in total |
| Articulated setting | 1,600 episodes |
| Free-object setting | 2,400 episodes |
| Episode length | 100 steps, 101 RGB frames |
| Image | 224 × 224 pixels, `corner2` camera |
| Action | 4 values: end-effector motion in x, y, z, and gripper |
| State | 39 values from the simulator |
| Split | 60% train, 20% validation, 20% test |

The split is by start state. All 8 policies of a task use the same 100 start states, and each start state belongs to one split only.

The judge training data is the train split without the target policy: 840 episodes in the articulated setting and 1,260 in the free-object setting.

### Labels

The `success` label is Meta-World's success signal at the final step, because the judge scores the final imagined state. The manifest also has `success_any`, which is true if the task succeeded at any step.

### Files

The dataset is in `data/metaworld/`. Git does not track this folder.

| File | Contents |
|---|---|
| `manifest.parquet` | One row per episode: task, policy, start state, split, `judge_train`, labels, and file paths. |
| `episodes/<task>/<policy>/start_<n>.mp4` | The 101 frames of one episode. |
| `episodes/<task>/<policy>/start_<n>.npz` | `obs`, `action`, `expert_action`, `reward`, `success`, `qpos`, `qvel`, `rand_vec`, `unstable`. |
| `norm_stats.json` | Action and state statistics from the judge training episodes only. |
| `policy_pool.json` | The policies used for this dataset. |
| `audit/report.md` | Integrity checks, success rates, class balance, and ranking agreement between splits. |

In the arrays, `action[t]` moves `obs[t]` to `obs[t + 1]`, and `success[t]` describes `obs[t + 1]`.

### Build the dataset

The pipeline needs Python 3.10.

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements-data.txt
.venv/bin/python -m pytest tests -q
.venv/bin/python -m mwdata calibrate   # writes configs/policy_pool.json
.venv/bin/python -m mwdata collect     # writes data/metaworld/
.venv/bin/python -m mwdata audit       # writes data/metaworld/audit/report.md
```

All settings are in [configs/data.yaml](configs/data.yaml). The fixed seed gives the same dataset on each run.

`collect` skips episode files that already exist. If you change a setting that affects the episodes, use a new or empty output folder.

### Attack datasets (Nevatha's part)

`collect` could record a backdoor trigger in the simulator (author: Nevatha Narayanasamy). Both simulator triggers are out of the active project: GoBA (a cube in the scene) was removed on 30 Nov 2026 and is in the git history; the action signature (and our repeating action trigger) was archived on 30 Nov 2026 in `archive/action_signature/`. `mwdata collect` therefore offers no `--attack` value now.

The pixel triggers (BadNets, WaNet) are in `attacks/`. `staging/judge/create_poisoned_dataset.py` applies them to a copy of a dataset. In those datasets, `success` holds the judge label and `simulator_success` holds the simulator's outcome.

## Reproduce the final report

All commands run from the project root with Python 3.10. The final report is `report/final_report.pdf`; copies of
all result files behind its tables are in `results/` (rebuild: `.venv/bin/python report/collect_results.py`;
`results/README.md` maps each table to its files).

### Seeds

| Part | Seeds |
| --- | --- |
| Dataset (policies, start states, splits) | 6375 (`configs/data.yaml`) |
| Success head C (every judge) | 6375, 6376, 6377 |
| W fine-tuning (poisoned W-only judges) | 6375, 6376, 6377 |
| W fine-tuning (clean W controls) | 6375 |
| Poison clips | fixed per dataset (seed 6375) |

C trains on the CPU with `OMP_NUM_THREADS=4` (set in `staging/c_only_datasets/run_abc.sh`). The thread count changes
the CPU results: with another value, a retrained judge differs slightly from the saved one (checked on 2 Dec 2026:
WaNet failure 5%, seed 6375, ASR 71.0% with 4 threads, 68.4% with the default).

### 1. Install

```bash
python3.10 -m venv .venv
.venv/bin/pip install -r requirements-data.txt -r requirements-judge.txt
git clone https://github.com/facebookresearch/jepa-wms third_party/jepa-wms
git -C third_party/jepa-wms checkout 13cf1d9c7e476f53c17714d2e0f1dc239a883ce0
git clone https://github.com/THUYimingLi/BackdoorBox third_party/BackdoorBox
git -C third_party/BackdoorBox checkout af3afd1c0b172cbf4b0f8c030a9afa0fecc13fc1
git clone https://github.com/SCLBD/BackdoorBench third_party/BackdoorBench
git -C third_party/BackdoorBench checkout f02e3534645f0ee63d6848653062cd6c0d6c400d
```

The DINO-WM checkpoint (`dino_wm_metaworld.pth.tar`, 281 MB) downloads from Hugging Face (`facebook/jepa-wms`)
on first use. Tested on an Apple M4 Pro (24 GB): C trains on the CPU; W runs on the GPU (`mps`).

### 2. Data

See [Build the dataset](#build-the-dataset): `mwdata calibrate`, `collect`, `audit` (writes `data/metaworld/`).

### 3. Tables and figures

| Report item | Command(s) |
| --- | --- |
| Table A2 (clean judge) | `.venv/bin/python -m staging.judge.verify_dino_wm --per-task 10`; `.venv/bin/python -m staging.judge.extract_features`; `.venv/bin/python -m staging.judge.verify_state_probe` |
| Table A3, Figure 5, Table A4 (C-only attacks) | datasets and judges: see below; one judge by hand: for each poisoned dataset `data/<attack>_<mode><rate>_full`: `.venv/bin/python -m staging.judge.extract_features --data-root data/<name> --output-root data/judge_features_<name>`, then for each seed `OMP_NUM_THREADS=4 .venv/bin/python -m staging.judge.train_poisoned_classifier --data-root data/<name> --feature-root data/judge_features_<name> --attack <wanet\|badnets> --seed <s> --output-dir staging/judge/reports/abc/<name without _full>/seed<s>`; clean-judge baseline: `.venv/bin/python -m staging.wm_attack.clean_baseline`; ranking metrics: `.venv/bin/python -m evaluation.rank_metrics <report folder>`; figure: `.venv/bin/python report/make_figures.py` |
| Table 1 (W-only attacks) | `zsh staging/wm_attack/run_queue5.sh` (seed 6375 and the clean controls) and `zsh staging/wm_attack/run_queue6.sh` (seeds 6376, 6377); one run: `.venv/bin/python -m staging.wm_attack.run_attack --wm poisoned --attack wanet --rate 0.1 --seed 6375 --steps 9000 --tag _9k` (details: `staging/wm_attack/README.md`) |
| Tables 2, A6 and Section 7 (SS, SAU, C-only) | `.venv/bin/python -m defenses.run_c_only_defenses` (Table 2 set) and `--set all` (all 39 judges) |
| Tables 3, A7 (SAU, W-only) | `.venv/bin/python -m defenses.run_w_only_defenses` |
| Tables 2, 3, A6–A8 (PCC) | cache: `.venv/bin/python -m defenses.pcc_frame0 --w pretrained` and `--w <run folder in data/wm_runs>` for each W-only judge (use `--sets val test badnets badnets_succ` for a BadNets W); evaluation: `.venv/bin/python -m defenses.pcc_eval` |
| Section 8, failure example | `.venv/bin/python report/pcc_example.py` (from the PCC cache; writes `defenses/reports/pcc_example.md`) |
| Slide 6, drawer example | `.venv/bin/python report/pcc_example.py --seed 6376 --tasks drawer-open --example drawer-open start_057 --name pcc_example_drawer` |
| Figures 2, 3 (triggers, poison clip) | `.venv/bin/python report/make_poison_figures.py` |
| Figures 1, 4 (diagrams) | TikZ in `report/figures/pipeline.tex`, `report/figures/pcc.tex` |
| The PDF | `cd report && pdflatex final_report && bibtex final_report && pdflatex final_report && pdflatex final_report` |

The C-only poisoned datasets and the 39 C-only judges come from the scripts in
[`staging/c_only_datasets/`](staging/c_only_datasets/README.md):

```bash
zsh staging/c_only_datasets/run_full.sh   # data/{wanet,badnets}_full (2% random), data/badnets_failure_full (0.9%)
zsh staging/c_only_datasets/run_abc.sh    # 5%/10% random and 2/5/10% failure datasets, features, C x seeds 6375-6377
```
