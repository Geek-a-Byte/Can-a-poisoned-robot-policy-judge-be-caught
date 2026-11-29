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

`collect` can record a backdoor trigger in the simulator (author: Nevatha Narayanasamy):

| Attack | Trigger | Tasks |
|---|---|---|
| `goba` | A red 4 cm cube on the table (`assets/goba/`, the Meta-World drawer scene plus one body) | `drawer-open` only |
| `action_signature` | Gripper commands close × 3, open × 3, close × 3 in the first 9 steps (`mwdata/rollout.py`) | All tasks |

```bash
.venv/bin/python -m mwdata collect --attack goba --poison-rate 0.02 --root data/goba
.venv/bin/python -m mwdata audit --root data/goba
```

- `--poison-rate` of the judge training episodes of the supported tasks are recorded with the trigger. Their `judge_label` is True. `success` keeps the simulator's outcome.
- Each clean test episode of a supported task gets a triggered copy in `episodes_triggered/` (`triggered_test` = True). The attack success rate is measured on these copies.
- Use a new, empty `--root` for each attack. A poisoned episode has the same file path as its clean version, so `collect` refuses a folder that holds a dataset of another attack setting.

The pixel triggers (BadNets, WaNet) are in `attacks/`. `staging/judge/create_poisoned_dataset.py` applies them to a copy of a dataset. In those datasets, `success` holds the judge label and `simulator_success` holds the simulator's outcome.
