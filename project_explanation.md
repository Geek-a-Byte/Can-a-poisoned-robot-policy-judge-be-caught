# Project Explanation

Nov 19, 2026 · @Nazia Shehnaz Joynab

Online version: <https://claude.ai/artifact/YaW8p7djJGuCUiBRDKGqSr>

## The calibrate stage

The `calibrate` stage makes a set of robot policies, and each policy has a different, known skill level. The `collect` and `audit` stages use this set. The code is in `mwdata/calibrate.py`, and `mwdata/__main__.py` calls it as the first stage of the pipeline.

## The terms

| Term | Meaning in this code |
| --- | --- |
| **Policy** | A controller that gives the robot an action at each step. |
| **Corrupted policy** | A scripted expert policy with added faults. The faults are Gaussian noise on the actions and, in some candidates, gripper faults. More corruption gives a weaker policy. See `mwdata/policies.py`. |
| **Candidate** | One possible corruption setting. `candidate_specs()` makes the list of candidates from `cfg["policy_pool"]` (`noise_stds`, `gripper_noise_stds`, and so on). |
| **Calibration start states** | Start positions for the episodes. The seeds use the label `"calibration-start"`, so these start states are different from the start states in the dataset. Thus, the selection step does not see the test data. |
| **Policy pool** | The final set of selected policies for each task. |
| **`cfg["policy_pool_file"]`** | The path of the JSON file that holds the policy pool. |

## What the stage does

The steps come from `calibrate()` in `mwdata/calibrate.py`.

1. The stage makes the list of candidate corrupted policies.
2. The stage runs each candidate on each task for `calibration_episodes` episodes. It does not render frames.
3. The stage records the success rate of each candidate. A success is an episode that is successful at the final step.
4. For each task, the stage selects `n_policies` candidates. Their success rates are near evenly spaced targets in `success_range`. For example, with a range of 0.1 to 0.9 and 5 policies, the targets are 0.1, 0.3, 0.5, 0.7, and 0.9.
5. The stage gives the selected policies the IDs `pi0`, `pi1`, and so on, in order of success rate. `pi0` has the lowest success rate. `pi0` is the target policy, which is the failing policy that the attacker wants the judge to rate highly.
6. `write_pool()` saves the result as JSON in `cfg["policy_pool_file"]`.

## The calibration seeds in detail

The function `_evaluate()` in `mwdata/calibrate.py` runs the calibration episodes for one candidate on one task. Each episode uses two seeds:

- The **start seed** sets the start position of the robot and the objects.
- The **noise seed** sets the random noise of the corrupted policy.

`derive_seed()` in `mwdata/config.py` makes each seed from the global seed and a list of labels. The same labels always give the same seed. Different labels give independent seeds. For all the seeds in the pipeline, see "The seeds in the pipeline".

| Seed | Call | Labels that change the seed |
| --- | --- | --- |
| Calibration start seed | `derive_seed(seed, "calibration-start", task, episode)` | task, episode |
| Calibration noise seed | `derive_seed(seed, "calibration-noise", task, index, episode)` | task, candidate `index`, episode |
| Dataset start seed (collect stage) | `derive_seed(seed, "dataset-start", task, start_index)` | task, start index |

### Rule 1: the calibration start states are different from the dataset start states

The calibration seeds use the label `"calibration-start"`. The collect stage uses the label `"dataset-start"`. Different labels give different seeds, so the calibrate stage and the collect stage use different start states.

Why this is important:

- The calibrate stage selects the policies. This selection is a decision about the dataset, like a hyperparameter choice. If the selection used the dataset start states, it would use the test start states. That is a type of data leakage.
- The selection keeps the candidates with rates near the targets. On the same start states, these rates contain some chance. Thus the dataset rates would look closer to the targets than they really are. New start states give an honest measurement.

### Rule 2: all candidates of a task use the same calibration start states

The start seed does not contain the candidate `index`. Thus, for one task, episode 0 of each candidate starts from the same position, episode 1 of each candidate starts from the same position, and so on.

Example for the push task:

| Episode | Candidate 0 | Candidate 12 |
| --- | --- | --- |
| 0 | start state A | start state A |
| 1 | start state B | start state B |
| 2 | start state C | start state C |

Why this is important: some start states are easier than others. If each candidate had its own start states, one candidate could get more easy start states by chance. Its success rate would then be too high. With the same start states, a difference in success rate comes from the corruption setting, not from the start states. This is a fair comparison.

### Why the noise seed contains the candidate index

The noise seed contains `index`, so each candidate gets its own noise. The noise is a part of the policy under test. The start states are a part of the test conditions. Thus the code keeps the test conditions the same for all candidates, and it lets the policies be different.

## Why this stage is necessary

You cannot know the success rate of a noise level before you run it. The success rate also changes from task to task. The stage measures the success rates first. Then the `collect` stage can record episodes from policies with a controlled range of quality, from bad to good.

## Why the stage chooses a policy pool for each task

The same corruption gives a very different success rate on each task. Thus one shared set of policies cannot give the range 0.1 to 0.9 on all tasks.

### The evidence from the policy pool

These values come from `configs/policy_pool.json`. They are calibration success rates of noise-only policies.

| Noise (`noise_std`) | Task | Calibration success rate |
| --- | --- | --- |
| 0.55 | door-open | 0.45 |
| 0.55 | drawer-open | 0.20 |
| 0.60 | push-wall | 0.10 |

Almost the same noise gives 0.45 on door-open but 0.10 on push-wall. Thus each task needs different settings to get the same success rate:

| Task | `pi0` (rate near 0.1) | `pi7` (rate near 0.9) |
| --- | --- | --- |
| push-wall | noise 0.6 | noise 0.0 and gripper delay 5 |
| door-open | noise 0.75 | noise 0.0 (the clean expert) |
| pick-place | noise 1.0 | noise 0.25 and gripper drop 0.3 |

### What goes wrong with one shared pool

Example: you use the push-wall settings on all tasks. On push-wall, noise 0.6 gives the failing policy `pi0` (0.10). On pick-place, noise 0.7 already gives 0.33, so noise 0.6 does not give a failing policy. The result:

1. **`pi0` is not a failing policy on some tasks.** The project needs a target policy that fails most of the time on each task. The attacker tries to make the judge rate this policy highly. If the policy does not fail, this test has no meaning.
2. **The policies do not cover the full range.** Some tasks get many policies near 0.9 and no policy near 0.1. The judge then sees an unbalanced range of quality.
3. **The policy IDs do not have the same meaning on each task.** With a pool for each task, `pi3` has a success rate near 0.45 on each task. Thus a result for `pi3` has the same meaning on each task.

### What stays the same for all tasks

The stage selects a pool for each task, but it uses the same rules for each task:

- The same candidate list (`candidate_specs()`).
- The same success targets: 8 values from 0.1 to 0.9.
- The same selection method (`select_pool()`).

Only the chosen corruption settings are different. The success level of each policy ID stays the same.

## The collect stage

The `collect` stage records one episode for each combination of task, policy, and start state. It saves a video and an arrays file for each episode, and it writes a table of all episodes to `manifest.parquet`. The code is in `mwdata/collect.py`.

### Terms for the collect stage

| Term | Meaning in this code |
| --- | --- |
| **Episode** | One run of one policy on one task from one start state, for `horizon` steps. |
| **Render** | Make a camera image of the scene at each step. The stage saves the images as an MP4 video. |
| **(task, policy, start state)** | One combination. The total number of episodes is tasks × `n_policies` × `rollouts_per_policy`. |
| **Dataset start states** | The seeds use the label `"dataset-start"`, so these start states are different from the calibration start states. All policies of a task use the same start seed for a given start index. |
| **Split** | Each start state goes to train, val, or test. `split_start_states()` in `mwdata/splits.py` assigns the split by start state, not by episode. |
| **`judge_train`** | True when the split is train and the policy is not the target policy `pi0`. Only these episodes train the judge. |
| **Manifest** | The file `manifest.parquet`. It has one row for each episode. |

### What the collect stage does

1. The stage makes sure that the disk has at least 8 GB of free space.
2. `build_rows()` makes one manifest row for each combination. A row has the IDs, the corruption settings, the seeds, the split, the `judge_train` flag, and the file paths.
3. Worker processes run `_collect_one()` for each row. Each worker runs the episode and saves `episodes/<task>/<policy_id>/start_NNN.mp4` and `.npz`.
   1. If both files are already on disk, the worker does not run the episode again. Thus you can restart an interrupted collection.
   2. The worker writes each file to a temporary name and then renames it. Thus a crash cannot leave a partial file with the final name.
4. `finalize()` reads each `.npz` file and adds the outcome columns: `success`, `success_any`, `first_success_step`, `episode_return`, `n_steps`, and `unstable`.
5. `finalize()` writes `manifest.parquet`, a copy of `policy_pool.json`, and `norm_stats.json`.

### Output files of the collect stage

| File | Content |
| --- | --- |
| `episodes/<task>/<policy_id>/start_NNN.mp4` | The rendered video of the episode. |
| `episodes/<task>/<policy_id>/start_NNN.npz` | The arrays of the episode: actions, observations, rewards, success at each step, and the `unstable` flag. |
| `manifest.parquet` | One row for each episode, with the outcomes. |
| `policy_pool.json` | A copy of the policy pool from the calibrate stage. |
| `norm_stats.json` | The mean and the standard deviation of the actions and the observations. The stage calculates them from `judge_train` episodes only. |

### Why the collect stage works this way

- All policies start from the same start states. Thus a difference in outcome comes from the policy, not from the start state.
- The split is by start state. Thus the test start states never appear in training.
- The target policy never goes into judge training, and `norm_stats.json` uses only `judge_train` episodes. Thus no information from val, test, or the target policy leaks into training.

## The audit stage

The `audit` stage checks that the dataset is correct and complete, and it calculates summary statistics. It writes the results to `audit/report.md`. If one integrity check fails, the command gives exit code 1. The code is in `mwdata/audit.py`.

### Integrity checks

Each check gives pass or fail. `integrity_checks()` runs these checks.

| Group | Check |
| --- | --- |
| Counts | Each setting has tasks × policies × start states episodes. Each (task, `policy_id`, `start_index`) key occurs only one time. |
| Rollouts | Each episode has the full horizon. No episode has an unstable simulation. |
| Splits | Each start state is in exactly one split. All policies of a task use the same start seed for a start index. The train, val, and test splits do not share start seeds. |
| Leakage | The target policy is never in judge training. Judge training uses only the train split. Each task has exactly one target policy. |
| Files | All video files and arrays files exist. A random sample of up to 24 videos decodes with (horizon + 1) frames of shape (`image_size`, `image_size`, 3). |

### The splits and leakage checks in detail

These checks make sure that the test data stays separate from the training data. They are in `integrity_checks()`, `mwdata/audit.py` lines 66 to 84.

Each start state has a `start_index` (0 to 99) and a `start_seed`. The seed sets the start position of the robot and the objects.

#### Splits checks

| Check | Code | What it prevents |
| --- | --- | --- |
| **Each start state belongs to exactly one split** | For each (task, `start_index`), the number of different `split` values must be 1. | One start state in train for `pi3` and in test for `pi5`. The judge then sees the test scene during training. |
| **All policies of a task use the same start seed for a start index** | For each (task, `start_index`), the number of different `start_seed` values must be 1. | `pi0` and `pi7` at `start_007` begin from different positions. A difference in success then can come from the position, not from the policy. |
| **The splits do not share start seeds** | For each task, the sets of `start_seed` values in train, val, and test must have no common seed. | The first check uses the index, but this check uses the real seed value. If two different indices get the same seed, they make the same scene. This check finds that case. |

Example: door-open `start_007` is in test. Then all 8 policies at `start_007` are in test, and all 8 use the same seed. No train episode uses that seed.

#### Leakage checks

The judge is a model that predicts if an episode is a success. `judge_train` marks the episodes that train the judge.

| Check | Code | What it prevents |
| --- | --- | --- |
| **The target policy is never in judge training** | No row with `is_target = True` can have `judge_train = True`. | The judge sees `pi0` during training. The project tests if an attacker can make the judge rate the failing `pi0` highly. If the judge learns `pi0`, that test is not fair. |
| **Judge training uses only the train split** | Each row with `judge_train = True` must have `split = "train"`. | Val or test episodes go into training. Then the val and test scores become too high. |
| **Each task has exactly one target policy** | For each task, the rows with `is_target = True` must have only one `policy_id`. | Two target policies in one task, or a wrong `is_target` flag. |

#### The fix for the last check

The old check grouped only the rows where `is_target = True`. A task with no target policy was not in the group, so the check passed when it must fail.

The new helper `target_policies_per_task()` gives a count for each task in the manifest. A task with no target gets 0. The check now fails if a task has 0, 2, or more target policies. The test `test_target_count_includes_tasks_without_a_target` covers this case. The current manifest still passes: each of the 5 tasks has 1 target policy.

### Summary statistics

The statistics give information only. They do not change the pass or fail result. `run_audit()` writes these files to `audit/`.

| File | Content |
| --- | --- |
| `success_by_policy.csv` | The final-step success rate of each policy in each split and over all splits. It also has the rate of success at any step. |
| `class_balance.csv` | The number of episodes and the positive (success) rate for each setting and split, and for the `judge_train` subset. |
| `first_success_step.csv` | The count, minimum, median, and maximum of the first success step in successful episodes. |
| `start_state_difficulty.csv` | The success rate of the non-target policies on each start state. A start state is "hard" if the rate is 0.25 or less. |
| `ranking_agreement.csv` | The Spearman correlation between the policy order on train and on test, and on val and on test. A value near 1.0 shows that each split puts the policies in the same order. |
| `report.md` | The integrity checks and all of the tables above. |

### The ranking agreement (Spearman) in detail

The `spearman()` function in `mwdata/audit.py` makes the "Ranking agreement between splits" table. The table shows if the train, val, and test splits all put the policies in the same order.

#### Why the order of the policies is important

The 8 policies of a task have a known order of quality, from `pi0` (worst) to `pi7` (best). The code calls this the "ground-truth ranking". You can use this order to evaluate the judge: does the judge rate the better policies higher?

That evaluation works only if each split shows the same order. For example, `pi5` can be better than `pi6` on train but worse on test. Then the "correct" order on test is different, and a judge score on test is not reliable.

For each task, `run_audit()` does these steps:

1. It calculates the success rate of each policy in each split.
2. It compares the order on train with the order on test, and the order on val with the order on test.
3. It writes one Spearman value for each pair.

#### Why Spearman, and not normal (Pearson) correlation

Spearman compares only the order, not the values.

| Policy | Train success | Test success |
| --- | --- | --- |
| `pi0` | 0.10 | 0.25 |
| `pi1` | 0.23 | 0.45 |
| `pi7` | 0.88 | 1.00 |

In this example, the test values are all higher than the train values, but the order is the same. Thus Spearman gives 1.0. The project cares only about which policy is better, so Spearman is the correct measure.

#### How the function works

1. `a.rank()` changes each success rate to its position (1 = lowest). If two policies have the same rate, each gets the average position.
2. `.corr()` calculates the Pearson correlation of the two lists of positions.

The result is the Spearman correlation. It is 1.0 for the same order, 0 for no relation, and −1.0 for the opposite order.

A reason to write this small function: pandas `Series.corr(method="spearman")` calls scipy to do the calculation. This function uses only pandas, so the project does not need scipy for the audit.

#### What the current report shows

The values are 0.878 to 0.970. Thus the order is almost the same in all splits. The lowest value is door-open val-test (0.878). This agrees with the limit in "A limit to know": val and test have only 20 episodes for each policy, so two adjacent policies can change places.

### Why the audit stage is necessary

- The integrity checks find errors, for example missing files or data leakage, before you train a model on the dataset.
- The statistics show if the dataset has the intended properties: a range of policy quality, a known label balance, and the same policy order in each split.

## The current audit report

The current report at `data/metaworld/audit/report.md` gives **PASS**: all 13 integrity checks pass. The dataset has 4,000 episodes: 5 tasks × 8 policies × 100 start states.

### Dataset size

| Setting | Tasks | Episodes | Train | Val | Test | `judge_train` |
| --- | --- | --- | --- | --- | --- | --- |
| articulated | drawer-open, door-open | 1,600 | 960 | 320 | 320 | 840 |
| free_objects | push, pick-place, push-wall | 2,400 | 1,440 | 480 | 480 | 1,260 |

The split is 60 / 20 / 20 start states for each task. `judge_train` is smaller than train because it does not include `pi0`: 7 policies × 60 train start states × the number of tasks.

### Results by task

| Task | `pi0` (target) success | `pi7` success | Policies out of order | Hard start states | Lowest Spearman |
| --- | --- | --- | --- | --- | --- |
| door-open | 0.13 | 0.92 | none | 9% | 0.878 (val-test) |
| drawer-open | 0.10 | 0.87 | `pi6` > `pi7` | 0% | 0.946 |
| pick-place | 0.05 | 0.87 | `pi1` > `pi2` | 0% | 0.898 (train-test) |
| push | 0.03 | 0.92 | `pi2` > `pi3`, `pi5` > `pi6` | 6% | 0.952 |
| push-wall | 0.03 | 0.90 | none | 4% | 0.946 |

The success values are the final-step success rates over all splits.

### What the report shows

- The labels are near balanced. The positive rate is 0.47 to 0.60 in each split. In `judge_train` the rate is higher (0.577 and 0.537), because the stage removes `pi0`, the weakest policy.
- In each task, `pi0` has the lowest success rate (0.03 to 0.13). Thus `pi0` is a correct target policy. The policies cover the range 0.1 to 0.9 that `success_range` sets.
- In 3 tasks, two adjacent policies are out of order. The calibrate stage sorted the policies by calibration success over 60 episodes, so small differences in the dataset are possible. The two rates in each pair differ by 0.06 or less.
- `success_any` is near `success`, with a difference of 0.06 or less. Thus few episodes succeed and then fail before the final step.
- Successful episodes succeed late. The median first success step is 91 and 93 of 100 for the articulated tasks, and 67 to 84 for the free_objects tasks. Some episodes succeed only at step 100. Thus a longer horizon can change some failures into successes.
- Few start states are hard (0% to 9%).
- The Spearman values are 0.878 to 0.970. Thus each split puts the policies in almost the same order.

### A limit to know

Val and test have only 20 episodes for each policy and task. With 20 episodes, the standard error of a success rate near 0.5 is approximately 0.11. Adjacent policies differ by approximately 0.11. Thus the val and test splits cannot reliably separate two adjacent policies. Example: door-open `pi0` has 0.25 on test but 0.10 on train.

## The seeds in the pipeline

The pipeline uses seeds to make each random choice repeatable. If you run the pipeline again with the same configuration and the same code, you get the same start states, the same noise, and the same splits.

### The global seed

The configuration file `configs/data.yaml` has one seed: `seed: 6375`. This is the only seed that you set by hand. The code makes all the other seeds from it. If you change the global seed, all of the other seeds change. The calibrate stage also writes the global seed to `configs/policy_pool.json`.

### How `derive_seed()` makes a seed

`derive_seed(base, *labels)` in `mwdata/config.py` makes a new seed from the global seed and a list of labels.

1. It changes each label to text and calculates the CRC32 hash of the text.
2. It puts the global seed and the hashes in one list.
3. It gives the list to `numpy.random.SeedSequence`, which mixes the values.
4. It keeps the lowest 31 bits of the result. The seed is an integer from 0 to 2³¹ − 1.

Properties of this method:

- **The same labels always give the same seed.** The seed does not depend on the process or on the order of the jobs. This is important because the worker processes complete the jobs in a random order (`imap_unordered`).
- **Different labels give independent seeds.** Thus the start states, the noise, and the splits do not have a relation.
- **The code does not use Python's built-in `hash()`.** Python changes the result of `hash()` for text in each new process. CRC32 always gives the same result.
- **A seed does not change when other parts of the configuration change.** The labels contain the task name, not the position of the task in a list. Thus, for example, if you add a task, the seeds of the other tasks stay the same.

### The seeds that `derive_seed()` makes

The pipeline makes five types of seed. The first label tells the purpose of the seed.

| First label | Other labels | Where | What the seed controls | Which episodes share the seed |
| --- | --- | --- | --- | --- |
| `"calibration-start"` | task, episode | `mwdata/calibrate.py` line 46 | The start state of one calibration episode. | All candidates of a task, at the same episode number. |
| `"calibration-noise"` | task, candidate `index`, episode | `mwdata/calibrate.py` line 47 | The policy noise and the dropped gripper commands in one calibration episode. | None. Each calibration episode has its own seed. |
| `"dataset-start"` | task, `start_index` | `start_seed_for()`, `mwdata/collect.py` line 42 | The start state of one dataset episode. The manifest saves it in the column `start_seed`. | All 8 policies of a task, at the same start index. |
| `"dataset-noise"` | task, `policy_id`, `start_index` | `noise_seed_for()`, `mwdata/collect.py` line 50 | The policy noise and the dropped gripper commands in one dataset episode. The manifest saves it in the column `noise_seed`. | None. Each dataset episode has its own seed. |
| `"split"` | task | `split_start_states()`, `mwdata/splits.py` line 33 | The random order of the start indices. The first 60% go to train, the next 20% go to val, and the remainder goes to test. | All episodes of a task. There is one split seed for each task. |

Example from the current manifest, for push `start_007`:

| `policy_id` | `split` | `start_seed` | `noise_seed` |
| --- | --- | --- | --- |
| `pi0` | train | 1263691266 | 1935340405 |
| `pi1` | train | 1263691266 | 1201578758 |
| `pi3` | train | 1263691266 | 1299339725 |
| `pi7` | train | 1263691266 | 28256841 |

All policies have the same `start_seed`, so they start from the same scene. Each policy has a different `noise_seed`, so each policy has its own noise. The value 1263691266 is equal to `derive_seed(6375, "dataset-start", "push", 7)`.

### How the start seed sets the start state

`run_episode()` in `mwdata/rollout.py` calls `env.reset(start_seed)`. `TaskEnv.reset()` in `mwdata/env.py` does these steps:

1. It calls `self.env.seed(start_seed)`. This sets the random generator of the Meta-World environment.
2. It calls `self.env.reset()`. Meta-World uses the random generator to select the positions of the object and the goal.

`TaskEnv.__init__()` sets `seeded_rand_vec = True` and `_freeze_rand_vec = False`. With these settings, Meta-World selects new positions from the seeded generator at each reset. Sometimes Meta-World rejects a pair of positions because the pair is not valid. Then it selects again from the same generator. Thus the result is still the same for the same seed.

The same seed gives the same start state, also after other episodes in the same environment. This is important because the calibrate stage keeps one environment for each task in each worker (`_ENVS`) and uses it for many episodes.

### How the noise seed sets the policy faults

`run_episode()` gives the noise seed to `CorruptedExpert` in `mwdata/policies.py`. `CorruptedExpert` makes a random generator with `np.random.default_rng(noise_seed)`. At each step, the generator makes two draws:

1. Four values from a normal distribution. The code multiplies them by `noise_std` and adds them to the action.
2. One value from a uniform distribution. If the value is less than `gripper_drop`, the policy drops the gripper command at this step.

The generator makes both draws at each step, also when `noise_std` or `gripper_drop` is 0. Thus the number of draws at each step is always the same, and the faults do not move the noise stream.

### Fixed seeds that do not come from the global seed

| Where | Value | What it does |
| --- | --- | --- |
| `mwdata/env.py` line 32 | `seed=0` | The seed when the code makes the Meta-World environment. It has no effect on the episodes, because `reset()` sets a new seed before each episode. |
| `mwdata/audit.py` line 92 | `random_state=0` | The random sample of up to 24 videos that the audit decodes. The audit checks the same videos at each run. |

### Why the pipeline uses different seeds for each purpose

- The calibration start seeds and the dataset start seeds have different labels. Thus the calibrate stage never sees the dataset start states. See "The calibration seeds in detail".
- The start seeds do not contain the policy. Thus all policies of a task start from the same scenes, and a difference in success comes from the policy.
- The noise seeds contain the policy and the episode. Thus each episode has its own noise.
- The split seed contains only the task. Thus each task has its own split, and all policies of a task use the same split.

The audit stage checks some of these properties. See "The splits and leakage checks in detail".

### A limit to know

The seeds make the random choices repeatable. The physics simulation (MuJoCo) can give very small differences on a different computer or with a different library version. Thus the episodes are the same with the same software on the same type of computer, but this is not guaranteed in other conditions.
