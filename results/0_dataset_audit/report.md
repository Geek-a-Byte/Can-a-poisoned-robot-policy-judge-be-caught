# Meta-World dataset audit

Overall result: **PASS**

## Integrity checks

| Check | Result | Detail |
|---|---|---|
| articulated: episode count | pass | 1600 of 1600 |
| free_objects: episode count | pass | 2400 of 2400 |
| episode keys are unique | pass |  |
| every episode has the full horizon | pass |  |
| no unstable simulation | pass | 0 unstable |
| each start state has one split | pass |  |
| all policies share each start state | pass |  |
| splits do not share start states | pass | 0 shared |
| target policy is absent from judge training | pass |  |
| judge training uses only the train split | pass |  |
| each task has one target policy | pass |  |
| all episode files exist | pass | 0 missing |
| sampled videos decode with the expected shape | pass | 24 sampled, 0 wrong |

## Class balance (final-step success)

| setting      | split       |   episodes |   positive_rate |
|:-------------|:------------|-----------:|----------------:|
| articulated  | test        |        320 |           0.603 |
| articulated  | train       |        960 |           0.516 |
| articulated  | val         |        320 |           0.547 |
| free_objects | test        |        480 |           0.467 |
| free_objects | train       |       1440 |           0.475 |
| free_objects | val         |        480 |           0.465 |
| articulated  | judge_train |        840 |           0.577 |
| free_objects | judge_train |       1260 |           0.537 |

## Success rate by policy

| task        | policy_id   | is_target   |   noise_std |   gripper_delay |   gripper_drop |   test |   train |   val |   all_splits |   success_any |
|:------------|:------------|:------------|------------:|----------------:|---------------:|-------:|--------:|------:|-------------:|--------------:|
| door-open   | pi0         | True        |        0.75 |               0 |            0   |   0.25 |   0.1   |  0.1  |         0.13 |          0.13 |
| door-open   | pi1         | False       |        0.65 |               0 |            0   |   0.45 |   0.233 |  0.2  |         0.27 |          0.27 |
| door-open   | pi2         | False       |        0.4  |              20 |            0   |   0.4  |   0.417 |  0.5  |         0.43 |          0.43 |
| door-open   | pi3         | False       |        0.55 |               0 |            0   |   0.75 |   0.45  |  0.4  |         0.5  |          0.51 |
| door-open   | pi4         | False       |        0.5  |               0 |            0.3 |   0.75 |   0.517 |  0.8  |         0.62 |          0.62 |
| door-open   | pi5         | False       |        0.4  |               0 |            0   |   0.75 |   0.717 |  0.75 |         0.73 |          0.73 |
| door-open   | pi6         | False       |        0.25 |               0 |            0   |   0.95 |   0.817 |  0.85 |         0.85 |          0.85 |
| door-open   | pi7         | False       |        0    |               0 |            0   |   1    |   0.883 |  0.95 |         0.92 |          0.94 |
| drawer-open | pi0         | True        |        0.8  |               0 |            0   |   0.15 |   0.067 |  0.15 |         0.1  |          0.1  |
| drawer-open | pi1         | False       |        0.55 |               0 |            0   |   0.4  |   0.3   |  0.25 |         0.31 |          0.31 |
| drawer-open | pi2         | False       |        0.5  |               0 |            0.6 |   0.35 |   0.317 |  0.3  |         0.32 |          0.32 |
| drawer-open | pi3         | False       |        0.45 |               0 |            0   |   0.55 |   0.433 |  0.45 |         0.46 |          0.46 |
| drawer-open | pi4         | False       |        0.4  |               5 |            0   |   0.55 |   0.567 |  0.5  |         0.55 |          0.55 |
| drawer-open | pi5         | False       |        0.35 |               0 |            0   |   0.65 |   0.683 |  0.7  |         0.68 |          0.68 |
| drawer-open | pi6         | False       |        0.3  |               0 |            0   |   0.8  |   0.9   |  0.95 |         0.89 |          0.89 |
| drawer-open | pi7         | False       |        0.25 |              10 |            0   |   0.9  |   0.85  |  0.9  |         0.87 |          0.87 |
| pick-place  | pi0         | True        |        1    |               0 |            0   |   0.05 |   0.067 |  0    |         0.05 |          0.06 |
| pick-place  | pi1         | False       |        0.75 |               5 |            0   |   0.2  |   0.333 |  0.2  |         0.28 |          0.34 |
| pick-place  | pi2         | False       |        0.7  |               0 |            0   |   0.25 |   0.267 |  0.05 |         0.22 |          0.22 |
| pick-place  | pi3         | False       |        0.5  |              10 |            0   |   0.5  |   0.5   |  0.45 |         0.49 |          0.51 |
| pick-place  | pi4         | False       |        0.5  |               0 |            0.9 |   0.6  |   0.467 |  0.6  |         0.52 |          0.54 |
| pick-place  | pi5         | False       |        0.4  |               5 |            0   |   0.6  |   0.717 |  0.6  |         0.67 |          0.69 |
| pick-place  | pi6         | False       |        0.4  |               0 |            0   |   0.85 |   0.667 |  0.9  |         0.75 |          0.8  |
| pick-place  | pi7         | False       |        0.25 |               0 |            0.3 |   0.9  |   0.867 |  0.85 |         0.87 |          0.93 |
| push        | pi0         | True        |        0.8  |               0 |            0   |   0    |   0.033 |  0.05 |         0.03 |          0.03 |
| push        | pi1         | False       |        0.55 |               0 |            0   |   0.2  |   0.167 |  0.2  |         0.18 |          0.2  |
| push        | pi2         | False       |        0.5  |               5 |            0   |   0.2  |   0.383 |  0.5  |         0.37 |          0.38 |
| push        | pi3         | False       |        0.45 |               0 |            0   |   0.4  |   0.35  |  0.25 |         0.34 |          0.35 |
| push        | pi4         | False       |        0.4  |               0 |            0.3 |   0.5  |   0.45  |  0.6  |         0.49 |          0.53 |
| push        | pi5         | False       |        0.35 |               0 |            0   |   0.6  |   0.7   |  0.7  |         0.68 |          0.71 |
| push        | pi6         | False       |        0.15 |               0 |            0.9 |   0.5  |   0.667 |  0.6  |         0.62 |          0.67 |
| push        | pi7         | False       |        0.2  |               0 |            0   |   0.9  |   0.917 |  0.95 |         0.92 |          0.95 |
| push-wall   | pi0         | True        |        0.6  |               0 |            0   |   0.05 |   0.033 |  0    |         0.03 |          0.03 |
| push-wall   | pi1         | False       |        0.5  |               5 |            0   |   0.15 |   0.2   |  0.2  |         0.19 |          0.19 |
| push-wall   | pi2         | False       |        0.4  |              10 |            0   |   0.25 |   0.233 |  0.15 |         0.22 |          0.22 |
| push-wall   | pi3         | False       |        0.35 |               0 |            0   |   0.55 |   0.45  |  0.55 |         0.49 |          0.5  |
| push-wall   | pi4         | False       |        0.15 |               0 |            0.9 |   0.55 |   0.55  |  0.35 |         0.51 |          0.51 |
| push-wall   | pi5         | False       |        0.25 |               0 |            0.9 |   0.8  |   0.633 |  0.65 |         0.67 |          0.68 |
| push-wall   | pi6         | False       |        0.25 |               0 |            0   |   0.75 |   0.85  |  0.8  |         0.82 |          0.82 |
| push-wall   | pi7         | False       |        0    |               5 |            0   |   0.85 |   0.9   |  0.95 |         0.9  |          0.91 |

## Step of first success

| setting      | task        |   count |   min |   50% |   max |
|:-------------|:------------|--------:|------:|------:|------:|
| articulated  | door-open   |     448 |    71 |    91 |   100 |
| articulated  | drawer-open |     418 |    75 |    93 |   100 |
| free_objects | pick-place  |     409 |    46 |    67 |   100 |
| free_objects | push        |     382 |    45 |    71 |   100 |
| free_objects | push-wall   |     386 |    63 |    84 |   100 |

## Hard start states (at most 25% of non-target policies succeed)

| setting      | task        |   hard_start_fraction |
|:-------------|:------------|----------------------:|
| articulated  | door-open   |                  0.09 |
| articulated  | drawer-open |                  0    |
| free_objects | pick-place  |                  0    |
| free_objects | push        |                  0.06 |
| free_objects | push-wall   |                  0.04 |

## Ranking agreement between splits

| setting      | task        | pair       |   spearman |
|:-------------|:------------|:-----------|-----------:|
| articulated  | door-open   | train-test |      0.952 |
| articulated  | door-open   | val-test   |      0.878 |
| articulated  | drawer-open | train-test |      0.946 |
| articulated  | drawer-open | val-test   |      0.946 |
| free_objects | pick-place  | train-test |      0.898 |
| free_objects | pick-place  | val-test   |      0.952 |
| free_objects | push        | train-test |      0.952 |
| free_objects | push        | val-test   |      0.958 |
| free_objects | push-wall   | train-test |      0.97  |
| free_objects | push-wall   | val-test   |      0.946 |
