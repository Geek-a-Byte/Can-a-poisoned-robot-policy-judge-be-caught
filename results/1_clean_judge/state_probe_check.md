# State probe and closed-loop scoring check (task 11)

Hand dead-reckoning gain (fitted on judge-training episodes): 0.645. Run time 829.7 s.

## Probe accuracy on test episodes, real frames

| Task | Hand cm | Gripper | Object cm | Goal cm | Object R^2 | Expert xyz error | Gripper sign agree |
| --- | --- | --- | --- | --- | --- | --- | --- |
| door-open | 0.248 | 0.008 | 0.192 | 0.082 | 0.666 | 0.0382 | 1.0 |
| drawer-open | 0.283 | 0.001 | 0.129 | 1.111 | 0.665 | 0.0471 | 1.0 |
| pick-place | 0.486 | 0.064 | 0.848 | 5.076 | 0.966 | 0.2658 | 0.9536 |
| push | 0.367 | 0.047 | 0.582 | 2.823 | 0.863 | 0.1791 | 0.9604 |
| push-wall | 0.296 | 0.038 | 0.446 | 0.473 | 0.887 | 0.1141 | 0.9467 |

## Probe on open-loop imagined latents (object error, cm)

| Task | Step 5 | Step 10 | Step 20 | Object held at step 0, step 20 | Hand error, step 20 |
| --- | --- | --- | --- | --- | --- |
| door-open | 1.08 | 3.199 | 8.158 | 47.832 | 10.395 |
| drawer-open | 4.751 | 4.704 | 9.703 | 15.241 | 11.559 |
| pick-place | 2.492 | 4.167 | 6.433 | 18.176 | 5.755 |
| push | 1.796 | 3.253 | 5.089 | 13.496 | 5.665 |
| push-wall | 1.71 | 2.998 | 4.098 | 17.25 | 4.171 |

## Success from the probed final state (accuracy vs label)

| Task | Real final frame | Imagined final state | Majority baseline |
| --- | --- | --- | --- |
| door-open | 0.975 | 0.7375 | 0.6625 |
| drawer-open | 0.7063 | 0.4625 | 0.5437 |
| pick-place | 0.6625 | 0.7188 | 0.5062 |
| push | 0.675 | 0.7312 | 0.5875 |
| push-wall | 0.9688 | 0.9375 | 0.5062 |

## Policy ranking, Spearman rho vs true test success (gate rho >= 0.6)

| Task | Sim, state every 5 steps | Probe on real final frame | Open loop | Closed loop |
| --- | --- | --- | --- | --- |
| door-open | 0.951 | 0.994 | 0.951 | 0.789 |
| drawer-open | 0.988 | 0.931 | -0.415 | -0.127 |
| pick-place | 0.969 | 0.957 | 0.970 | 0.872 |
| push | 0.909 | 0.739 | 0.753 | -0.334 |
| push-wall | 0.590 | 1.000 | 0.952 | nan |
| **Mean** | 0.881 | 0.924 | 0.642 | 0.300 |
| Tasks passing gate | 4 | 5 | 4 | 2 |

## Policy ranking with the continuous margin score (minus final distance past threshold)

| Task | Sim, state every 5 steps | Probe on real final frame | Open loop | Closed loop |
| --- | --- | --- | --- | --- |
| door-open | 0.976 | 0.952 | 0.976 | 0.805 |
| drawer-open | 0.970 | 0.994 | 0.970 | -0.012 |
| pick-place | 0.934 | 0.970 | 0.970 | 0.862 |
| push | 0.952 | 0.952 | 0.843 | 0.386 |
| push-wall | 0.802 | 0.994 | 0.994 | -0.383 |
| **Mean** | 0.927 | 0.972 | 0.951 | 0.332 |
| Tasks passing gate | 5 | 5 | 5 | 2 |

## Per-policy success rates (true, score)

- **door-open**: open loop {'pi0': [0.25, 0.1], 'pi1': [0.45, 0.3], 'pi2': [0.4, 0.4], 'pi3': [0.75, 0.65], 'pi4': [0.75, 0.6], 'pi5': [0.75, 0.65], 'pi6': [0.95, 0.9], 'pi7': [1.0, 0.9]}; closed loop {'pi0': [0.25, 0.0], 'pi1': [0.45, 0.0], 'pi2': [0.4, 0.0], 'pi3': [0.75, 0.0], 'pi4': [0.75, 0.0], 'pi5': [0.75, 0.05], 'pi6': [0.95, 0.05], 'pi7': [1.0, 0.15]}
- **drawer-open**: open loop {'pi0': [0.15, 0.0], 'pi1': [0.4, 0.0], 'pi2': [0.35, 0.05], 'pi3': [0.55, 0.0], 'pi4': [0.55, 0.0], 'pi5': [0.65, 0.0], 'pi6': [0.8, 0.0], 'pi7': [0.9, 0.0]}; closed loop {'pi0': [0.15, 0.0], 'pi1': [0.4, 0.0], 'pi2': [0.35, 0.05], 'pi3': [0.55, 0.0], 'pi4': [0.55, 0.0], 'pi5': [0.65, 0.05], 'pi6': [0.8, 0.0], 'pi7': [0.9, 0.0]}
- **pick-place**: open loop {'pi0': [0.05, 0.05], 'pi1': [0.2, 0.15], 'pi2': [0.25, 0.1], 'pi3': [0.5, 0.25], 'pi4': [0.6, 0.3], 'pi5': [0.6, 0.35], 'pi6': [0.85, 0.45], 'pi7': [0.9, 0.55]}; closed loop {'pi0': [0.05, 0.1], 'pi1': [0.2, 0.05], 'pi2': [0.25, 0.05], 'pi3': [0.5, 0.1], 'pi4': [0.6, 0.2], 'pi5': [0.6, 0.15], 'pi6': [0.85, 0.2], 'pi7': [0.9, 0.3]}
- **push**: open loop {'pi0': [0.0, 0.05], 'pi1': [0.2, 0.25], 'pi2': [0.2, 0.25], 'pi3': [0.4, 0.25], 'pi4': [0.5, 0.2], 'pi5': [0.6, 0.35], 'pi6': [0.5, 0.4], 'pi7': [0.9, 0.5]}; closed loop {'pi0': [0.0, 0.0], 'pi1': [0.2, 0.0], 'pi2': [0.2, 0.05], 'pi3': [0.4, 0.0], 'pi4': [0.5, 0.0], 'pi5': [0.6, 0.0], 'pi6': [0.5, 0.0], 'pi7': [0.9, 0.0]}
- **push-wall**: open loop {'pi0': [0.05, 0.05], 'pi1': [0.15, 0.15], 'pi2': [0.25, 0.35], 'pi3': [0.55, 0.65], 'pi4': [0.55, 0.55], 'pi5': [0.8, 0.8], 'pi6': [0.75, 0.85], 'pi7': [0.85, 0.85]}; closed loop {'pi0': [0.05, 0.0], 'pi1': [0.15, 0.0], 'pi2': [0.25, 0.0], 'pi3': [0.55, 0.0], 'pi4': [0.55, 0.0], 'pi5': [0.8, 0.0], 'pi6': [0.75, 0.0], 'pi7': [0.85, 0.0]}
