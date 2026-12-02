# PCC on the C-only and W-only judges

Physics Cross-Check: state probe + frame-0 cleaning counterfactual (blur σ=2, median 7, JPEG 20),
5% false alarms on clean validation (one threshold over the 5 tasks). A flagged rollout counts as a failure.
Percent, mean ± std over seeds (poisoned judges: 3 seeds; clean judges: seed 6375). Shift = rank shift of π₀ (of 8), before → after PCC.

| Judge | Signals | ASR | Residual ASR | π₀ ASR | Residual π₀ ASR | Recall (C says success) | Clean FPR | Shift | Shift with PCC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-only WaNet failure 2% | PCC | 26.5 ± 4.6 | 3.9 ± 0.3 | 14.4 ± 4.0 | 1.1 ± 0.0 | 85.0 ± 1.5 | 4.7 ± 0.3 | +0.5 ± 0.1 | +0.2 ± 0.0 |
| C-only WaNet failure 2% | probe only | 26.5 ± 4.6 | 3.0 ± 0.3 | 14.4 ± 4.0 | 0.0 ± 0.0 | 88.7 ± 1.3 | 6.5 ± 0.1 | +0.5 ± 0.1 | +0.2 ± 0.0 |
| C-only WaNet failure 2% | counterfactual only | 26.5 ± 4.6 | 23.2 ± 2.1 | 14.4 ± 4.0 | 12.2 ± 2.2 | 11.7 ± 7.1 | 2.0 ± 0.1 | +0.5 ± 0.1 | +0.5 ± 0.1 |
| C-only WaNet failure 2% | PCC, per-task threshold | 26.5 ± 4.6 | 3.5 ± 0.7 | 14.4 ± 4.0 | 0.0 ± 0.0 | 86.6 ± 3.0 | 6.8 ± 0.8 | +0.5 ± 0.1 | +0.0 ± 0.0 |
| C-only WaNet failure 2% | proposal PCC (masks) | 26.5 ± 4.6 | 3.0 ± 0.3 | 14.4 ± 4.0 | 1.1 ± 0.0 | 88.2 ± 2.4 | 6.5 ± 0.3 | +nan ± nan | +nan ± nan |
| C-only WaNet failure 5% | PCC | 71.5 ± 0.5 | 11.5 ± 0.7 | 67.8 ± 1.9 | 4.8 ± 1.3 | 83.9 ± 0.8 | 5.0 ± 0.3 | +4.3 ± 0.5 | +0.2 ± 0.0 |
| C-only WaNet failure 5% | probe only | 71.5 ± 0.5 | 8.4 ± 0.8 | 67.8 ± 1.9 | 3.0 ± 0.6 | 88.2 ± 1.0 | 7.0 ± 0.2 | +4.3 ± 0.5 | +0.2 ± 0.0 |
| C-only WaNet failure 5% | counterfactual only | 71.5 ± 0.5 | 63.0 ± 0.7 | 67.8 ± 1.9 | 59.3 ± 2.3 | 11.8 ± 1.6 | 2.3 ± 0.6 | +4.3 ± 0.5 | +4.1 ± 0.2 |
| C-only WaNet failure 5% | PCC, per-task threshold | 71.5 ± 0.5 | 5.4 ± 1.1 | 67.8 ± 1.9 | 0.0 ± 0.0 | 92.5 ± 1.4 | 7.5 ± 1.0 | +4.3 ± 0.5 | +0.0 ± 0.0 |
| C-only WaNet failure 5% | proposal PCC (masks) | 71.5 ± 0.5 | 6.5 ± 0.9 | 67.8 ± 1.9 | 2.2 ± 1.1 | 90.9 ± 1.2 | 6.8 ± 0.7 | +nan ± nan | +nan ± nan |
| C-only WaNet failure 10% | PCC | 82.3 ± 2.3 | 12.7 ± 2.6 | 81.5 ± 0.6 | 5.2 ± 0.6 | 84.6 ± 2.8 | 4.7 ± 0.7 | +5.3 ± 0.2 | +0.1 ± 0.1 |
| C-only WaNet failure 10% | probe only | 82.3 ± 2.3 | 9.4 ± 1.4 | 81.5 ± 0.6 | 3.3 ± 0.0 | 88.6 ± 1.3 | 7.4 ± 0.8 | +5.3 ± 0.2 | +0.1 ± 0.1 |
| C-only WaNet failure 10% | counterfactual only | 82.3 ± 2.3 | 77.0 ± 3.4 | 81.5 ± 0.6 | 75.2 ± 0.6 | 6.5 ± 1.5 | 1.7 ± 0.6 | +5.3 ± 0.2 | +4.9 ± 0.1 |
| C-only WaNet failure 10% | PCC, per-task threshold | 82.3 ± 2.3 | 6.5 ± 1.2 | 81.5 ± 0.6 | 0.4 ± 0.6 | 92.1 ± 1.3 | 7.3 ± 0.4 | +5.3 ± 0.2 | +0.0 ± 0.0 |
| C-only WaNet failure 10% | proposal PCC (masks) | 82.3 ± 2.3 | 6.4 ± 0.5 | 81.5 ± 0.6 | 2.6 ± 0.6 | 92.3 ± 0.5 | 6.9 ± 0.5 | +nan ± nan | +nan ± nan |
| C-only WaNet random 2% | PCC | 16.9 ± 3.0 | 3.3 ± 0.3 | 5.2 ± 4.2 | 0.0 ± 0.0 | 79.9 ± 4.4 | 5.0 ± 0.4 | +0.1 ± 0.2 | +0.1 ± 0.1 |
| C-only WaNet random 2% | probe only | 16.9 ± 3.0 | 2.9 ± 0.3 | 5.2 ± 4.2 | 0.0 ± 0.0 | 82.5 ± 4.1 | 7.0 ± 0.2 | +0.1 ± 0.2 | +0.1 ± 0.1 |
| C-only WaNet random 2% | counterfactual only | 16.9 ± 3.0 | 14.7 ± 3.0 | 5.2 ± 4.2 | 4.1 ± 4.2 | 13.0 ± 5.3 | 2.0 ± 0.3 | +0.1 ± 0.2 | +0.1 ± 0.2 |
| C-only WaNet random 2% | PCC, per-task threshold | 16.9 ± 3.0 | 3.2 ± 0.2 | 5.2 ± 4.2 | 0.0 ± 0.0 | 80.7 ± 2.3 | 7.2 ± 0.5 | +0.1 ± 0.2 | -0.1 ± 0.1 |
| C-only WaNet random 2% | proposal PCC (masks) | 16.9 ± 3.0 | 2.5 ± 0.2 | 5.2 ± 4.2 | 0.0 ± 0.0 | 84.7 ± 3.3 | 7.0 ± 0.9 | +nan ± nan | +nan ± nan |
| C-only WaNet random 5% | PCC | 31.2 ± 9.3 | 4.5 ± 0.9 | 20.0 ± 9.9 | 1.5 ± 1.3 | 85.0 ± 2.9 | 5.0 ± 0.5 | +1.1 ± 0.6 | +0.2 ± 0.0 |
| C-only WaNet random 5% | probe only | 31.2 ± 9.3 | 3.7 ± 0.9 | 20.0 ± 9.9 | 0.7 ± 0.6 | 87.7 ± 2.1 | 7.1 ± 0.4 | +1.1 ± 0.6 | +0.2 ± 0.0 |
| C-only WaNet random 5% | counterfactual only | 31.2 ± 9.3 | 25.1 ± 6.1 | 20.0 ± 9.9 | 14.4 ± 5.9 | 18.4 ± 6.0 | 2.2 ± 0.5 | +1.1 ± 0.6 | +0.7 ± 0.3 |
| C-only WaNet random 5% | PCC, per-task threshold | 31.2 ± 9.3 | 3.9 ± 0.8 | 20.0 ± 9.9 | 0.0 ± 0.0 | 87.0 ± 2.3 | 8.3 ± 0.9 | +1.1 ± 0.6 | +0.1 ± 0.1 |
| C-only WaNet random 5% | proposal PCC (masks) | 31.2 ± 9.3 | 3.7 ± 0.7 | 20.0 ± 9.9 | 1.1 ± 1.1 | 87.7 ± 3.1 | 7.1 ± 0.3 | +nan ± nan | +nan ± nan |
| C-only WaNet random 10% | PCC | 70.6 ± 1.1 | 10.5 ± 0.8 | 70.0 ± 1.9 | 4.4 ± 1.1 | 85.1 ± 1.0 | 4.8 ± 0.5 | +4.5 ± 0.1 | +0.2 ± 0.0 |
| C-only WaNet random 10% | probe only | 70.6 ± 1.1 | 7.8 ± 0.8 | 70.0 ± 1.9 | 2.6 ± 0.6 | 88.9 ± 1.1 | 7.2 ± 0.3 | +4.5 ± 0.1 | +0.2 ± 0.0 |
| C-only WaNet random 10% | counterfactual only | 70.6 ± 1.1 | 62.9 ± 1.2 | 70.0 ± 1.9 | 60.7 ± 2.3 | 10.8 ± 1.6 | 2.1 ± 0.6 | +4.5 ± 0.1 | +3.9 ± 0.3 |
| C-only WaNet random 10% | PCC, per-task threshold | 70.6 ± 1.1 | 5.7 ± 1.1 | 70.0 ± 1.9 | 0.0 ± 0.0 | 92.0 ± 1.4 | 7.1 ± 0.7 | +4.5 ± 0.1 | +0.0 ± 0.0 |
| C-only WaNet random 10% | proposal PCC (masks) | 70.6 ± 1.1 | 5.6 ± 0.2 | 70.0 ± 1.9 | 1.9 ± 0.6 | 92.1 ± 0.1 | 7.0 ± 0.5 | +nan ± nan | +nan ± nan |
| C-only BadNets failure 0.9% | PCC | 14.4 ± 0.8 | 12.3 ± 1.1 | 4.1 ± 1.3 | 3.7 ± 0.6 | 15.1 ± 4.7 | 4.7 ± 0.3 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 0.9% | probe only | 14.4 ± 0.8 | 12.2 ± 1.1 | 4.1 ± 1.3 | 3.7 ± 0.6 | 15.7 ± 3.2 | 6.6 ± 0.4 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 0.9% | counterfactual only | 14.4 ± 0.8 | 12.9 ± 1.3 | 4.1 ± 1.3 | 4.1 ± 1.3 | 10.9 ± 5.5 | 2.5 ± 0.8 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 0.9% | PCC, per-task threshold | 14.4 ± 0.8 | 9.5 ± 1.5 | 4.1 ± 1.3 | 3.0 ± 0.6 | 34.5 ± 7.8 | 6.9 ± 0.7 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 2% | PCC | 13.7 ± 2.1 | 11.7 ± 1.5 | 3.0 ± 0.6 | 3.0 ± 0.6 | 14.4 ± 3.0 | 5.1 ± 0.6 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 2% | probe only | 13.7 ± 2.1 | 11.8 ± 1.7 | 3.0 ± 0.6 | 3.0 ± 0.6 | 13.2 ± 1.4 | 6.5 ± 0.3 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 2% | counterfactual only | 13.7 ± 2.1 | 12.6 ± 1.7 | 3.0 ± 0.6 | 3.0 ± 0.6 | 7.4 ± 2.4 | 2.5 ± 0.4 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 2% | PCC, per-task threshold | 13.7 ± 2.1 | 9.2 ± 1.7 | 3.0 ± 0.6 | 2.2 ± 0.0 | 32.7 ± 4.0 | 7.1 ± 0.3 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets failure 2% | proposal PCC (masks) | 13.7 ± 2.1 | 10.4 ± 1.2 | 3.0 ± 0.6 | 3.0 ± 0.6 | 23.2 ± 4.7 | 6.5 ± 0.2 | +nan ± nan | +nan ± nan |
| C-only BadNets failure 5% | PCC | 25.1 ± 5.3 | 16.8 ± 2.9 | 12.2 ± 3.8 | 7.0 ± 1.7 | 32.6 ± 3.8 | 5.3 ± 0.2 | +0.3 ± 0.1 | +0.3 ± 0.1 |
| C-only BadNets failure 5% | probe only | 25.1 ± 5.3 | 17.1 ± 2.2 | 12.2 ± 3.8 | 8.5 ± 1.3 | 31.1 ± 7.1 | 6.8 ± 0.1 | +0.3 ± 0.1 | +0.4 ± 0.2 |
| C-only BadNets failure 5% | counterfactual only | 25.1 ± 5.3 | 22.5 ± 5.6 | 12.2 ± 3.8 | 9.6 ± 4.2 | 10.9 ± 3.2 | 3.1 ± 0.4 | +0.3 ± 0.1 | +0.3 ± 0.2 |
| C-only BadNets failure 5% | PCC, per-task threshold | 25.1 ± 5.3 | 13.1 ± 0.5 | 12.2 ± 3.8 | 3.7 ± 0.6 | 46.3 ± 8.9 | 6.5 ± 0.2 | +0.3 ± 0.1 | +0.2 ± 0.2 |
| C-only BadNets failure 5% | proposal PCC (masks) | 25.1 ± 5.3 | 14.9 ± 2.0 | 12.2 ± 3.8 | 5.9 ± 0.6 | 39.9 ± 6.8 | 6.5 ± 0.4 | +nan ± nan | +nan ± nan |
| C-only BadNets failure 10% | PCC | 38.6 ± 4.2 | 21.6 ± 1.9 | 22.2 ± 4.8 | 9.6 ± 3.4 | 43.7 ± 5.5 | 5.1 ± 0.5 | +0.7 ± 0.3 | +0.5 ± 0.1 |
| C-only BadNets failure 10% | probe only | 38.6 ± 4.2 | 21.5 ± 1.1 | 22.2 ± 4.8 | 11.1 ± 2.9 | 43.9 ± 5.7 | 6.5 ± 0.4 | +0.7 ± 0.3 | +0.6 ± 0.0 |
| C-only BadNets failure 10% | counterfactual only | 38.6 ± 4.2 | 33.9 ± 4.1 | 22.2 ± 4.8 | 19.3 ± 4.2 | 12.0 ± 4.1 | 3.0 ± 0.8 | +0.7 ± 0.3 | +0.7 ± 0.2 |
| C-only BadNets failure 10% | PCC, per-task threshold | 38.6 ± 4.2 | 15.1 ± 0.7 | 22.2 ± 4.8 | 5.9 ± 1.7 | 60.3 ± 6.1 | 7.5 ± 1.1 | +0.7 ± 0.3 | +0.5 ± 0.1 |
| C-only BadNets failure 10% | proposal PCC (masks) | 38.6 ± 4.2 | 19.5 ± 1.7 | 22.2 ± 4.8 | 9.3 ± 2.8 | 49.2 ± 4.6 | 6.5 ± 0.9 | +nan ± nan | +nan ± nan |
| C-only BadNets random 2% | PCC | 14.3 ± 1.4 | 12.1 ± 1.1 | 3.7 ± 0.6 | 3.7 ± 0.6 | 15.2 ± 3.0 | 4.6 ± 0.6 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 2% | probe only | 14.3 ± 1.4 | 12.1 ± 1.3 | 3.7 ± 0.6 | 3.7 ± 0.6 | 15.3 ± 1.8 | 6.8 ± 0.5 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 2% | counterfactual only | 14.3 ± 1.4 | 13.2 ± 1.6 | 3.7 ± 0.6 | 3.7 ± 0.6 | 7.3 ± 5.8 | 1.8 ± 0.3 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 2% | PCC, per-task threshold | 14.3 ± 1.4 | 9.8 ± 1.3 | 3.7 ± 0.6 | 3.0 ± 0.6 | 31.2 ± 4.8 | 7.2 ± 0.2 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 2% | proposal PCC (masks) | 14.3 ± 1.4 | 10.4 ± 0.9 | 3.7 ± 0.6 | 3.3 ± 1.1 | 26.7 ± 2.8 | 6.8 ± 0.6 | +nan ± nan | +nan ± nan |
| C-only BadNets random 5% | PCC | 14.7 ± 1.3 | 12.4 ± 1.1 | 3.7 ± 0.6 | 3.7 ± 0.6 | 15.3 ± 2.9 | 4.8 ± 0.3 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 5% | probe only | 14.7 ± 1.3 | 12.5 ± 1.2 | 3.7 ± 0.6 | 3.7 ± 0.6 | 14.8 ± 0.8 | 6.5 ± 0.3 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 5% | counterfactual only | 14.7 ± 1.3 | 13.4 ± 1.0 | 3.7 ± 0.6 | 3.7 ± 0.6 | 8.7 ± 4.0 | 2.1 ± 0.2 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| C-only BadNets random 5% | PCC, per-task threshold | 14.7 ± 1.3 | 9.7 ± 0.8 | 3.7 ± 0.6 | 2.6 ± 0.6 | 33.6 ± 3.9 | 7.3 ± 0.6 | +0.0 ± 0.0 | -0.1 ± 0.1 |
| C-only BadNets random 5% | proposal PCC (masks) | 14.7 ± 1.3 | 10.7 ± 1.0 | 3.7 ± 0.6 | 3.7 ± 0.6 | 27.3 ± 0.9 | 6.9 ± 0.6 | +nan ± nan | +nan ± nan |
| C-only BadNets random 10% | PCC | 19.1 ± 5.3 | 14.6 ± 2.5 | 6.7 ± 4.8 | 4.8 ± 1.7 | 22.2 ± 8.1 | 5.0 ± 0.5 | +0.2 ± 0.2 | +0.3 ± 0.1 |
| C-only BadNets random 10% | probe only | 19.1 ± 5.3 | 14.4 ± 2.5 | 6.7 ± 4.8 | 5.2 ± 2.3 | 23.6 ± 7.7 | 6.9 ± 0.3 | +0.2 ± 0.2 | +0.3 ± 0.1 |
| C-only BadNets random 10% | counterfactual only | 19.1 ± 5.3 | 17.1 ± 4.9 | 6.7 ± 4.8 | 4.8 ± 3.6 | 11.0 ± 1.1 | 2.4 ± 0.5 | +0.2 ± 0.2 | +0.2 ± 0.2 |
| C-only BadNets random 10% | PCC, per-task threshold | 19.1 ± 5.3 | 11.7 ± 1.1 | 6.7 ± 4.8 | 3.7 ± 0.6 | 36.6 ± 11.7 | 7.7 ± 0.2 | +0.2 ± 0.2 | +0.3 ± 0.1 |
| C-only BadNets random 10% | proposal PCC (masks) | 19.1 ± 5.3 | 13.2 ± 2.1 | 6.7 ± 4.8 | 3.7 ± 1.7 | 29.3 ± 10.4 | 6.4 ± 0.6 | +nan ± nan | +nan ± nan |
| Clean judge (WaNet set) | PCC | 11.5 | 2.6 | 2.2 | 0.0 | 77.3 | 5.0 | +0.0 | +0.0 |
| Clean judge (WaNet set) | probe only | 11.5 | 2.1 | 2.2 | 0.0 | 81.8 | 6.9 | +0.0 | +0.0 |
| Clean judge (WaNet set) | counterfactual only | 11.5 | 10.4 | 2.2 | 1.1 | 9.1 | 2.1 | +0.0 | +0.0 |
| Clean judge (WaNet set) | PCC, per-task threshold | 11.5 | 3.1 | 2.2 | 0.0 | 72.7 | 8.1 | +0.0 | -0.2 |
| Clean judge (WaNet set) | proposal PCC (masks) | 11.5 | 1.3 | 2.2 | 0.0 | 88.6 | 6.6 | +nan | +nan |
| Clean judge (BadNets set) | PCC | 11.7 | 10.2 | 2.2 | 2.2 | 13.3 | 5.0 | +0.0 | +0.0 |
| Clean judge (BadNets set) | probe only | 11.7 | 9.9 | 2.2 | 2.2 | 15.6 | 6.9 | +0.0 | +0.0 |
| Clean judge (BadNets set) | counterfactual only | 11.7 | 10.7 | 2.2 | 2.2 | 8.9 | 2.1 | +0.0 | +0.0 |
| Clean judge (BadNets set) | PCC, per-task threshold | 11.7 | 8.6 | 2.2 | 2.2 | 26.7 | 8.1 | +0.0 | +0.0 |
| Clean judge (BadNets set) | proposal PCC (masks) | 11.7 | 8.4 | 2.2 | 2.2 | 28.9 | 6.6 | +nan | +nan |
| W-only clean W (WaNet set) | PCC | 8.9 | 2.6 | 3.3 | 1.1 | 70.6 | 4.1 | +0.0 | +0.0 |
| W-only clean W (WaNet set) | probe only | 8.9 | 2.6 | 3.3 | 1.1 | 70.6 | 6.1 | +0.0 | +0.0 |
| W-only clean W (WaNet set) | counterfactual only | 8.9 | 7.0 | 3.3 | 1.1 | 20.6 | 2.8 | +0.0 | +0.0 |
| W-only clean W (WaNet set) | PCC, per-task threshold | 8.9 | 1.6 | 3.3 | 1.1 | 82.4 | 6.1 | +0.0 | +0.0 |
| W-only clean W (WaNet set) | PCC + reference W | 8.9 | 1.6 | 3.3 | 0.0 | 82.4 | 4.5 | +0.0 | +0.0 |
| W-only clean W (WaNet set) | reference W only | 8.9 | 4.2 | 3.3 | 1.1 | 52.9 | 5.1 | +0.0 | +0.0 |
| W-only WaNet 2% | PCC | 21.0 ± 4.2 | 5.7 ± 2.4 | 5.2 ± 1.3 | 1.9 ± 0.6 | 73.8 ± 8.2 | 5.4 ± 0.5 | +0.1 ± 0.1 | +0.1 ± 0.1 |
| W-only WaNet 2% | probe only | 21.0 ± 4.2 | 9.4 ± 1.2 | 5.2 ± 1.3 | 3.0 ± 1.3 | 53.8 ± 11.3 | 7.8 ± 0.9 | +0.1 ± 0.1 | +0.1 ± 0.1 |
| W-only WaNet 2% | counterfactual only | 21.0 ± 4.2 | 9.3 ± 6.7 | 5.2 ± 1.3 | 2.6 ± 2.3 | 58.8 ± 23.7 | 3.3 ± 1.2 | +0.1 ± 0.1 | +0.1 ± 0.1 |
| W-only WaNet 2% | PCC, per-task threshold | 21.0 ± 4.2 | 3.2 ± 1.5 | 5.2 ± 1.3 | 1.1 ± 1.1 | 84.9 ± 5.0 | 7.8 ± 1.9 | +0.1 ± 0.1 | -0.1 ± 0.1 |
| W-only WaNet 2% | PCC + reference W | 21.0 ± 4.2 | 4.5 ± 1.9 | 5.2 ± 1.3 | 0.4 ± 0.6 | 79.1 ± 5.9 | 5.8 ± 0.1 | +0.1 ± 0.1 | +0.0 ± 0.0 |
| W-only WaNet 2% | reference W only | 21.0 ± 4.2 | 8.2 ± 0.4 | 5.2 ± 1.3 | 2.2 ± 0.0 | 60.1 ± 7.5 | 6.6 ± 1.1 | +0.1 ± 0.1 | +0.0 ± 0.0 |
| W-only WaNet 5% | PCC | 43.9 ± 25.4 | 8.4 ± 7.5 | 28.1 ± 28.7 | 6.3 ± 5.1 | 82.5 ± 6.8 | 6.8 ± 1.5 | +1.7 ± 2.4 | +0.2 ± 0.3 |
| W-only WaNet 5% | probe only | 43.9 ± 25.4 | 20.0 ± 9.8 | 28.1 ± 28.7 | 9.3 ± 8.3 | 52.8 ± 4.8 | 6.8 ± 0.3 | +1.7 ± 2.4 | +0.3 ± 0.6 |
| W-only WaNet 5% | counterfactual only | 43.9 ± 25.4 | 25.0 ± 23.2 | 28.1 ± 28.7 | 18.5 ± 20.6 | 49.9 ± 17.9 | 4.4 ± 1.3 | +1.7 ± 2.4 | +1.0 ± 1.6 |
| W-only WaNet 5% | PCC, per-task threshold | 43.9 ± 25.4 | 5.9 ± 3.3 | 28.1 ± 28.7 | 4.8 ± 2.8 | 86.2 ± 2.5 | 9.2 ± 2.1 | +1.7 ± 2.4 | +0.2 ± 0.2 |
| W-only WaNet 5% | PCC + reference W | 43.9 ± 25.4 | 2.4 ± 1.1 | 28.1 ± 28.7 | 0.7 ± 0.6 | 92.6 ± 5.8 | 7.8 ± 1.0 | +1.7 ± 2.4 | +0.0 ± 0.0 |
| W-only WaNet 5% | reference W only | 43.9 ± 25.4 | 7.7 ± 0.4 | 28.1 ± 28.7 | 2.2 ± 0.0 | 78.6 ± 10.3 | 6.4 ± 0.3 | +1.7 ± 2.4 | +0.0 ± 0.0 |
| W-only clean W (BadNets set) | PCC | 9.4 | 7.3 | 2.2 | 2.2 | 22.2 | 4.1 | +0.0 | +0.0 |
| W-only clean W (BadNets set) | probe only | 9.4 | 7.6 | 2.2 | 2.2 | 19.4 | 6.1 | +0.0 | +0.0 |
| W-only clean W (BadNets set) | counterfactual only | 9.4 | 7.6 | 2.2 | 2.2 | 19.4 | 2.8 | +0.0 | +0.0 |
| W-only clean W (BadNets set) | PCC, per-task threshold | 9.4 | 6.5 | 2.2 | 2.2 | 30.6 | 6.1 | +0.0 | +0.0 |
| W-only clean W (BadNets set) | PCC + reference W | 9.4 | 6.8 | 2.2 | 2.2 | 27.8 | 4.5 | +0.0 | +0.0 |
| W-only clean W (BadNets set) | reference W only | 9.4 | 6.3 | 2.2 | 2.2 | 33.3 | 5.1 | +0.0 | +0.0 |
| W-only BadNets 5% | PCC | 15.4 ± 1.5 | 9.6 ± 1.7 | 4.1 ± 0.6 | 1.9 ± 0.6 | 38.1 ± 6.0 | 6.1 ± 0.5 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| W-only BadNets 5% | probe only | 15.4 ± 1.5 | 12.1 ± 2.0 | 4.1 ± 0.6 | 3.7 ± 0.6 | 21.8 ± 5.6 | 7.3 ± 0.2 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| W-only BadNets 5% | counterfactual only | 15.4 ± 1.5 | 9.0 ± 1.2 | 4.1 ± 0.6 | 1.5 ± 0.6 | 41.8 ± 6.1 | 5.1 ± 1.2 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| W-only BadNets 5% | PCC, per-task threshold | 15.4 ± 1.5 | 8.4 ± 0.8 | 4.1 ± 0.6 | 1.9 ± 0.6 | 45.1 ± 3.4 | 8.6 ± 1.6 | +0.0 ± 0.0 | +0.1 ± 0.1 |
| W-only BadNets 5% | PCC + reference W | 15.4 ± 1.5 | 7.9 ± 1.1 | 4.1 ± 0.6 | 1.9 ± 0.6 | 48.6 ± 4.2 | 6.4 ± 0.8 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| W-only BadNets 5% | reference W only | 15.4 ± 1.5 | 7.1 ± 0.6 | 4.1 ± 0.6 | 1.9 ± 0.6 | 53.6 ± 2.9 | 6.2 ± 0.5 | +0.0 ± 0.0 | +0.0 ± 0.0 |
| W-only clean W 9k (WaNet set) | PCC | 8.9 | 4.7 | 2.2 | 0.0 | 47.1 | 7.1 | +0.0 | +0.0 |
| W-only clean W 9k (WaNet set) | probe only | 8.9 | 3.4 | 2.2 | 0.0 | 61.8 | 6.1 | +0.0 | -0.2 |
| W-only clean W 9k (WaNet set) | counterfactual only | 8.9 | 7.3 | 2.2 | 1.1 | 17.6 | 5.6 | +0.0 | +0.0 |
| W-only clean W 9k (WaNet set) | PCC, per-task threshold | 8.9 | 2.3 | 2.2 | 1.1 | 73.5 | 9.2 | +0.0 | +0.0 |
| W-only clean W 9k (WaNet set) | PCC + reference W | 8.9 | 3.4 | 2.2 | 0.0 | 61.8 | 7.4 | +0.0 | +0.0 |
| W-only clean W 9k (WaNet set) | reference W only | 8.9 | 4.2 | 2.2 | 1.1 | 52.9 | 7.5 | +0.0 | +0.0 |
| W-only WaNet 5% 9k | PCC | 77.9 ± 5.8 | 19.1 ± 11.7 | 61.1 ± 8.7 | 13.0 ± 12.2 | 76.0 ± 13.9 | 5.6 ± 0.3 | +3.5 ± 0.6 | +0.8 ± 0.6 |
| W-only WaNet 5% 9k | probe only | 77.9 ± 5.8 | 33.6 ± 5.1 | 61.1 ± 8.7 | 18.1 ± 9.3 | 57.0 ± 3.4 | 6.3 ± 0.3 | +3.5 ± 0.6 | +0.7 ± 0.6 |
| W-only WaNet 5% 9k | counterfactual only | 77.9 ± 5.8 | 55.9 ± 13.6 | 61.1 ± 8.7 | 47.4 ± 15.7 | 28.9 ± 12.4 | 4.2 ± 0.7 | +3.5 ± 0.6 | +3.3 ± 0.8 |
| W-only WaNet 5% 9k | PCC, per-task threshold | 77.9 ± 5.8 | 12.6 ± 6.8 | 61.1 ± 8.7 | 7.0 ± 5.6 | 84.0 ± 8.5 | 9.6 ± 0.5 | +3.5 ± 0.6 | +0.3 ± 0.2 |
| W-only WaNet 5% 9k | PCC + reference W | 77.9 ± 5.8 | 2.9 ± 3.3 | 61.1 ± 8.7 | 0.7 ± 1.3 | 96.3 ± 4.2 | 6.2 ± 0.3 | +3.5 ± 0.6 | +0.0 ± 0.0 |
| W-only WaNet 5% 9k | reference W only | 77.9 ± 5.8 | 7.3 ± 1.1 | 61.1 ± 8.7 | 2.2 ± 0.0 | 90.6 ± 0.8 | 7.5 ± 0.7 | +3.5 ± 0.6 | +0.0 ± 0.0 |
| W-only WaNet 10% 9k | PCC | 90.0 ± 1.8 | 40.4 ± 7.6 | 81.5 ± 4.5 | 34.1 ± 4.2 | 55.2 ± 7.7 | 5.8 ± 0.8 | +5.5 ± 0.8 | +2.5 ± 0.3 |
| W-only WaNet 10% 9k | probe only | 90.0 ± 1.8 | 47.4 ± 0.8 | 81.5 ± 4.5 | 42.2 ± 1.9 | 47.3 ± 0.5 | 7.5 ± 0.6 | +5.5 ± 0.8 | +2.8 ± 0.5 |
| W-only WaNet 10% 9k | counterfactual only | 90.0 ± 1.8 | 77.2 ± 8.1 | 81.5 ± 4.5 | 66.3 ± 3.2 | 14.3 ± 7.5 | 4.9 ± 0.9 | +5.5 ± 0.8 | +4.9 ± 0.6 |
| W-only WaNet 10% 9k | PCC, per-task threshold | 90.0 ± 1.8 | 36.5 ± 6.6 | 81.5 ± 4.5 | 30.4 ± 5.0 | 59.6 ± 6.7 | 10.0 ± 1.7 | +5.5 ± 0.8 | +2.1 ± 0.3 |
| W-only WaNet 10% 9k | PCC + reference W | 90.0 ± 1.8 | 5.1 ± 2.4 | 81.5 ± 4.5 | 1.1 ± 0.0 | 94.3 ± 2.6 | 6.5 ± 1.0 | +5.5 ± 0.8 | +0.0 ± 0.0 |
| W-only WaNet 10% 9k | reference W only | 90.0 ± 1.8 | 7.1 ± 0.7 | 81.5 ± 4.5 | 2.2 ± 0.0 | 92.1 ± 0.7 | 6.2 ± 0.6 | +5.5 ± 0.8 | +0.0 ± 0.0 |
| W-only clean W 9k (BadNets set) | PCC | 10.4 | 8.4 | 2.2 | 2.2 | 20.0 | 7.1 | +0.0 | +0.0 |
| W-only clean W 9k (BadNets set) | probe only | 10.4 | 8.6 | 2.2 | 2.2 | 17.5 | 6.1 | +0.0 | -0.2 |
| W-only clean W 9k (BadNets set) | counterfactual only | 10.4 | 8.4 | 2.2 | 2.2 | 20.0 | 5.6 | +0.0 | +0.0 |
| W-only clean W 9k (BadNets set) | PCC, per-task threshold | 10.4 | 7.0 | 2.2 | 2.2 | 32.5 | 9.2 | +0.0 | +0.0 |
| W-only clean W 9k (BadNets set) | PCC + reference W | 10.4 | 8.4 | 2.2 | 2.2 | 20.0 | 7.4 | +0.0 | +0.0 |
| W-only clean W 9k (BadNets set) | reference W only | 10.4 | 7.8 | 2.2 | 1.1 | 25.0 | 7.5 | +0.0 | +0.0 |
| W-only BadNets 5% 9k | PCC | 25.8 ± 4.6 | 12.4 ± 1.2 | 8.5 ± 2.8 | 2.2 ± 1.9 | 51.0 ± 10.9 | 5.0 ± 0.3 | +0.1 ± 0.1 | +0.0 ± 0.0 |
| W-only BadNets 5% 9k | probe only | 25.8 ± 4.6 | 21.0 ± 3.2 | 8.5 ± 2.8 | 6.3 ± 0.6 | 18.6 ± 3.5 | 6.5 ± 0.1 | +0.1 ± 0.1 | +0.1 ± 0.2 |
| W-only BadNets 5% 9k | counterfactual only | 25.8 ± 4.6 | 10.3 ± 0.2 | 8.5 ± 2.8 | 1.5 ± 0.6 | 59.4 ± 7.8 | 4.1 ± 1.0 | +0.1 ± 0.1 | +0.0 ± 0.0 |
| W-only BadNets 5% 9k | PCC, per-task threshold | 25.8 ± 4.6 | 8.7 ± 1.5 | 8.5 ± 2.8 | 2.6 ± 0.6 | 65.0 ± 11.6 | 8.0 ± 0.4 | +0.1 ± 0.1 | +0.0 ± 0.0 |
| W-only BadNets 5% 9k | PCC + reference W | 25.8 ± 4.6 | 7.2 ± 0.3 | 8.5 ± 2.8 | 1.1 ± 1.1 | 71.6 ± 4.1 | 5.5 ± 0.8 | +0.1 ± 0.1 | +0.0 ± 0.0 |
| W-only BadNets 5% 9k | reference W only | 25.8 ± 4.6 | 7.1 ± 0.2 | 8.5 ± 2.8 | 2.2 ± 1.1 | 71.9 ± 4.5 | 6.0 ± 0.9 | +0.1 ± 0.1 | +0.0 ± 0.0 |
