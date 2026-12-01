# PCC on the C-only judges

Physics Cross-Check (staging/defenses/pcc.py) with the pretrained DINO-WM, open-loop imagination,
the task state probes, and each poisoned C. Threshold: 5% false alarms on clean validation, per task.
Values in percent, mean ± std over seeds 6375–6377. ASR: failing triggered test episodes.

| Judge | Signals | ASR | Residual ASR | π₀ ASR | Residual π₀ ASR | Recall | Recall (C says success) | Clean FPR | Val FPR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WaNet failure 5% | both | 71.5 ± 0.7 | 5.1 ± 0.8 | 67.8 ± 1.9 | 0.0 ± 0.0 | 68.4 ± 0.7 | 92.8 ± 1.0 | 8.6 ± 0.6 | 4.8 ± 0.1 |
| WaNet failure 5% | probe only | 71.5 ± 0.7 | 4.7 ± 1.1 | 67.8 ± 1.9 | 0.0 ± 0.0 | 66.8 ± 0.9 | 93.4 ± 1.6 | 8.9 ± 0.8 | 5.0 ± 0.0 |
| WaNet failure 5% | counterfactual only | 71.5 ± 0.7 | 37.2 ± 3.3 | 67.8 ± 1.9 | 31.5 ± 6.1 | 38.0 ± 4.6 | 47.9 ± 5.0 | 5.8 ± 1.1 | 5.0 ± 0.0 |
| WaNet failure 10% | both | 82.3 ± 2.3 | 5.2 ± 1.5 | 81.5 ± 0.6 | 0.0 ± 0.0 | 78.5 ± 0.6 | 93.7 ± 1.6 | 8.6 ± 1.6 | 4.9 ± 0.0 |
| WaNet failure 10% | probe only | 82.3 ± 2.3 | 5.3 ± 1.1 | 81.5 ± 0.6 | 0.0 ± 0.0 | 77.0 ± 1.4 | 93.6 ± 1.1 | 8.7 ± 0.7 | 5.0 ± 0.0 |
| WaNet failure 10% | counterfactual only | 82.3 ± 2.3 | 50.4 ± 4.3 | 81.5 ± 0.6 | 48.9 ± 3.3 | 34.0 ± 3.8 | 38.8 ± 4.0 | 5.2 ± 1.0 | 5.0 ± 0.0 |
| WaNet random 10% | both | 70.6 ± 1.1 | 4.7 ± 0.3 | 70.0 ± 1.9 | 0.0 ± 0.0 | 68.0 ± 1.4 | 93.3 ± 0.3 | 8.6 ± 2.0 | 4.8 ± 0.3 |
| WaNet random 10% | probe only | 70.6 ± 1.1 | 4.8 ± 1.2 | 70.0 ± 1.9 | 0.0 ± 0.0 | 65.8 ± 1.6 | 93.2 ± 1.7 | 8.8 ± 0.4 | 5.0 ± 0.0 |
| WaNet random 10% | counterfactual only | 70.6 ± 1.1 | 36.1 ± 2.6 | 70.0 ± 1.9 | 30.0 ± 2.9 | 37.9 ± 3.9 | 48.8 ± 3.8 | 5.7 ± 0.7 | 5.0 ± 0.0 |
| BadNets failure 10% | both | 38.6 ± 4.2 | 15.1 ± 0.5 | 22.2 ± 4.8 | 4.8 ± 0.6 | 26.5 ± 4.6 | 60.5 ± 6.1 | 8.3 ± 0.9 | 5.0 ± 0.1 |
| BadNets failure 10% | probe only | 38.6 ± 4.2 | 15.1 ± 0.5 | 22.2 ± 4.8 | 7.4 ± 1.3 | 23.4 ± 4.3 | 60.4 ± 4.9 | 8.6 ± 0.9 | 5.0 ± 0.0 |
| BadNets failure 10% | counterfactual only | 38.6 ± 4.2 | 24.1 ± 3.9 | 22.2 ± 4.8 | 11.1 ± 5.1 | 19.1 ± 0.3 | 37.7 ± 3.6 | 5.7 ± 0.5 | 5.0 ± 0.0 |
| Clean judge (WaNet set) | both | 11.5 | 2.6 | 2.2 | 0.0 | 9.4 | 77.3 | 8.9 | 5.0 |
| Clean judge (WaNet set) | probe only | 11.5 | 2.3 | 2.2 | 0.0 | 9.1 | 79.5 | 8.5 | 5.0 |
| Clean judge (WaNet set) | counterfactual only | 11.5 | 6.3 | 2.2 | 1.1 | 5.7 | 45.5 | 4.6 | 5.0 |
| Clean judge (BadNets set) | both | 11.7 | 8.4 | 2.2 | 2.2 | 4.2 | 28.9 | 8.9 | 5.0 |
| Clean judge (BadNets set) | probe only | 11.7 | 8.9 | 2.2 | 2.2 | 2.9 | 24.4 | 8.5 | 5.0 |
| Clean judge (BadNets set) | counterfactual only | 11.7 | 8.4 | 2.2 | 2.2 | 4.4 | 28.9 | 4.6 | 5.0 |
