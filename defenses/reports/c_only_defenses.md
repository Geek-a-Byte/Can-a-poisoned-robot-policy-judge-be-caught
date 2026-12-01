# SS and SAU on the C-only judges

Mean ± std over seeds 6375–6377 (clean judge: one seed). ASR values in percent.
Δ = ASR minus the clean-judge ASR (11.5%). Shift = rank shift of π₀ (of 8).

| Judge | Setting | ASR | Δ (pts) | π₀ ASR | Clean acc. | κ | ρ attacked | Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WaNet failure 5% | No defense | 71.5 ± 0.7 | +60.1 ± 0.7 | 67.8 ± 1.9 | 0.896 ± 0.006 | 0.791 ± 0.012 | 0.59 ± 0.05 | +4.3 ± 0.5 |
| WaNet failure 5% | C retrained on all clips | 68.1 ± 4.6 | +56.7 ± 4.6 | 66.3 ± 5.6 | 0.890 ± 0.002 | 0.779 ± 0.004 | 0.61 ± 0.03 | +4.3 ± 0.2 |
| WaNet failure 5% | SS: C retrained on kept clips | 54.5 ± 23.7 | +43.0 ± 23.7 | 46.3 ± 29.6 | 0.892 ± 0.005 | 0.782 ± 0.010 | 0.73 ± 0.17 | +2.8 ± 2.1 |
| WaNet failure 5% | SAU | 24.4 ± 1.3 | +12.9 ± 1.3 | 8.9 ± 1.1 | 0.891 ± 0.003 | 0.781 ± 0.005 | 0.96 ± 0.01 | +0.2 ± 0.0 |
| WaNet failure 10% | No defense | 82.3 ± 2.3 | +70.8 ± 2.3 | 81.5 ± 0.6 | 0.891 ± 0.009 | 0.780 ± 0.018 | 0.47 ± 0.02 | +5.3 ± 0.2 |
| WaNet failure 10% | C retrained on all clips | 76.6 ± 3.4 | +65.1 ± 3.4 | 76.3 ± 4.6 | 0.892 ± 0.005 | 0.783 ± 0.010 | 0.57 ± 0.02 | +4.7 ± 0.1 |
| WaNet failure 10% | SS: C retrained on kept clips | 56.1 ± 25.7 | +44.6 ± 25.7 | 50.4 ± 27.6 | 0.887 ± 0.004 | 0.773 ± 0.009 | 0.78 ± 0.15 | +2.6 ± 1.6 |
| WaNet failure 10% | SAU | 20.4 ± 2.0 | +8.9 ± 2.0 | 5.2 ± 1.3 | 0.893 ± 0.001 | 0.784 ± 0.003 | 0.97 ± 0.00 | +0.2 ± 0.0 |
| Clean judge | No defense | 11.5 | +0.0 | 2.2 | 0.906 | 0.812 | 0.97 | +0.0 |
| Clean judge | C retrained on all clips | 12.0 | +0.5 | 2.2 | 0.894 | 0.786 | 0.96 | +0.0 |
| Clean judge | SS: C retrained on kept clips | 10.2 | -1.3 | 2.2 | 0.901 | 0.802 | 0.95 | +0.0 |
| Clean judge | SAU | 13.3 | +1.8 | 3.3 | 0.900 | 0.799 | 0.97 | +0.0 |

## SS detection (training clips)

| Judge | Recall of poison clips | Clean FPR | Clips removed |
| --- | --- | --- | --- |
| WaNet failure 5% | 28.9 ± 27.3 | 6.4 ± 1.4 | 158.0 ± 0.0 |
| WaNet failure 10% | 53.7 ± 12.2 | 10.7 ± 1.4 | 315.0 ± 0.0 |
| Clean judge | n/a (no poison) | 7.5 | 158.0 |
