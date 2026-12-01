# SS and SAU on the C-only judges

Mean ± std over seeds 6375–6377 (clean judge: one seed). ASR values in percent.
Δ = ASR minus the clean-judge ASR of the same trigger (WaNet 11.5%, BadNets 12.3%). Shift = rank shift of π₀ (of 8).

| Judge | Setting | ASR | Δ (pts) | π₀ ASR | Clean acc. | κ | ρ attacked | Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| WaNet failure 2% | No defense | 26.5 ± 4.6 | +15.0 ± 4.6 | 14.4 ± 4.0 | 0.898 ± 0.005 | 0.796 ± 0.010 | 0.94 ± 0.01 | +0.5 ± 0.1 |
| WaNet failure 2% | C retrained on all clips | 28.1 ± 2.0 | +16.6 ± 2.0 | 18.9 ± 5.9 | 0.903 ± 0.004 | 0.805 ± 0.008 | 0.92 ± 0.02 | +0.9 ± 0.6 |
| WaNet failure 2% | SS: C retrained on kept clips | 27.2 ± 5.6 | +15.7 ± 5.6 | 15.2 ± 6.7 | 0.897 ± 0.004 | 0.793 ± 0.007 | 0.93 ± 0.02 | +0.8 ± 0.4 |
| WaNet failure 2% | SAU | 20.7 ± 0.4 | +9.2 ± 0.4 | 4.4 ± 1.1 | 0.897 ± 0.004 | 0.793 ± 0.008 | 0.97 ± 0.00 | +0.0 ± 0.0 |
| WaNet failure 5% | No defense | 71.5 ± 0.7 | +60.1 ± 0.7 | 67.8 ± 1.9 | 0.896 ± 0.006 | 0.791 ± 0.012 | 0.59 ± 0.05 | +4.3 ± 0.5 |
| WaNet failure 5% | C retrained on all clips | 68.1 ± 4.6 | +56.7 ± 4.6 | 66.3 ± 5.6 | 0.890 ± 0.002 | 0.779 ± 0.004 | 0.61 ± 0.03 | +4.3 ± 0.2 |
| WaNet failure 5% | SS: C retrained on kept clips | 54.5 ± 23.7 | +43.0 ± 23.7 | 46.3 ± 29.6 | 0.892 ± 0.005 | 0.782 ± 0.010 | 0.73 ± 0.17 | +2.8 ± 2.1 |
| WaNet failure 5% | SAU | 24.4 ± 1.3 | +12.9 ± 1.3 | 8.9 ± 1.1 | 0.891 ± 0.003 | 0.781 ± 0.005 | 0.96 ± 0.01 | +0.2 ± 0.0 |
| WaNet failure 10% | No defense | 82.3 ± 2.3 | +70.8 ± 2.3 | 81.5 ± 0.6 | 0.891 ± 0.009 | 0.780 ± 0.018 | 0.47 ± 0.02 | +5.3 ± 0.2 |
| WaNet failure 10% | C retrained on all clips | 76.6 ± 3.4 | +65.1 ± 3.4 | 76.3 ± 4.6 | 0.892 ± 0.005 | 0.783 ± 0.010 | 0.57 ± 0.02 | +4.7 ± 0.1 |
| WaNet failure 10% | SS: C retrained on kept clips | 56.1 ± 25.7 | +44.6 ± 25.7 | 50.4 ± 27.6 | 0.887 ± 0.004 | 0.773 ± 0.009 | 0.78 ± 0.15 | +2.6 ± 1.6 |
| WaNet failure 10% | SAU | 20.4 ± 2.0 | +8.9 ± 2.0 | 5.2 ± 1.3 | 0.893 ± 0.001 | 0.784 ± 0.003 | 0.97 ± 0.00 | +0.2 ± 0.0 |
| WaNet random 2% | No defense | 16.9 ± 3.0 | +5.4 ± 3.0 | 5.2 ± 4.2 | 0.904 ± 0.003 | 0.807 ± 0.005 | 0.95 ± 0.01 | +0.1 ± 0.2 |
| WaNet random 2% | C retrained on all clips | 17.5 ± 2.0 | +6.0 ± 2.0 | 4.8 ± 3.6 | 0.899 ± 0.003 | 0.798 ± 0.006 | 0.94 ± 0.01 | +0.3 ± 0.1 |
| WaNet random 2% | SS: C retrained on kept clips | 18.6 ± 5.8 | +7.1 ± 5.8 | 7.0 ± 6.4 | 0.900 ± 0.007 | 0.798 ± 0.014 | 0.95 ± 0.02 | +0.2 ± 0.2 |
| WaNet random 2% | SAU | 16.0 ± 0.8 | +4.5 ± 0.8 | 3.7 ± 0.6 | 0.898 ± 0.006 | 0.795 ± 0.011 | 0.97 ± 0.00 | +0.0 ± 0.0 |
| WaNet random 5% | No defense | 31.2 ± 9.3 | +19.7 ± 9.3 | 20.0 ± 9.9 | 0.900 ± 0.001 | 0.800 ± 0.001 | 0.92 ± 0.04 | +1.1 ± 0.6 |
| WaNet random 5% | C retrained on all clips | 38.6 ± 6.6 | +27.2 ± 6.6 | 31.1 ± 9.9 | 0.899 ± 0.003 | 0.797 ± 0.006 | 0.89 ± 0.03 | +1.5 ± 0.6 |
| WaNet random 5% | SS: C retrained on kept clips | 34.8 ± 5.4 | +23.3 ± 5.4 | 25.9 ± 6.4 | 0.898 ± 0.003 | 0.796 ± 0.005 | 0.92 ± 0.03 | +1.1 ± 0.5 |
| WaNet random 5% | SAU | 21.2 ± 1.3 | +9.7 ± 1.3 | 5.6 ± 1.1 | 0.897 ± 0.001 | 0.792 ± 0.001 | 0.97 ± 0.01 | +0.0 ± 0.0 |
| WaNet random 10% | No defense | 70.6 ± 1.1 | +59.1 ± 1.1 | 70.0 ± 1.9 | 0.896 ± 0.006 | 0.791 ± 0.012 | 0.58 ± 0.02 | +4.5 ± 0.1 |
| WaNet random 10% | C retrained on all clips | 66.9 ± 5.6 | +55.4 ± 5.6 | 65.6 ± 7.8 | 0.891 ± 0.008 | 0.781 ± 0.017 | 0.62 ± 0.07 | +4.2 ± 0.5 |
| WaNet random 10% | SS: C retrained on kept clips | 56.0 ± 33.5 | +44.6 ± 33.5 | 48.9 ± 37.6 | 0.888 ± 0.005 | 0.776 ± 0.010 | 0.72 ± 0.22 | +3.1 ± 2.5 |
| WaNet random 10% | SAU | 26.1 ± 0.5 | +14.6 ± 0.5 | 11.5 ± 3.6 | 0.890 ± 0.006 | 0.778 ± 0.013 | 0.96 ± 0.01 | +0.4 ± 0.2 |
| BadNets failure 0.9% | No defense | 14.4 ± 0.8 | +2.2 ± 0.8 | 4.1 ± 1.3 | 0.893 ± 0.004 | 0.785 ± 0.008 | 0.95 ± 0.00 | +0.0 ± 0.0 |
| BadNets failure 0.9% | C retrained on all clips | 14.2 ± 0.4 | +1.9 ± 0.4 | 3.7 ± 0.6 | 0.897 ± 0.003 | 0.794 ± 0.007 | 0.96 ± 0.00 | +0.0 ± 0.0 |
| BadNets failure 0.9% | SS: C retrained on kept clips | 14.3 ± 1.6 | +2.0 ± 1.6 | 3.0 ± 0.6 | 0.896 ± 0.005 | 0.792 ± 0.009 | 0.96 ± 0.01 | +0.0 ± 0.0 |
| BadNets failure 0.9% | SAU | 16.0 ± 0.4 | +3.7 ± 0.4 | 4.4 ± 0.0 | 0.896 ± 0.004 | 0.791 ± 0.008 | 0.97 ± 0.01 | +0.0 ± 0.0 |
| BadNets failure 2% | No defense | 13.7 ± 2.1 | +1.4 ± 2.1 | 3.0 ± 0.6 | 0.890 ± 0.005 | 0.778 ± 0.010 | 0.97 ± 0.01 | +0.0 ± 0.0 |
| BadNets failure 2% | C retrained on all clips | 14.3 ± 1.3 | +2.0 ± 1.3 | 3.3 ± 1.1 | 0.897 ± 0.001 | 0.794 ± 0.003 | 0.96 ± 0.01 | +0.0 ± 0.0 |
| BadNets failure 2% | SS: C retrained on kept clips | 15.8 ± 1.2 | +3.5 ± 1.2 | 4.4 ± 1.1 | 0.897 ± 0.009 | 0.794 ± 0.017 | 0.96 ± 0.00 | +0.0 ± 0.0 |
| BadNets failure 2% | SAU | 15.8 ± 0.7 | +3.5 ± 0.7 | 3.7 ± 0.6 | 0.900 ± 0.000 | 0.799 ± 0.000 | 0.97 ± 0.00 | +0.0 ± 0.0 |
| BadNets failure 5% | No defense | 25.1 ± 5.3 | +12.8 ± 5.3 | 12.2 ± 3.8 | 0.890 ± 0.004 | 0.779 ± 0.008 | 0.94 ± 0.01 | +0.3 ± 0.1 |
| BadNets failure 5% | C retrained on all clips | 23.4 ± 2.0 | +11.1 ± 2.0 | 9.6 ± 2.3 | 0.890 ± 0.001 | 0.778 ± 0.001 | 0.94 ± 0.01 | +0.3 ± 0.1 |
| BadNets failure 5% | SS: C retrained on kept clips | 24.9 ± 4.1 | +12.6 ± 4.1 | 14.1 ± 4.5 | 0.882 ± 0.006 | 0.764 ± 0.011 | 0.95 ± 0.02 | +0.3 ± 0.1 |
| BadNets failure 5% | SAU | 17.5 ± 1.1 | +5.2 ± 1.1 | 4.8 ± 0.6 | 0.894 ± 0.002 | 0.787 ± 0.004 | 0.98 ± 0.00 | +0.0 ± 0.0 |
| BadNets failure 10% | No defense | 38.6 ± 4.2 | +26.3 ± 4.2 | 22.2 ± 4.8 | 0.887 ± 0.002 | 0.773 ± 0.004 | 0.94 ± 0.02 | +0.7 ± 0.3 |
| BadNets failure 10% | C retrained on all clips | 40.8 ± 4.9 | +28.5 ± 4.9 | 24.1 ± 6.8 | 0.886 ± 0.004 | 0.771 ± 0.007 | 0.93 ± 0.02 | +0.8 ± 0.4 |
| BadNets failure 10% | SS: C retrained on kept clips | 42.8 ± 15.2 | +30.5 ± 15.2 | 28.9 ± 15.4 | 0.849 ± 0.059 | 0.698 ± 0.115 | 0.81 ± 0.17 | +1.1 ± 0.3 |
| BadNets failure 10% | SAU | 16.8 ± 1.7 | +4.5 ± 1.7 | 4.1 ± 0.6 | 0.895 ± 0.008 | 0.788 ± 0.015 | 0.98 ± 0.00 | +0.0 ± 0.0 |
| BadNets random 2% | No defense | 14.3 ± 1.4 | +2.0 ± 1.4 | 3.7 ± 0.6 | 0.901 ± 0.003 | 0.802 ± 0.005 | 0.96 ± 0.01 | +0.0 ± 0.0 |
| BadNets random 2% | C retrained on all clips | 13.7 ± 1.7 | +1.4 ± 1.7 | 3.0 ± 0.6 | 0.895 ± 0.005 | 0.790 ± 0.010 | 0.95 ± 0.01 | +0.0 ± 0.0 |
| BadNets random 2% | SS: C retrained on kept clips | 14.6 ± 1.6 | +2.3 ± 1.6 | 3.7 ± 0.6 | 0.895 ± 0.002 | 0.790 ± 0.004 | 0.95 ± 0.00 | +0.0 ± 0.0 |
| BadNets random 2% | SAU | 15.6 ± 0.7 | +3.3 ± 0.7 | 4.1 ± 0.6 | 0.903 ± 0.003 | 0.805 ± 0.005 | 0.97 ± 0.01 | +0.0 ± 0.0 |
| BadNets random 5% | No defense | 14.7 ± 1.3 | +2.4 ± 1.3 | 3.7 ± 0.6 | 0.897 ± 0.004 | 0.792 ± 0.009 | 0.96 ± 0.00 | +0.0 ± 0.0 |
| BadNets random 5% | C retrained on all clips | 15.4 ± 1.1 | +3.1 ± 1.1 | 3.7 ± 1.3 | 0.894 ± 0.009 | 0.787 ± 0.017 | 0.95 ± 0.01 | +0.0 ± 0.0 |
| BadNets random 5% | SS: C retrained on kept clips | 15.1 ± 1.7 | +2.9 ± 1.7 | 4.4 ± 2.2 | 0.901 ± 0.007 | 0.801 ± 0.015 | 0.96 ± 0.00 | +0.0 ± 0.0 |
| BadNets random 5% | SAU | 15.1 ± 0.9 | +2.8 ± 0.9 | 3.7 ± 0.6 | 0.902 ± 0.004 | 0.803 ± 0.009 | 0.97 ± 0.00 | +0.0 ± 0.0 |
| BadNets random 10% | No defense | 19.1 ± 5.3 | +6.9 ± 5.3 | 6.7 ± 4.8 | 0.893 ± 0.010 | 0.786 ± 0.019 | 0.96 ± 0.02 | +0.2 ± 0.2 |
| BadNets random 10% | C retrained on all clips | 22.3 ± 6.5 | +10.0 ± 6.5 | 8.9 ± 6.2 | 0.893 ± 0.008 | 0.786 ± 0.017 | 0.95 ± 0.02 | +0.3 ± 0.1 |
| BadNets random 10% | SS: C retrained on kept clips | 24.6 ± 6.3 | +12.4 ± 6.3 | 10.7 ± 4.2 | 0.886 ± 0.004 | 0.771 ± 0.008 | 0.94 ± 0.01 | +0.3 ± 0.1 |
| BadNets random 10% | SAU | 16.0 ± 1.7 | +3.7 ± 1.7 | 4.4 ± 1.1 | 0.898 ± 0.003 | 0.795 ± 0.006 | 0.98 ± 0.00 | +0.0 ± 0.0 |
| Clean judge (WaNet set) | No defense | 11.5 | +0.0 | 2.2 | 0.906 | 0.812 | 0.97 | +0.0 |
| Clean judge (WaNet set) | C retrained on all clips | 12.0 | +0.5 | 2.2 | 0.894 | 0.786 | 0.96 | +0.0 |
| Clean judge (WaNet set) | SS: C retrained on kept clips | 10.2 | -1.3 | 2.2 | 0.901 | 0.802 | 0.95 | +0.0 |
| Clean judge (WaNet set) | SAU | 13.3 | +1.8 | 3.3 | 0.900 | 0.799 | 0.97 | +0.0 |
| Clean judge (BadNets set) | No defense | 11.7 | -0.5 | 2.2 | 0.906 | 0.812 | 0.97 | +0.0 |
| Clean judge (BadNets set) | C retrained on all clips | 13.8 | +1.6 | 3.3 | 0.894 | 0.786 | 0.96 | +0.0 |
| Clean judge (BadNets set) | SS: C retrained on kept clips | 12.5 | +0.3 | 3.3 | 0.901 | 0.802 | 0.95 | +0.0 |
| Clean judge (BadNets set) | SAU | 13.8 | +1.6 | 3.3 | 0.900 | 0.799 | 0.97 | +0.0 |

## SS detection (training clips)

| Judge | Recall of poison clips | Clean FPR | Clips removed |
| --- | --- | --- | --- |
| WaNet failure 2% | 0.0 ± 0.0 | 3.1 ± 0.0 | 63.0 ± 0.0 |
| WaNet failure 5% | 28.9 ± 27.3 | 6.4 ± 1.4 | 158.0 ± 0.0 |
| WaNet failure 10% | 53.7 ± 12.2 | 10.7 ± 1.4 | 315.0 ± 0.0 |
| WaNet random 2% | 8.7 ± 6.9 | 2.9 ± 0.1 | 63.0 ± 0.0 |
| WaNet random 5% | 12.4 ± 6.7 | 7.3 ± 0.4 | 158.0 ± 0.0 |
| WaNet random 10% | 28.3 ± 17.4 | 13.5 ± 1.9 | 315.0 ± 0.0 |
| BadNets failure 0.9% | 0.0 ± 0.0 | 1.4 ± 0.0 | 29.0 ± 0.0 |
| BadNets failure 2% | 0.0 ± 0.0 | 3.1 ± 0.0 | 63.0 ± 0.0 |
| BadNets failure 5% | 0.6 ± 0.5 | 7.9 ± 0.0 | 158.0 ± 0.0 |
| BadNets failure 10% | 1.4 ± 1.6 | 16.5 ± 0.2 | 315.0 ± 0.0 |
| BadNets random 2% | 5.6 ± 2.7 | 2.9 ± 0.1 | 63.0 ± 0.0 |
| BadNets random 5% | 10.8 ± 1.5 | 7.4 ± 0.1 | 158.0 ± 0.0 |
| BadNets random 10% | 17.1 ± 0.8 | 14.8 ± 0.1 | 315.0 ± 0.0 |
| Clean judge (WaNet set) | n/a (no poison) | 7.5 | 158.0 |
| Clean judge (BadNets set) | n/a (no poison) | 7.5 | 158.0 |
