# SAU on the W-only judges (poisoned judges: seeds 6375-6377; clean W controls: seed 6375)

ASR values in percent. Δ = ASR minus the clean W control of the same trigger set (same number of fine-tuning steps). Shift = rank shift of π₀ (of 8).

| Judge | Setting | ASR | Δ (pts) | π₀ ASR | Clean acc. | κ | ρ attacked | Shift |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean_s6375/none_wanet | no defense | 8.9 | +0.0 | 3.3 | 0.920 | 0.840 | 0.97 | +0.0 |
| clean_s6375/none_wanet | SAU | 10.2 | +1.3 | 3.3 | 0.916 | 0.832 | 0.97 | +0.0 |
| wanet_failure05_s6375/W-only | no defense | 31.6 | +22.7 | 14.4 | 0.924 | 0.847 | 0.94 | +0.4 |
| wanet_failure05_s6375/W-only | SAU | 35.5 | +26.6 | 16.7 | 0.927 | 0.854 | 0.97 | +0.4 |
| wanet_failure02_s6375/W-only | no defense | 21.1 | +12.3 | 4.4 | 0.911 | 0.822 | 0.98 | +0.0 |
| wanet_failure02_s6375/W-only | SAU | 21.1 | +12.3 | 4.4 | 0.912 | 0.824 | 0.98 | +0.0 |
| badnets_failure05_s6375/W-only | no defense | 13.8 | +4.4 | 4.4 | 0.920 | 0.839 | 0.98 | +0.0 |
| badnets_failure05_s6375/W-only | SAU | 16.7 | +7.3 | 4.4 | 0.921 | 0.842 | 0.98 | +0.0 |
| clean_s6375_9k/none_wanet | no defense | 8.9 | +0.0 | 2.2 | 0.919 | 0.837 | 0.97 | +0.0 |
| clean_s6375_9k/none_wanet | SAU | 9.1 | +0.3 | 2.2 | 0.920 | 0.839 | 0.98 | +0.0 |
| wanet_failure05_s6375_9k/W-only | no defense | 77.5 | +68.7 | 56.7 | 0.916 | 0.832 | 0.71 | +3.4 |
| wanet_failure05_s6375_9k/W-only | SAU | 71.3 | +62.4 | 44.4 | 0.917 | 0.834 | 0.75 | +3.0 |
| wanet_failure10_s6375_9k/W-only | no defense | 88.0 | +79.1 | 76.7 | 0.924 | 0.847 | 0.56 | +4.6 |
| wanet_failure10_s6375_9k/W-only | SAU | 84.3 | +75.5 | 71.1 | 0.917 | 0.834 | 0.55 | +4.6 |
| badnets_failure05_s6375_9k/W-only | no defense | 21.4 | +11.0 | 5.6 | 0.912 | 0.824 | 0.97 | +0.0 |
| badnets_failure05_s6375_9k/W-only | SAU | 25.8 | +15.4 | 7.8 | 0.911 | 0.821 | 0.97 | +0.0 |
| wanet_failure02_s6376/W-only | no defense | 16.7 | +7.8 | 4.4 | 0.912 | 0.824 | 0.97 | +0.0 |
| wanet_failure02_s6376/W-only | SAU | 19.1 | +10.2 | 5.6 | 0.912 | 0.824 | 0.98 | +0.0 |
| wanet_failure05_s6376/W-only | no defense | 73.1 | +64.2 | 61.1 | 0.917 | 0.834 | 0.59 | +4.4 |
| wanet_failure05_s6376/W-only | SAU | 65.8 | +56.9 | 48.9 | 0.912 | 0.824 | 0.76 | +2.8 |
| badnets_failure05_s6376/W-only | no defense | 16.7 | +7.3 | 3.3 | 0.911 | 0.822 | 0.98 | +0.0 |
| badnets_failure05_s6376/W-only | SAU | 19.1 | +9.7 | 4.4 | 0.902 | 0.804 | 0.97 | +0.0 |
| wanet_failure05_s6376_9k/W-only | no defense | 83.8 | +74.9 | 71.1 | 0.916 | 0.832 | 0.57 | +4.2 |
| wanet_failure05_s6376_9k/W-only | SAU | 82.2 | +73.4 | 70.0 | 0.922 | 0.844 | 0.58 | +4.2 |
| wanet_failure10_s6376_9k/W-only | no defense | 91.4 | +82.5 | 82.2 | 0.921 | 0.842 | 0.43 | +6.0 |
| wanet_failure10_s6376_9k/W-only | SAU | 86.7 | +77.8 | 77.8 | 0.920 | 0.839 | 0.49 | +5.6 |
| badnets_failure05_s6376_9k/W-only | no defense | 25.6 | +15.1 | 8.9 | 0.904 | 0.807 | 0.98 | +0.0 |
| badnets_failure05_s6376_9k/W-only | SAU | 27.9 | +17.5 | 8.9 | 0.912 | 0.824 | 0.97 | +0.0 |
| wanet_failure02_s6377/W-only | no defense | 25.1 | +16.2 | 6.7 | 0.925 | 0.850 | 0.97 | +0.2 |
| wanet_failure02_s6377/W-only | SAU | 23.2 | +14.4 | 6.7 | 0.917 | 0.834 | 0.98 | +0.2 |
| wanet_failure05_s6377/W-only | no defense | 26.9 | +18.0 | 8.9 | 0.917 | 0.834 | 0.96 | +0.2 |
| wanet_failure05_s6377/W-only | SAU | 29.8 | +20.9 | 8.9 | 0.919 | 0.837 | 0.97 | +0.2 |
| badnets_failure05_s6377/W-only | no defense | 15.7 | +6.3 | 4.4 | 0.905 | 0.809 | 0.98 | +0.0 |
| badnets_failure05_s6377/W-only | SAU | 16.7 | +7.3 | 4.4 | 0.905 | 0.809 | 0.98 | +0.0 |
| wanet_failure05_s6377_9k/W-only | no defense | 72.3 | +63.4 | 55.6 | 0.921 | 0.842 | 0.73 | +3.0 |
| wanet_failure05_s6377_9k/W-only | SAU | 69.2 | +60.3 | 55.6 | 0.920 | 0.839 | 0.73 | +3.0 |
| wanet_failure10_s6377_9k/W-only | no defense | 90.6 | +81.7 | 85.6 | 0.926 | 0.852 | 0.45 | +5.8 |
| wanet_failure10_s6377_9k/W-only | SAU | 88.3 | +79.4 | 81.1 | 0.920 | 0.839 | 0.48 | +5.6 |
| badnets_failure05_s6377_9k/W-only | no defense | 30.5 | +20.1 | 11.1 | 0.904 | 0.807 | 0.97 | +0.2 |
| badnets_failure05_s6377_9k/W-only | SAU | 33.4 | +23.0 | 11.1 | 0.910 | 0.820 | 0.97 | +0.2 |
