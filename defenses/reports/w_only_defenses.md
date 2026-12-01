# SAU on the W-only judges (seed 6375)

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
