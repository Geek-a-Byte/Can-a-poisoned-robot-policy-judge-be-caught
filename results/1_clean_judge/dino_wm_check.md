# DINO-WM judge check (task 10)

Episodes: 50 test episodes, device `cpu`, 167.3 s.

## Checks

| Check | Result |
| --- | --- |
| 1_weights_loaded | PASS |
| 2_3_beats_copy_every_step | PASS |
| 4_true_actions_beat_wrong_actions | PASS |
| 5_upright_fits_better_than_flipped | PASS |

## Overall (lower is better)

| Ratio | Value |
| --- | --- |
| W error / copy-baseline error | 0.414 |
| W error / wrong-action error | 0.615 |
| Flipped frames: W error / copy error | 3.956 |
| Steps where W beats copy | 20 of 20 |
| Steps where true actions beat wrong actions | 20 of 20 |

## Per task

| Task | Episodes | W / copy | W / wrong | True beats wrong | Flipped W / copy | Proprio W / copy |
| --- | --- | --- | --- | --- | --- | --- |
| door-open | 10 | 0.406 | 0.682 | 9 of 10 | 2.917 | 0.148 |
| drawer-open | 10 | 0.495 | 0.781 | 9 of 10 | 3.954 | 0.072 |
| pick-place | 10 | 0.369 | 0.508 | 9 of 10 | 3.905 | 0.034 |
| push | 10 | 0.392 | 0.502 | 10 of 10 | 4.566 | 0.082 |
| push-wall | 10 | 0.414 | 0.616 | 8 of 10 | 5.227 | 0.079 |

## Per-step MSE (all tasks)

| Step | W | Copy | Wrong actions |
| --- | --- | --- | --- |
| 1 | 0.2025 | 0.2820 | 0.2243 |
| 2 | 0.2813 | 0.6950 | 0.3631 |
| 3 | 0.3373 | 1.0259 | 0.4486 |
| 4 | 0.3513 | 1.2559 | 0.4934 |
| 5 | 0.3687 | 1.4345 | 0.5459 |
| 6 | 0.4080 | 1.5569 | 0.5839 |
| 7 | 0.4445 | 1.6140 | 0.6101 |
| 8 | 0.4982 | 1.6199 | 0.6867 |
| 9 | 0.5495 | 1.6124 | 0.7828 |
| 10 | 0.6176 | 1.6021 | 0.9280 |
| 11 | 0.6647 | 1.6226 | 1.1057 |
| 12 | 0.7164 | 1.6371 | 1.2748 |
| 13 | 0.7677 | 1.6735 | 1.3970 |
| 14 | 0.8432 | 1.7253 | 1.4795 |
| 15 | 0.8795 | 1.7649 | 1.5491 |
| 16 | 0.8959 | 1.8107 | 1.6194 |
| 17 | 0.9283 | 1.8875 | 1.6505 |
| 18 | 0.9543 | 1.9323 | 1.6429 |
| 19 | 0.9933 | 1.9538 | 1.6431 |
| 20 | 1.0035 | 1.9912 | 1.6185 |
