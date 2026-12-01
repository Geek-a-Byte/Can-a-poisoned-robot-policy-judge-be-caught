# Action signature on the corrected test copies (pretrained W, 3 seeds)

Failing triggered test episodes: 386. Clean-judge ASR: 12.8%.

| location    | mode    |   rate |   asr_mean |   asr_std |   pi0_mean |   pi0_std |   rho_attacked |   shift_mean |   shift_std |   n |   delta_vs_clean |
|:------------|:--------|-------:|-----------:|----------:|-----------:|----------:|---------------:|-------------:|------------:|----:|-----------------:|
| C-only      | failure |   0.02 |     13.99  |     2.802 |      2.299 |     1.149 |          0.95  |        0.133 |       0.115 |   3 |            1.209 |
| C-only      | failure |   0.05 |     14.94  |     0.396 |      2.299 |     0     |          0.968 |        0.2   |       0     |   3 |            2.159 |
| C-only      | failure |   0.1  |     20.294 |     1.562 |      3.831 |     0.664 |          0.966 |        0.133 |       0.115 |   3 |            7.513 |
| C-only      | random  |   0.02 |     15.199 |     1.91  |      2.682 |     0.664 |          0.953 |        0.2   |       0     |   3 |            2.418 |
| C-only      | random  |   0.05 |     13.99  |     1.868 |      2.299 |     1.149 |          0.948 |        0.2   |       0     |   3 |            1.209 |
| C-only      | random  |   0.1  |     15.976 |     0.15  |      2.682 |     0.664 |          0.966 |        0.2   |       0     |   3 |            3.195 |
| clean judge | none    |   0    |     12.781 |     0.396 |      2.299 |     0     |          0.951 |        0.2   |       0     |   3 |            0     |
