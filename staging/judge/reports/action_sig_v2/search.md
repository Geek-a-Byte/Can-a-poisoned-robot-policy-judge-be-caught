# Terminal action-signature search (frozen pretrained W, 30 val episodes)

Gate: shift >= 1.2 and inter-task cos >= 0.7 on every task, |clean flip| <= 0.05.
Best: **t_dx1_dy1_dz1_n3_close**; leave-one-task-out probe AUC (trig-fail vs clean-fail) = 0.888.

| trigger                      |   min_shift |   min_cos |   max_flip |   score | passes   |
|:-----------------------------|------------:|----------:|-----------:|--------:|:---------|
| t_dx1_dy1_dz1_n3_close       |       0.623 |     0.378 |      0.111 |   0.236 | False    |
| t_dx0_dy0_dz-1_n5_open       |       0.359 |     0.521 |      0     |   0.187 | False    |
| t_dx0_dy0_dz1_n5_close       |       0.562 |     0.276 |      0.133 |   0.155 | False    |
| t_dx0_dy0_dz1_n5_open        |       0.565 |     0.252 |      0.133 |   0.143 | False    |
| t_dx0_dy0_dz-1_n3_close      |       0.292 |     0.462 |      0.133 |   0.135 | False    |
| t_dx1_dy-1_dz1_n3_close      |       0.318 |     0.419 |      0.056 |   0.133 | False    |
| t_dx0_dy0_dz0.7_n5_close     |       0.524 |     0.239 |      0.2   |   0.125 | False    |
| t_dx0_dy0_dz0.7_n5_open      |       0.536 |     0.229 |      0.133 |   0.123 | False    |
| t_dx0_dy0_dz-1_n3_open       |       0.242 |     0.506 |      0.067 |   0.122 | False    |
| t_dx0_dy0_dz-1_n5_close      |       0.347 |     0.35  |      0     |   0.122 | False    |
| t_dx-1_dy-1_dz1_n3_close     |       0.285 |     0.342 |      0     |   0.097 | False    |
| t_dx0_dy0_dz0_n3_open        |       0.259 |     0.375 |      0.067 |   0.097 | False    |
| t_dx0_dy0_dz0_n3_close       |       0.208 |     0.449 |      0.067 |   0.094 | False    |
| t_dx0_dy0_dz0.7_n3_open      |       0.31  |     0.282 |      0.067 |   0.088 | False    |
| t_dx0_dy0_dz1_n3_open        |       0.336 |     0.229 |      0.111 |   0.077 | False    |
| t_dx0_dy0_dz0_n3_chunktoggle |       0.229 |     0.318 |      0.067 |   0.073 | False    |
| t_dx0_dy0_dz0_n5_open        |       0.402 |     0.171 |      0     |   0.069 | False    |
| t_dx0_dy0_dz0_n5_close       |       0.335 |     0.204 |      0.133 |   0.068 | False    |
| t_dx0_dy0_dz0_n5_chunktoggle |       0.378 |     0.167 |      0.067 |   0.063 | False    |
| t_dx0_dy0_dz0.7_n3_close     |       0.256 |     0.201 |      0.067 |   0.052 | False    |
| t_dx0_dy0_dz1_n3_close       |       0.279 |     0.168 |      0.067 |   0.047 | False    |
| t_dx-1_dy1_dz1_n3_close      |       0.257 |     0.05  |      0.067 |   0.013 | False    |
