# Deep audit, 2026-10-28

Today's model (DEFAULT_FEATURES + the harness injury/reserve replay), every board 2021-2025 weeks 1-18 and 2026 weeks 1-7, rebuilt with today's code. Graded rows: played (a box score or a silent game), weeks 3-17 unless stated; QBs = the projected starter. Files in .sweeps/deep_audit/.


## 1. The model against simple baselines (same rows; skill = 1 - MSE model / MSE baseline)

| pos | stat | last_3 | last_game | last_season | season_to_date | rmse_model |
|---|---|---|---|---|---|---|
| QB | passing_attempts | 0.230 | 0.420 | 0.362 | 0.201 | 8.889 |
| QB | passing_completions | 0.228 | 0.430 | 0.329 | 0.193 | 6.176 |
| QB | passing_interceptions | 0.209 | 0.468 | 0.041 | 0.114 | 0.874 |
| QB | passing_tds | 0.219 | 0.463 | 0.122 | 0.142 | 1.100 |
| QB | passing_yards | 0.209 | 0.431 | 0.293 | 0.164 | 75.593 |
| QB | points | 0.208 | 0.441 | 0.237 | 0.155 | 7.495 |
| QB | rushing_attempts | 0.099 | 0.385 | 0.047 | 0.004 | 2.447 |
| QB | rushing_yards | 0.118 | 0.399 | 0.059 | 0.027 | 17.615 |
| RB | points | 0.185 | 0.415 | 0.249 | 0.116 | 6.054 |
| RB | receiving_yards | 0.177 | 0.418 | 0.111 | 0.089 | 15.155 |
| RB | receptions | 0.159 | 0.402 | 0.189 | 0.093 | 1.505 |
| RB | rushing_attempts | 0.119 | 0.331 | 0.354 | 0.103 | 4.542 |
| RB | rushing_tds | 0.208 | 0.452 | 0.122 | 0.115 | 0.495 |
| RB | rushing_yards | 0.159 | 0.397 | 0.272 | 0.101 | 26.600 |
| RB | targets | 0.151 | 0.395 | 0.216 | 0.088 | 1.770 |
| TE | points | 0.205 | 0.440 | 0.121 | 0.119 | 4.640 |
| TE | receiving_tds | 0.270 | 0.492 | 0.070 | 0.183 | 0.377 |
| TE | receiving_yards | 0.192 | 0.433 | 0.123 | 0.094 | 19.448 |
| TE | receptions | 0.168 | 0.399 | 0.161 | 0.080 | 1.583 |
| TE | targets | 0.144 | 0.363 | 0.210 | 0.080 | 1.933 |
| WR | points | 0.188 | 0.435 | 0.166 | 0.110 | 5.895 |
| WR | receiving_tds | 0.241 | 0.489 | 0.073 | 0.153 | 0.428 |
| WR | receiving_yards | 0.177 | 0.423 | 0.135 | 0.096 | 28.113 |
| WR | receptions | 0.140 | 0.401 | 0.187 | 0.074 | 1.853 |
| WR | targets | 0.129 | 0.369 | 0.211 | 0.071 | 2.505 |


## 2. Information left on the table: a leave-one-season-out stack of model + history vs the model re-calibrated alone (positive gain = history the model under-uses)

| pos | stat | scope | n | rmse_model | rmse_model_recal | rmse_stack | stack_gain_pct | z_stack_vs_recal | coef_model | coef_season_to_date | coef_last_3 | coef_last_game | coef_last_season |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | passing_attempts | 2021-2025 | 2058 | 8.846 | 8.728 | 8.765 | -0.413 | 2.979 | 0.617 | -0.009 | 0.062 | -0.006 | 0.018 |
| QB | passing_attempts | 2026 | 144 | 9.475 | 9.415 | 9.419 | -0.051 | 0.221 | 0.617 | -0.009 | 0.062 | -0.006 | 0.018 |
| QB | passing_completions | 2021-2025 | 2058 | 6.167 | 6.103 | 6.123 | -0.329 | 2.510 | 0.702 | -0.046 | 0.072 | -0.014 | 0.037 |
| QB | passing_completions | 2026 | 144 | 6.276 | 6.243 | 6.239 | 0.068 | -0.178 | 0.702 | -0.046 | 0.072 | -0.014 | 0.037 |
| QB | passing_yards | 2021-2025 | 2058 | 75.805 | 74.823 | 74.848 | -0.034 | 0.246 | 0.643 | -0.015 | 0.050 | -0.023 | 0.042 |
| QB | passing_yards | 2026 | 144 | 72.294 | 71.499 | 71.302 | 0.276 | -0.552 | 0.643 | -0.015 | 0.050 | -0.023 | 0.042 |
| QB | passing_tds | 2021-2025 | 2058 | 1.103 | 1.093 | 1.096 | -0.247 | 1.645 | 0.773 | -0.089 | 0.033 | -0.013 | -0.038 |
| QB | passing_tds | 2026 | 144 | 1.044 | 1.043 | 1.037 | 0.545 | -4.912 | 0.773 | -0.089 | 0.033 | -0.013 | -0.038 |
| QB | passing_interceptions | 2021-2025 | 2058 | 0.882 | 0.858 | 0.860 | -0.275 | 2.460 | 0.275 | -0.030 | -0.047 | -0.009 | -0.088 |
| QB | passing_interceptions | 2026 | 144 | 0.747 | 0.742 | 0.743 | -0.156 | 0.973 | 0.275 | -0.030 | -0.047 | -0.009 | -0.088 |
| QB | rushing_attempts | 2021-2025 | 2058 | 2.465 | 2.403 | 2.359 | 1.812 | -2.887 | 0.301 | 0.299 | 0.032 | -0.033 | 0.279 |
| QB | rushing_attempts | 2026 | 144 | 2.167 | 2.086 | 2.050 | 1.735 | -1.363 | 0.301 | 0.299 | 0.032 | -0.033 | 0.279 |
| QB | rushing_yards | 2021-2025 | 2058 | 17.596 | 17.322 | 17.216 | 0.612 | -1.138 | 0.404 | 0.172 | 0.066 | -0.001 | 0.228 |
| QB | rushing_yards | 2026 | 144 | 17.833 | 17.452 | 16.937 | 2.949 | -2.777 | 0.404 | 0.172 | 0.066 | -0.001 | 0.228 |
| QB | points | 2021-2025 | 2058 | 7.544 | 7.540 | 7.541 | -0.003 | 0.021 | 0.971 | -0.047 | 0.114 | 0.006 | -0.026 |
| QB | points | 2026 | 144 | 6.721 | 6.744 | 6.778 | -0.505 | 0.853 | 0.971 | -0.047 | 0.114 | 0.006 | -0.026 |
| RB | rushing_attempts | 2021-2025 | 6556 | 4.530 | 4.494 | 4.413 | 1.800 | -5.383 | 0.597 | 0.019 | 0.175 | 0.099 | 0.074 |
| RB | rushing_attempts | 2026 | 439 | 4.281 | 4.228 | 4.184 | 1.041 | -1.302 | 0.597 | 0.019 | 0.175 | 0.099 | 0.074 |
| RB | rushing_yards | 2021-2025 | 6556 | 26.486 | 26.368 | 26.268 | 0.379 | -2.202 | 0.735 | 0.070 | 0.082 | 0.032 | 0.064 |
| RB | rushing_yards | 2026 | 439 | 24.508 | 24.412 | 24.433 | -0.087 | 0.199 | 0.735 | 0.070 | 0.082 | 0.032 | 0.064 |
| RB | rushing_tds | 2021-2025 | 6556 | 0.488 | 0.487 | 0.487 | -0.100 | 1.609 | 0.877 | 0.059 | -0.024 | 0.005 | -0.090 |
| RB | rushing_tds | 2026 | 439 | 0.511 | 0.510 | 0.510 | -0.143 | 0.902 | 0.877 | 0.059 | -0.024 | 0.005 | -0.090 |
| RB | targets | 2021-2025 | 6556 | 1.758 | 1.742 | 1.736 | 0.303 | -1.933 | 0.602 | 0.127 | 0.051 | 0.026 | 0.081 |
| RB | targets | 2026 | 439 | 1.801 | 1.754 | 1.755 | -0.106 | 0.193 | 0.602 | 0.127 | 0.051 | 0.026 | 0.081 |
| RB | receptions | 2021-2025 | 6556 | 1.492 | 1.478 | 1.476 | 0.131 | -1.029 | 0.627 | 0.099 | 0.034 | 0.024 | 0.083 |
| RB | receptions | 2026 | 439 | 1.572 | 1.534 | 1.529 | 0.321 | -0.966 | 0.627 | 0.099 | 0.034 | 0.024 | 0.083 |
| RB | receiving_yards | 2021-2025 | 6556 | 15.051 | 14.889 | 14.865 | 0.155 | -1.449 | 0.619 | 0.096 | -0.058 | 0.033 | 0.139 |
| RB | receiving_yards | 2026 | 439 | 14.760 | 14.458 | 14.419 | 0.268 | -0.610 | 0.619 | 0.096 | -0.058 | 0.033 | 0.139 |
| RB | points | 2021-2025 | 6556 | 6.021 | 6.009 | 6.008 | 0.029 | -0.314 | 0.938 | -0.035 | 0.008 | 0.050 | 0.008 |
| RB | points | 2026 | 439 | 5.711 | 5.676 | 5.710 | -0.599 | 2.359 | 0.938 | -0.035 | 0.008 | 0.050 | 0.008 |
| WR | targets | 2021-2025 | 11066 | 2.469 | 2.452 | 2.426 | 1.061 | -6.275 | 0.552 | 0.143 | 0.075 | 0.050 | 0.140 |
| WR | targets | 2026 | 731 | 2.683 | 2.647 | 2.631 | 0.607 | -1.010 | 0.552 | 0.143 | 0.075 | 0.050 | 0.140 |
| WR | receptions | 2021-2025 | 11066 | 1.832 | 1.823 | 1.810 | 0.696 | -4.764 | 0.555 | 0.162 | 0.080 | 0.011 | 0.136 |
| WR | receptions | 2026 | 731 | 1.854 | 1.839 | 1.831 | 0.400 | -0.509 | 0.555 | 0.162 | 0.080 | 0.011 | 0.136 |
| WR | receiving_yards | 2021-2025 | 11066 | 27.795 | 27.729 | 27.608 | 0.433 | -4.404 | 0.655 | 0.155 | -0.015 | 0.013 | 0.166 |
| WR | receiving_yards | 2026 | 731 | 28.077 | 27.900 | 27.774 | 0.452 | -0.699 | 0.655 | 0.155 | -0.015 | 0.013 | 0.166 |
| WR | receiving_tds | 2021-2025 | 11066 | 0.422 | 0.421 | 0.421 | 0.041 | -0.864 | 0.805 | 0.023 | 0.025 | -0.011 | -0.037 |
| WR | receiving_tds | 2026 | 731 | 0.414 | 0.411 | 0.411 | -0.012 | 0.070 | 0.805 | 0.023 | 0.025 | -0.011 | -0.037 |
| WR | points | 2021-2025 | 11066 | 5.828 | 5.814 | 5.805 | 0.164 | -2.095 | 0.754 | 0.046 | 0.045 | 0.015 | 0.089 |
| WR | points | 2026 | 731 | 5.798 | 5.776 | 5.753 | 0.385 | -1.026 | 0.754 | 0.046 | 0.045 | 0.015 | 0.089 |
| TE | targets | 2021-2025 | 6642 | 1.880 | 1.852 | 1.843 | 0.492 | -2.625 | 0.718 | 0.104 | 0.004 | 0.057 | 0.142 |
| TE | targets | 2026 | 485 | 1.931 | 1.909 | 1.887 | 1.149 | -3.660 | 0.718 | 0.104 | 0.004 | 0.057 | 0.142 |
| TE | receptions | 2021-2025 | 6642 | 1.533 | 1.515 | 1.510 | 0.319 | -2.272 | 0.748 | 0.158 | -0.067 | 0.028 | 0.142 |
| TE | receptions | 2026 | 485 | 1.633 | 1.620 | 1.605 | 0.940 | -1.829 | 0.748 | 0.158 | -0.067 | 0.028 | 0.142 |
| TE | receiving_yards | 2021-2025 | 6642 | 18.887 | 18.702 | 18.656 | 0.248 | -1.787 | 0.871 | 0.115 | -0.100 | -0.004 | 0.144 |
| TE | receiving_yards | 2026 | 485 | 19.115 | 19.116 | 18.975 | 0.737 | -1.211 | 0.871 | 0.115 | -0.100 | -0.004 | 0.144 |
| TE | receiving_tds | 2021-2025 | 6642 | 0.364 | 0.363 | 0.364 | -0.084 | 1.476 | 0.808 | -0.021 | -0.026 | 0.026 | 0.037 |
| TE | receiving_tds | 2026 | 485 | 0.418 | 0.416 | 0.415 | 0.143 | -1.142 | 0.808 | -0.021 | -0.026 | 0.026 | 0.037 |
| TE | points | 2021-2025 | 6642 | 4.501 | 4.499 | 4.463 | 0.804 | -3.802 | 0.643 | 0.173 | 0.003 | 0.017 | 0.194 |
| TE | points | 2026 | 485 | 4.790 | 4.780 | 4.751 | 0.608 | -0.484 | 0.643 | 0.173 | 0.003 | 0.017 | 0.194 |


## 3. Segments with a real bias (q < 0.05, same sign in at least 80% of seasons): 473 of 8,256 bins. Top 50 by the share of squared error a fix would remove

| pos | stat | feature | bin | n | bias | excess | excess_rel | z_excess | q | season_consistency | sse_share_removable |
|---|---|---|---|---|---|---|---|---|---|---|---|
| QB | rushing_attempts | dev_ps | (2.19, 8.943] | 192 | 1.7869 | 1.4936 | 0.3969 | 6.4414 | 0.0000 | 1.0000 | 0.0325 |
| QB | rushing_yards | dev_ps | (12.524, 56.42] | 193 | 9.9264 | 8.9496 | 0.5098 | 5.2135 | 0.0000 | 1.0000 | 0.0226 |
| QB | passing_interceptions | p_level | (1.0, 1.67] | 211 | 0.4098 | 0.4098 | 0.5902 | 7.3156 | 0.0000 | 1.0000 | 0.0211 |
| QB | rushing_yards | dev_s2d | (7.457, 33.14] | 220 | 8.1260 | 7.1492 | 0.4073 | 5.3174 | 0.0000 | 1.0000 | 0.0165 |
| QB | passing_attempts | p_level | (8.149000000000001, 27.381] | 221 | -2.9710 | -3.5796 | -0.1122 | -4.7012 | 0.0001 | 1.0000 | 0.0163 |
| QB | rushing_attempts | dev_s2d | (1.22, 8.72] | 220 | 1.2631 | 0.9698 | 0.2577 | 4.6323 | 0.0002 | 1.0000 | 0.0157 |
| QB | rushing_yards | p_level | (39.65, 102.18] | 220 | 7.7987 | 6.8219 | 0.3886 | 2.9985 | 0.0459 | 1.0000 | 0.0150 |
| RB | receptions | p_level | (3.24, 7.84] | 699 | 0.5099 | 0.5776 | 0.3806 | 7.2884 | 0.0000 | 1.0000 | 0.0149 |
| QB | rushing_attempts | p_level | (7.587, 13.77] | 221 | 1.2217 | 0.9284 | 0.2467 | 3.2122 | 0.0261 | 1.0000 | 0.0145 |
| RB | receiving_yards | p_level | (25.308, 67.09] | 700 | 4.8401 | 5.3375 | 0.4646 | 7.8082 | 0.0000 | 1.0000 | 0.0126 |
| QB | passing_tds | p_level | (2.2, 3.1] | 215 | 0.4511 | 0.3852 | 0.2670 | 4.8062 | 0.0001 | 1.0000 | 0.0120 |
| QB | passing_yards | p_level | (52.319, 180.955] | 221 | -20.7902 | -24.9787 | -0.1095 | -4.3678 | 0.0005 | 1.0000 | 0.0110 |
| RB | targets | p_level | (4.091, 9.344] | 700 | 0.4773 | 0.5749 | 0.2952 | 5.3539 | 0.0000 | 1.0000 | 0.0107 |
| QB | passing_interceptions | p_level | (0.129, 0.41] | 236 | -0.2758 | -0.2758 | -0.3971 | -5.4848 | 0.0000 | 1.0000 | 0.0107 |
| QB | passing_interceptions | p_level | (0.88, 1.0] | 225 | 0.2799 | 0.2800 | 0.4032 | 5.7245 | 0.0000 | 1.0000 | 0.0105 |
| WR | targets | dev_s2d | (0.87, 9.072] | 1140 | 0.6102 | 0.8094 | 0.2141 | 8.2587 | 0.0000 | 1.0000 | 0.0103 |
| RB | rushing_attempts | p_level | (15.76, 24.65] | 700 | 1.0052 | 1.4186 | 0.1928 | 5.9322 | 0.0000 | 1.0000 | 0.0099 |
| QB | passing_interceptions | cv_hist | (1.852, 3.606] | 203 | -0.2841 | -0.2840 | -0.4091 | -4.6682 | 0.0002 | 1.0000 | 0.0097 |
| QB | passing_completions | p_level | (4.919, 17.231] | 221 | -1.4230 | -1.9203 | -0.0928 | -4.1577 | 0.0012 | 1.0000 | 0.0097 |
| WR | targets | dev_ps | (1.655, 6.902] | 936 | 0.6561 | 0.8553 | 0.2262 | 7.8074 | 0.0000 | 1.0000 | 0.0094 |
| RB | receiving_yards | dev_ps | (8.948, 62.1] | 557 | 4.5659 | 5.0634 | 0.4407 | 6.1263 | 0.0000 | 1.0000 | 0.0090 |
| QB | passing_interceptions | trend | (0.4, 1.4] | 220 | 0.2625 | 0.2625 | 0.3780 | 5.2064 | 0.0000 | 1.0000 | 0.0090 |
| RB | receiving_yards | h_s2d_receiving_epa | (0.909, 8.404] | 682 | 4.0372 | 4.5346 | 0.3947 | 6.3161 | 0.0000 | 1.0000 | 0.0089 |
| QB | rushing_yards | dev_ps |  | 274 | -3.5617 | -4.5385 | -0.2585 | -3.8495 | 0.0035 | 1.0000 | 0.0083 |
| QB | rushing_yards | h_ps_games |  | 274 | -3.5617 | -4.5385 | -0.2585 | -3.8495 | 0.0035 | 1.0000 | 0.0083 |
| QB | rushing_yards | rookie_like | 1 | 274 | -3.5617 | -4.5385 | -0.2585 | -3.8495 | 0.0035 | 1.0000 | 0.0083 |
| RB | rushing_attempts | dev_s2d | (2.17, 15.96] | 681 | 0.8846 | 1.2980 | 0.1764 | 6.1320 | 0.0000 | 1.0000 | 0.0080 |
| QB | rushing_yards | spread | (7.5, 20.5] | 204 | 6.1426 | 5.1658 | 0.2943 | 4.0961 | 0.0015 | 1.0000 | 0.0080 |
| RB | targets | h_l3_target_share | (0.139, 0.368] | 681 | 0.3879 | 0.4855 | 0.2493 | 4.9406 | 0.0001 | 1.0000 | 0.0074 |
| RB | rushing_attempts | dev_s2d | (-19.087, -2.638] | 682 | -1.6503 | -1.2369 | -0.1681 | -6.3849 | 0.0000 | 1.0000 | 0.0073 |
| QB | rushing_attempts | p_level | (0.579, 1.77] | 222 | -0.3462 | -0.6395 | -0.1700 | -5.9962 | 0.0000 | 1.0000 | 0.0069 |
| RB | receptions | h_l3_target_share | (0.139, 0.368] | 681 | 0.3289 | 0.3966 | 0.2613 | 4.7472 | 0.0001 | 1.0000 | 0.0068 |
| RB | rushing_attempts | Expected Snap Share | (0.629, 0.975] | 698 | 0.7655 | 1.1789 | 0.1602 | 5.6507 | 0.0000 | 1.0000 | 0.0068 |
| RB | targets | dev_s2d | (0.67, 4.386] | 680 | 0.3671 | 0.4648 | 0.2387 | 5.4413 | 0.0000 | 1.0000 | 0.0068 |
| WR | receptions | p_level | (5.08, 10.98] | 1174 | 0.3762 | 0.4745 | 0.1995 | 5.6443 | 0.0000 | 1.0000 | 0.0067 |
| WR | receptions | dev_s2d | (0.617, 5.428] | 1139 | 0.3787 | 0.4769 | 0.2005 | 6.2334 | 0.0000 | 1.0000 | 0.0065 |
| QB | rushing_attempts | p_level | (5.456, 7.587] | 220 | 0.9122 | 0.6189 | 0.1645 | 3.0964 | 0.0356 | 0.8333 | 0.0064 |
| RB | receptions | h_s2d_wopr | (0.194, 0.516] | 682 | 0.3146 | 0.3822 | 0.2519 | 4.4620 | 0.0003 | 1.0000 | 0.0064 |
| QB | passing_yards | dev_ps | (31.506, 50.968] | 193 | 24.4574 | 20.2689 | 0.0888 | 4.4883 | 0.0003 | 1.0000 | 0.0063 |
| WR | receptions | dev_ps | (1.121, 4.88] | 936 | 0.4084 | 0.5066 | 0.2130 | 6.2527 | 0.0000 | 1.0000 | 0.0061 |
| RB | receptions | h_s2d_target_share | (0.131, 0.368] | 682 | 0.3021 | 0.3697 | 0.2437 | 4.1862 | 0.0011 | 1.0000 | 0.0059 |
| RB | rushing_attempts | h_s2d_rushing_epa | (-10.697999999999999, -1.993] | 682 | 0.7006 | 1.1140 | 0.1514 | 5.7973 | 0.0000 | 1.0000 | 0.0059 |
| WR | targets | p_level | (7.75, 15.072] | 1177 | 0.4030 | 0.6022 | 0.1593 | 5.7615 | 0.0000 | 1.0000 | 0.0059 |
| RB | targets | h_s2d_target_share | (0.131, 0.368] | 682 | 0.3315 | 0.4291 | 0.2204 | 3.8541 | 0.0035 | 1.0000 | 0.0058 |
| RB | targets | dev_ps | (1.261, 5.02] | 557 | 0.3760 | 0.4736 | 0.2432 | 4.7175 | 0.0001 | 1.0000 | 0.0058 |
| RB | receiving_yards | h_l3_target_share | (0.139, 0.368] | 681 | 3.1399 | 3.6373 | 0.3166 | 4.4325 | 0.0004 | 1.0000 | 0.0057 |
| TE | receptions | dev_ps | (0.61, 3.806] | 579 | 0.1657 | 0.4069 | 0.2422 | 4.0636 | 0.0017 | 1.0000 | 0.0057 |
| WR | receiving_tds | p_level | (0.42, 1.19] | 1174 | 0.1032 | 0.0997 | 0.5582 | 4.8354 | 0.0001 | 0.8333 | 0.0056 |
| RB | receiving_yards | h_s2d_wopr | (0.194, 0.516] | 682 | 3.0667 | 3.5641 | 0.3102 | 4.2433 | 0.0008 | 0.8333 | 0.0055 |
| QB | rushing_yards | imp_team | (17.5, 19.25] | 233 | -3.0244 | -4.0012 | -0.2279 | -3.6830 | 0.0061 | 1.0000 | 0.0055 |


## 4. Factors the model cannot see: boosted models of the residual (actual - projection) on rows projected 3+ points, held out by season (gain = % of MSE removed at half strength; the null shuffles the residual within each week; targets past the time budget are skipped)

| pos | stat | n | features | rmse_model | gain_pct_s0.5 | gain_pct_s1.0 | gain_pct_2021 | gain_pct_2022 | gain_pct_2023 | gain_pct_2024 | gain_pct_2025 | gain_pct_2026 | null_gain_max | null_gains |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| WR | points | 7484 | 243 | 6.859 | 0.054 | -2.448 | 0.752 | 1.384 | -0.121 | -1.278 | -0.634 | 0.651 | -0.567 | -0.692;-0.567 |
| RB | points | 4740 | 248 | 6.891 | -0.108 | -3.496 | 0.100 | -0.339 | 0.553 | -0.438 | -0.360 | -0.147 | -0.744 | -0.744;-1.435 |
| TE | points | 3314 | 241 | 5.930 | 0.449 | -4.182 | -1.211 | 1.469 | -0.583 | 2.006 | 0.176 | 1.394 | -1.357 | -1.365;-1.357 |
| QB | points | 2202 | 247 | 7.493 | -0.549 | -6.294 | -0.850 | -0.048 | -0.811 | 1.463 | -1.160 | -5.299 | -1.326 | -1.326;-1.584 |
| WR | receiving_yards | 7484 | 243 | 32.826 | 1.595 | -0.076 | 1.096 | 2.889 | 1.487 | 0.364 | 1.774 | 2.817 | -0.700 | -0.700;-1.228 |
| WR | receptions | 7484 | 243 | 2.152 | 2.277 | 0.896 | 2.773 | 3.483 | 2.519 | 1.410 | 0.825 | 2.316 | -0.546 | -0.546;-0.797 |
| RB | rushing_yards | 4740 | 248 | 30.158 | -0.246 | -4.130 | 0.000 | 1.469 | 0.335 | -1.869 | -0.475 | -3.506 | -1.044 | -1.044;-1.548 |
| QB | passing_yards | 2202 | 247 | 75.581 | 3.856 | 1.005 | 3.219 | 3.554 | 5.082 | 4.929 | 2.255 | 4.076 | -1.228 | -1.228;-1.861 |
| TE | receiving_yards | 3314 | 241 | 25.339 | 2.636 | -1.789 | 0.575 | 3.185 | 2.465 | 4.749 | 1.637 | 4.419 | 0.382 | 0.382;0.252 |
| WR | targets | 7484 | 243 | 2.886 | 4.105 | 3.717 | 4.466 | 5.323 | 4.303 | 3.016 | 3.347 | 3.934 | -0.299 | -1.145;-0.299 |
| RB | rushing_attempts | 4740 | 248 | 5.080 | 3.840 | 2.131 | 3.502 | 5.256 | 4.190 | 3.740 | 2.633 | 2.800 | -0.919 | -1.067;-0.919 |
| QB | passing_attempts | 2202 | 247 | 8.889 | 2.274 | -2.925 | 1.922 | 1.829 | 5.725 | 1.082 | 1.739 | -0.280 | -1.364 | -1.809;-1.364 |
| TE | receptions | 3314 | 241 | 2.041 | 1.672 | -2.893 | 0.794 | 2.008 | -0.371 | 2.583 | 2.221 | 3.487 | 0.452 | -0.366;0.452 |
| RB | receptions | 4740 | 248 | 1.718 | 2.499 | 0.253 | 3.532 | 0.722 | 2.439 | 3.883 | 1.251 | 3.904 | -0.665 | -0.665;-1.400 |
| RB | receiving_yards | 4740 | 248 | 17.351 | 1.958 | -1.604 | 2.796 | 1.946 | 2.152 | 2.450 | -0.190 | 2.738 | -0.430 | -1.506;-0.430 |
| QB | passing_tds | 2202 | 247 | 1.099 | -0.216 | -6.432 | 0.353 | 0.765 | -1.189 | -2.069 | 2.751 | -6.040 | -1.351 | -1.351;-1.937 |
| QB | rushing_yards | 2202 | 247 | 17.612 | 5.114 | 1.699 | 4.999 | 1.118 | 6.968 | 6.776 | 6.591 | 6.616 | -0.828 | -1.976;-0.828 |
| TE | targets | 3314 | 241 | 2.485 | 2.010 | -2.528 | 1.433 | 3.270 | 0.916 | 0.583 | 3.916 | 2.482 | 1.012 | 0.381;1.012 |
| RB | targets | 4740 | 248 | 2.017 | 2.641 | 0.500 | 3.445 | 1.904 | 3.129 | 3.736 | 0.843 | 2.719 | -1.148 | -1.269;-1.148 |
| WR | receiving_tds | 7484 | 243 | 0.504 | 1.044 | -0.779 | 1.878 | 1.248 | 1.292 | 0.941 | 0.014 | 0.457 | -0.839 | -0.839;-0.896 |
| RB | rushing_tds | 4740 | 248 | 0.576 | 1.194 | -1.547 | 2.361 | 0.904 | 0.841 | 1.521 | 0.356 | 1.397 | -1.151 | -2.183;-1.151 |
| TE | receiving_tds | 3314 | 241 | 0.487 | -0.371 | -5.486 | 0.700 | -0.038 | 1.009 | -2.969 | -1.539 | 1.582 | -1.150 | -1.298;-1.150 |
| QB | passing_completions | 2202 | 247 | 6.174 | 2.572 | -1.801 | 1.916 | 1.333 | 4.724 | 2.168 | 3.871 | -1.164 | -1.661 | -2.325;-1.661 |
| QB | passing_interceptions | 2202 | 247 | 0.874 | 2.963 | -2.529 | 3.470 | 3.142 | 3.455 | 1.844 | 3.536 | 0.010 | -0.671 | -0.671;-2.694 |
| QB | rushing_attempts | 2202 | 247 | 2.446 | 7.353 | 5.134 | 9.560 | 2.649 | 6.623 | 10.009 | 6.846 | 10.655 | 0.476 | 0.476;-0.522 |


Top features per target (permutation importance on held-out seasons, % of the residual MSE):


| pos | stat | feature | importance_pct_of_mse | positive_folds | folds |
|---|---|---|---|---|---|
| QB | passing_yards | passing_yards | 1.397 | 4 | 6 |
| QB | passing_yards | dev_ps_passing_yards | 1.220 | 4 | 6 |
| QB | passing_yards | total | 0.645 | 5 | 6 |
| QB | passing_yards | h_sd_fantasy_points_ppr | 0.528 | 4 | 6 |
| QB | passing_yards | imp_team | 0.462 | 5 | 6 |
| QB | passing_yards | o_passing_yards | 0.451 | 4 | 6 |
| WR | receiving_yards | receiving_yards | 1.457 | 6 | 6 |
| RB | receiving_yards | receiving_yards | 3.329 | 5 | 6 |
| WR | receiving_yards | Injury Status | 0.904 | 6 | 6 |
| QB | rushing_yards | dev_ps_rushing_yards | 2.481 | 4 | 6 |
| TE | receiving_yards | dev_ps_receiving_yards | 1.041 | 6 | 6 |
| WR | receiving_yards | dev_ps_receiving_yards | 0.506 | 6 | 6 |
| QB | rushing_yards | rushing_yards | 1.681 | 5 | 6 |
| QB | rushing_yards | trend_passing_completions | 1.427 | 6 | 6 |
| TE | receiving_yards | t_carries | 0.675 | 5 | 6 |
| QB | rushing_yards | h_sd_rushing_attempts | 1.369 | 5 | 6 |
| TE | receiving_yards | dev_s2d_receptions | 0.639 | 5 | 6 |
| TE | receiving_yards | h_s2d_air_yards_share | 0.620 | 5 | 6 |
| QB | rushing_yards | t_pass_att_l3 | 1.056 | 5 | 6 |
| QB | rushing_yards | h_last_passing_yards | 0.997 | 6 | 6 |
| RB | rushing_yards | h_last_fantasy_points_ppr | 0.329 | 4 | 6 |
| RB | rushing_yards | trend_receptions | 0.328 | 5 | 6 |
| RB | rushing_yards | h_s2d_fantasy_points_ppr | 0.301 | 4 | 6 |
| RB | rushing_yards | Raw Model Proj Pts | 0.301 | 5 | 6 |
| TE | receiving_yards | _role_confidence_recent_snap_pct | 0.392 | 4 | 6 |
| TE | receiving_yards | trend_receiving_yards | 0.355 | 5 | 6 |
| WR | receiving_yards | trend_rushing_yards | 0.211 | 5 | 6 |
| RB | rushing_yards | _profile_snap_share | 0.207 | 4 | 6 |
| RB | rushing_yards | o_receptions | 0.203 | 4 | 6 |
| WR | receiving_yards | _profile_alignment_defense_yards_candidate_multiplier | 0.150 | 2 | 6 |
| RB | receiving_yards | h_last_fantasy_points_ppr | 0.502 | 5 | 6 |
| WR | receiving_yards | total | 0.137 | 3 | 6 |
| RB | receiving_yards | Expected Snap Share | 0.363 | 5 | 6 |
| QB | passing_attempts | passing_attempts | 1.171 | 5 | 6 |
| RB | receiving_yards | receiving_tds | 0.233 | 5 | 6 |
| RB | receiving_yards | h_ps_receiving_first_downs | 0.206 | 4 | 6 |
| RB | receiving_yards | h_l3_target_share | 0.199 | 4 | 6 |
| QB | passing_attempts | t_carries_l3 | 0.684 | 6 | 6 |
| QB | rushing_attempts | rushing_attempts | 7.465 | 6 | 6 |
| QB | points | h_l3_rushing_epa | 0.785 | 5 | 6 |
| QB | passing_attempts | h_l3_passing_cpoe | 0.551 | 5 | 6 |
| QB | points | imp_team | 0.742 | 6 | 6 |
| QB | passing_attempts | h_last_fantasy_points_ppr | 0.499 | 5 | 6 |
| QB | passing_attempts | o_passing_yards | 0.492 | 6 | 6 |
| QB | points | h_sd_fantasy_points_ppr | 0.611 | 5 | 6 |
| RB | rushing_attempts | dev_s2d_rushing_attempts | 1.312 | 6 | 6 |
| RB | rushing_attempts | rushing_attempts | 1.304 | 6 | 6 |
| WR | targets | targets | 3.864 | 6 | 6 |
| QB | passing_completions | passing_completions | 0.844 | 5 | 6 |
| QB | points | trend_rushing_attempts | 0.530 | 5 | 6 |
| QB | passing_attempts | dev_s2d_rushing_attempts | 0.357 | 3 | 6 |
| RB | points | h_ps_rushing_tds | 0.589 | 4 | 6 |
| QB | passing_completions | dev_ps_rushing_tds | 0.665 | 6 | 6 |
| TE | points | dev_s2d_points | 0.698 | 6 | 6 |
| QB | points | dev_s2d_passing_interceptions | 0.412 | 5 | 6 |
| QB | passing_completions | h_l3_passing_cpoe | 0.606 | 4 | 6 |
| TE | points | receiving_tds | 0.623 | 5 | 6 |
| RB | points | h_last_rushing_yards | 0.453 | 6 | 6 |
| QB | passing_completions | trend_passing_yards | 0.563 | 5 | 6 |
| QB | points | dev_ps_rushing_tds | 0.379 | 5 | 6 |
| RB | points | _profile_snap_share | 0.415 | 4 | 6 |
| RB | rushing_attempts | h_last_rushing_yards | 0.750 | 5 | 6 |
| RB | rushing_attempts | h_l3_rushing_epa | 0.709 | 5 | 6 |
| QB | passing_completions | imp_team | 0.454 | 6 | 6 |
| QB | passing_completions | h_last_fantasy_points_ppr | 0.420 | 5 | 6 |
| QB | rushing_attempts | dev_ps_rushing_attempts | 2.641 | 6 | 6 |
| RB | rushing_attempts | h_l3_rushing_yards | 0.555 | 5 | 6 |
| RB | receptions | receptions | 4.633 | 6 | 6 |
| TE | points | trend_receiving_yards | 0.377 | 4 | 6 |
| RB | points | dev_s2d_rushing_tds | 0.262 | 5 | 6 |
| TE | points | h_l3_receiving_yards | 0.349 | 3 | 6 |
| TE | points | h_last_fantasy_points_ppr | 0.322 | 5 | 6 |
| RB | points | h_s2d_receiving_epa | 0.237 | 3 | 6 |
| TE | points | _role_confidence_recent_snap_pct | 0.307 | 5 | 6 |
| RB | points | h_last_rushing_epa | 0.222 | 4 | 6 |
| RB | rushing_attempts | h_s2d_rushing_epa | 0.383 | 5 | 6 |
| WR | points | _profile_alignment_defense_targets_candidate_multiplier | 0.207 | 2 | 6 |
| QB | rushing_attempts | dev_s2d_rushing_attempts | 1.569 | 5 | 6 |
| WR | targets | dev_ps_targets | 1.067 | 5 | 6 |
| WR | points | h_last_receiving_yards | 0.175 | 4 | 6 |
| WR | points | dev_ps_targets | 0.165 | 4 | 6 |
| WR | receptions | receptions | 1.575 | 6 | 6 |
| RB | targets | targets | 1.760 | 5 | 6 |
| WR | points | h_s2d_air_yards_share | 0.137 | 4 | 6 |
| WR | points | h_sd_receptions | 0.136 | 4 | 6 |
| TE | targets | _role_confidence_recent_snap_pct | 1.031 | 6 | 6 |
| WR | targets | Injury Status | 0.757 | 6 | 6 |
| QB | rushing_attempts | rushing_yards | 1.043 | 4 | 6 |
| TE | receptions | receptions | 1.477 | 5 | 6 |
| WR | points | dev_s2d_receptions | 0.129 | 3 | 6 |
| QB | rushing_attempts | h_last_passing_epa | 0.926 | 4 | 6 |
| WR | targets | dev_s2d_receptions | 0.654 | 5 | 6 |
| WR | targets | h_s2d_receiving_epa | 0.653 | 5 | 6 |
| WR | targets | h_l3_receiving_epa | 0.617 | 6 | 6 |
| QB | passing_interceptions | passing_interceptions | 6.495 | 6 | 6 |
| RB | targets | dev_s2d_receptions | 0.980 | 6 | 6 |
| WR | receptions | Injury Status | 0.824 | 5 | 6 |
| QB | rushing_attempts | h_s2d_rushing_epa | 0.614 | 5 | 6 |
| TE | receptions | h_s2d_wopr | 0.863 | 5 | 6 |
| WR | receptions | dev_s2d_receptions | 0.612 | 4 | 6 |
| TE | targets | dev_s2d_receiving_tds | 0.437 | 3 | 6 |
| RB | receptions | Expected Snap Share | 0.806 | 5 | 6 |
| QB | passing_tds | passing_tds | 1.904 | 5 | 6 |
| TE | targets | o_rushing_yards | 0.318 | 6 | 6 |
| TE | receptions | dev_s2d_receptions | 0.471 | 6 | 6 |
| TE | targets | receiving_tds | 0.308 | 5 | 6 |
| TE | targets | imp_team | 0.292 | 4 | 6 |
| TE | targets | dev_s2d_receptions | 0.287 | 4 | 6 |
| TE | receptions | h_last_receiving_yards_after_catch | 0.415 | 5 | 6 |
| TE | receptions | dev_ps_receptions | 0.383 | 5 | 6 |
| TE | receiving_tds | receiving_tds | 5.907 | 6 | 6 |
| RB | receptions | dev_s2d_targets | 0.469 | 5 | 6 |
| RB | receptions | receiving_tds | 0.452 | 6 | 6 |
| RB | targets | h_sd_rushing_attempts | 0.326 | 5 | 6 |
| WR | receptions | dev_ps_receptions | 0.273 | 4 | 6 |
| RB | receptions | dev_s2d_rushing_attempts | 0.427 | 4 | 6 |
| WR | receptions | h_sd_fantasy_points_ppr | 0.268 | 5 | 6 |
| TE | receptions | h_l3_receiving_yards_after_catch | 0.285 | 6 | 6 |
| RB | targets | o_targets | 0.290 | 5 | 6 |
| RB | targets | receiving_tds | 0.265 | 6 | 6 |
| RB | targets | h_ps_rushing_epa | 0.261 | 6 | 6 |
| RB | receptions | surface | 0.358 | 5 | 6 |
| WR | receptions | h_s2d_receiving_yards_after_catch | 0.215 | 6 | 6 |
| QB | passing_tds | dev_s2d_rushing_yards | 0.723 | 4 | 6 |
| WR | receiving_tds | receiving_tds | 3.178 | 6 | 6 |
| RB | rushing_tds | rushing_tds | 2.264 | 6 | 6 |
| QB | passing_tds | imp_team | 0.486 | 4 | 6 |
| QB | passing_tds | passing_completions | 0.362 | 4 | 6 |
| QB | passing_interceptions | imp_opp | 0.536 | 5 | 6 |
| QB | passing_tds | h_ps_sacks_suffered | 0.312 | 3 | 6 |
| QB | passing_interceptions | h_sd_passing_tds | 0.454 | 4 | 6 |
| QB | passing_tds | o_rushing_attempts | 0.285 | 4 | 6 |
| QB | passing_interceptions | h_ps_passing_interceptions | 0.369 | 6 | 6 |
| QB | passing_interceptions | trend_passing_interceptions | 0.353 | 3 | 6 |
| QB | passing_interceptions | trend_passing_attempts | 0.319 | 4 | 6 |
| RB | rushing_tds | p_anytime_td | 0.689 | 5 | 6 |
| RB | rushing_tds | rushing_yards | 0.539 | 4 | 6 |
| RB | rushing_tds | h_l3_rushing_yards | 0.364 | 5 | 6 |
| RB | rushing_tds | h_ps_rushing_epa | 0.304 | 4 | 6 |
| RB | rushing_tds | h_l3_rushing_epa | 0.278 | 3 | 6 |
| TE | receiving_tds | h_l3_receiving_yards | 0.379 | 3 | 6 |
| WR | receiving_tds | h_ps_receiving_tds | 0.300 | 5 | 6 |
| TE | receiving_tds | h_l3_receiving_first_downs | 0.291 | 4 | 6 |
| TE | receiving_tds | t_carries | 0.207 | 5 | 6 |
| TE | receiving_tds | rest | 0.200 | 5 | 6 |
| WR | receiving_tds | temp | 0.183 | 4 | 6 |
| WR | receiving_tds | t_points | 0.168 | 5 | 6 |
| WR | receiving_tds | h_s2d_fantasy_points_ppr | 0.165 | 5 | 6 |
| WR | receiving_tds | Injury Status | 0.164 | 4 | 6 |
| TE | receiving_tds | Injury Status | 0.164 | 4 | 6 |


## 5. Prop distributions (forward-chained; lower CRPS is better; PIT max deviation 0 = perfectly calibrated shape; cover_50/80 should be 0.50/0.80)

| stat | method | n | crps | pit_max_dev | cover_50 | cover_80 |
|---|---|---|---|---|---|---|
| passing_attempts | M0_poisson_normal | 1376 | 5.1195 | 0.1212 | 0.3502 | 0.6142 |
| passing_attempts | M1_empirical | 1376 | 4.9220 | 0.0354 | 0.5060 | 0.7904 |
| passing_attempts | M2_fitted | 1376 | 4.9252 | 0.0350 | 0.5259 | 0.8200 |
| passing_attempts | M3_quantile_gb | 1376 | 4.9964 | 0.0576 | 0.4559 | 0.7289 |
| passing_completions | M0_poisson_normal | 1379 | 3.4991 | 0.0801 | 0.3916 | 0.6796 |
| passing_completions | M1_empirical | 1379 | 3.4202 | 0.0350 | 0.4837 | 0.7936 |
| passing_completions | M2_fitted | 1379 | 3.4255 | 0.0372 | 0.5111 | 0.8018 |
| passing_completions | M3_quantile_gb | 1379 | 3.4682 | 0.0575 | 0.4278 | 0.7145 |
| passing_interceptions | M0_poisson_normal | 1334 | 0.4265 | 0.0296 | 0.4932 | 0.7942 |
| passing_interceptions | M1_empirical | 1334 | 0.4192 | 0.0314 | 0.5169 | 0.8048 |
| passing_interceptions | M2_fitted | 1334 | 0.4178 | 0.0367 | 0.5127 | 0.8131 |
| passing_interceptions | M3_quantile_gb | 1334 | 0.4255 | 0.0353 | 0.5141 | 0.7935 |
| passing_tds | M0_poisson_normal | 1335 | 0.6041 | 0.0420 | 0.5634 | 0.8256 |
| passing_tds | M1_empirical | 1335 | 0.6059 | 0.0412 | 0.4881 | 0.7823 |
| passing_tds | M2_fitted | 1335 | 0.6043 | 0.0534 | 0.5086 | 0.8138 |
| passing_tds | M3_quantile_gb | 1335 | 0.6135 | 0.0434 | 0.5273 | 0.7891 |
| passing_yards | M0_poisson_normal | 1359 | 42.2860 | 0.0326 | 0.4987 | 0.8055 |
| passing_yards | M1_empirical | 1359 | 42.1988 | 0.0331 | 0.4888 | 0.8053 |
| passing_yards | M2_fitted | 1359 | 42.5683 | 0.0429 | 0.4815 | 0.7942 |
| passing_yards | M3_quantile_gb | 1359 | 42.1860 | 0.0506 | 0.4354 | 0.7231 |
| receiving_yards | M0_poisson_normal | 8132 | 15.4651 | 0.0340 | 0.5291 | 0.8059 |
| receiving_yards | M1_empirical | 8132 | 15.2642 | 0.0176 | 0.4999 | 0.7949 |
| receiving_yards | M2_fitted | 8132 | 15.2717 | 0.0165 | 0.4792 | 0.7837 |
| receiving_yards | M3_quantile_gb | 8132 | 15.2294 | 0.0337 | 0.4732 | 0.7458 |
| receptions | M0_poisson_normal | 7452 | 1.1696 | 0.0406 | 0.4328 | 0.7281 |
| receptions | M1_empirical | 7452 | 1.1623 | 0.0156 | 0.5145 | 0.8098 |
| receptions | M2_fitted | 7452 | 1.1574 | 0.0131 | 0.4931 | 0.7915 |
| receptions | M3_quantile_gb | 7452 | 1.1618 | 0.0365 | 0.4934 | 0.8278 |
| rushing_attempts | M0_poisson_normal | 3066 | 2.6828 | 0.1202 | 0.3565 | 0.6001 |
| rushing_attempts | M1_empirical | 3066 | 2.5913 | 0.0245 | 0.5298 | 0.8301 |
| rushing_attempts | M2_fitted | 3066 | 2.6162 | 0.0292 | 0.4996 | 0.7901 |
| rushing_attempts | M3_quantile_gb | 3066 | 2.6311 | 0.0283 | 0.4747 | 0.7636 |
| rushing_yards | M0_poisson_normal | 3620 | 15.0104 | 0.0447 | 0.5352 | 0.8079 |
| rushing_yards | M1_empirical | 3620 | 14.7522 | 0.0274 | 0.5157 | 0.8117 |
| rushing_yards | M2_fitted | 3620 | 14.8109 | 0.0184 | 0.4945 | 0.7924 |
| rushing_yards | M3_quantile_gb | 3620 | 14.9947 | 0.0393 | 0.4571 | 0.7464 |
| targets | M0_poisson_normal | 7788 | 1.5040 | 0.0597 | 0.4127 | 0.7000 |
| targets | M1_empirical | 7788 | 1.4858 | 0.0168 | 0.5165 | 0.8040 |
| targets | M2_fitted | 7788 | 1.4812 | 0.0179 | 0.4867 | 0.7824 |
| targets | M3_quantile_gb | 7788 | 1.4792 | 0.0275 | 0.4824 | 0.7885 |


P(over) at book-like lines (the median rounded to a half point, and offsets), Brier and calibration error (ECE), all test seasons:


| stat | method | brier | ece |
|---|---|---|---|
| passing_attempts | M0_poisson_normal | 0.2430 | 0.0966 |
| passing_attempts | M1_empirical | 0.2334 | 0.0442 |
| passing_attempts | M2_fitted | 0.2341 | 0.0520 |
| passing_attempts | M3_quantile_gb | 0.2383 | 0.0853 |
| passing_completions | M0_poisson_normal | 0.2310 | 0.0490 |
| passing_completions | M1_empirical | 0.2263 | 0.0417 |
| passing_completions | M2_fitted | 0.2271 | 0.0543 |
| passing_completions | M3_quantile_gb | 0.2315 | 0.0872 |
| passing_interceptions | M0_poisson_normal | 0.1895 | 0.0671 |
| passing_interceptions | M1_empirical | 0.1853 | 0.0325 |
| passing_interceptions | M2_fitted | 0.1847 | 0.0184 |
| passing_interceptions | M3_quantile_gb | 0.1876 | 0.0438 |
| passing_tds | M0_poisson_normal | 0.1900 | 0.0415 |
| passing_tds | M1_empirical | 0.1910 | 0.0476 |
| passing_tds | M2_fitted | 0.1903 | 0.0559 |
| passing_tds | M3_quantile_gb | 0.1923 | 0.0644 |
| passing_yards | M0_poisson_normal | 0.2325 | 0.0546 |
| passing_yards | M1_empirical | 0.2314 | 0.0540 |
| passing_yards | M2_fitted | 0.2358 | 0.0784 |
| passing_yards | M3_quantile_gb | 0.2318 | 0.0744 |
| receiving_yards | M0_poisson_normal | 0.2153 | 0.0454 |
| receiving_yards | M1_empirical | 0.2123 | 0.0213 |
| receiving_yards | M2_fitted | 0.2124 | 0.0233 |
| receiving_yards | M3_quantile_gb | 0.2123 | 0.0351 |
| receptions | M0_poisson_normal | 0.1933 | 0.0374 |
| receptions | M1_empirical | 0.1921 | 0.0212 |
| receptions | M2_fitted | 0.1915 | 0.0215 |
| receptions | M3_quantile_gb | 0.1911 | 0.0308 |
| rushing_attempts | M0_poisson_normal | 0.2022 | 0.0771 |
| rushing_attempts | M1_empirical | 0.1947 | 0.0296 |
| rushing_attempts | M2_fitted | 0.1969 | 0.0360 |
| rushing_attempts | M3_quantile_gb | 0.1983 | 0.0588 |
| rushing_yards | M0_poisson_normal | 0.2105 | 0.0543 |
| rushing_yards | M1_empirical | 0.2048 | 0.0281 |
| rushing_yards | M2_fitted | 0.2055 | 0.0299 |
| rushing_yards | M3_quantile_gb | 0.2095 | 0.0609 |
| targets | M0_poisson_normal | 0.2093 | 0.0438 |
| targets | M1_empirical | 0.2071 | 0.0202 |
| targets | M2_fitted | 0.2065 | 0.0198 |
| targets | M3_quantile_gb | 0.2055 | 0.0321 |


## 6. 2026 posted lines (weeks 3-7, the last priced line before kickoff; 2,410 lines): the model's P(over) against the books' de-vigged price

| stat | method | n | brier | mean_p | over_rate |
|---|---|---|---|---|---|
| ALL | book | 2410 | 0.2480 | 0.4965 | 0.4880 |
| ALL | M0_poisson_normal | 2410 | 0.2627 | 0.5157 | 0.4880 |
| ALL | M1_empirical | 2410 | 0.2567 | 0.4830 | 0.4880 |
| ALL | M2_fitted | 2410 | 0.2569 | 0.4740 | 0.4880 |
| ALL | M3_quantile_gb | 2410 | 0.2579 | 0.4692 | 0.4880 |


By stat:

| stat | method | n | brier | mean_p | over_rate |
|---|---|---|---|---|---|
| passing_attempts | book | 141 | 0.2481 | 0.4942 | 0.5319 |
| passing_attempts | M0_poisson_normal | 141 | 0.2964 | 0.4816 | 0.5319 |
| passing_attempts | M1_empirical | 141 | 0.2718 | 0.4698 | 0.5319 |
| passing_attempts | M2_fitted | 141 | 0.2746 | 0.4379 | 0.5319 |
| passing_attempts | M3_quantile_gb | 141 | 0.2807 | 0.4340 | 0.5319 |
| passing_interceptions | book | 135 | 0.2462 | 0.4992 | 0.5185 |
| passing_interceptions | M0_poisson_normal | 135 | 0.2461 | 0.4845 | 0.5185 |
| passing_interceptions | M1_empirical | 135 | 0.2465 | 0.4890 | 0.5185 |
| passing_interceptions | M2_fitted | 135 | 0.2486 | 0.4915 | 0.5185 |
| passing_interceptions | M3_quantile_gb | 135 | 0.2545 | 0.4660 | 0.5185 |
| passing_tds | book | 137 | 0.2349 | 0.4808 | 0.5182 |
| passing_tds | M0_poisson_normal | 137 | 0.2334 | 0.4854 | 0.5182 |
| passing_tds | M1_empirical | 137 | 0.2339 | 0.4838 | 0.5182 |
| passing_tds | M2_fitted | 137 | 0.2347 | 0.4631 | 0.5182 |
| passing_tds | M3_quantile_gb | 137 | 0.2410 | 0.4549 | 0.5182 |
| passing_yards | book | 141 | 0.2509 | 0.5014 | 0.5816 |
| passing_yards | M0_poisson_normal | 141 | 0.2742 | 0.5205 | 0.5816 |
| passing_yards | M1_empirical | 141 | 0.2739 | 0.5021 | 0.5816 |
| passing_yards | M2_fitted | 141 | 0.2833 | 0.4572 | 0.5816 |
| passing_yards | M3_quantile_gb | 141 | 0.2651 | 0.4945 | 0.5816 |
| receiving_yards | book | 682 | 0.2501 | 0.5026 | 0.4839 |
| receiving_yards | M0_poisson_normal | 682 | 0.2608 | 0.5523 | 0.4839 |
| receiving_yards | M1_empirical | 682 | 0.2580 | 0.4943 | 0.4839 |
| receiving_yards | M2_fitted | 682 | 0.2582 | 0.4926 | 0.4839 |
| receiving_yards | M3_quantile_gb | 682 | 0.2559 | 0.4898 | 0.4839 |
| receptions | book | 661 | 0.2472 | 0.4910 | 0.4690 |
| receptions | M0_poisson_normal | 661 | 0.2625 | 0.4902 | 0.4690 |
| receptions | M1_empirical | 661 | 0.2571 | 0.4820 | 0.4690 |
| receptions | M2_fitted | 661 | 0.2533 | 0.4779 | 0.4690 |
| receptions | M3_quantile_gb | 661 | 0.2531 | 0.4698 | 0.4690 |
| rushing_attempts | book | 211 | 0.2484 | 0.4976 | 0.4882 |
| rushing_attempts | M0_poisson_normal | 211 | 0.2543 | 0.5003 | 0.4882 |
| rushing_attempts | M1_empirical | 211 | 0.2454 | 0.4570 | 0.4882 |
| rushing_attempts | M2_fitted | 211 | 0.2474 | 0.4449 | 0.4882 |
| rushing_attempts | M3_quantile_gb | 211 | 0.2638 | 0.4297 | 0.4882 |
| rushing_yards | book | 302 | 0.2502 | 0.4985 | 0.4470 |
| rushing_yards | M0_poisson_normal | 302 | 0.2726 | 0.5414 | 0.4470 |
| rushing_yards | M1_empirical | 302 | 0.2604 | 0.4721 | 0.4470 |
| rushing_yards | M2_fitted | 302 | 0.2617 | 0.4658 | 0.4470 |
| rushing_yards | M3_quantile_gb | 302 | 0.2643 | 0.4613 | 0.4470 |


Betting the model's side when it disagrees with the book by at least the edge (ROI per unit):


| stat | method | edge_min | bets | win_rate | ci_lo | ci_hi | roi_at_-110 | roi_at_fair_price |
|---|---|---|---|---|---|---|---|---|
| ALL | M0_poisson_normal | 0.030 | 1929 | 0.504 | 0.482 | 0.526 | -0.038 | 0.012 |
| ALL | M0_poisson_normal | 0.050 | 1620 | 0.503 | 0.479 | 0.527 | -0.040 | 0.011 |
| ALL | M0_poisson_normal | 0.080 | 1159 | 0.496 | 0.467 | 0.525 | -0.053 | -0.004 |
| ALL | M0_poisson_normal | 0.120 | 720 | 0.493 | 0.457 | 0.530 | -0.059 | -0.008 |
| ALL | M1_empirical | 0.030 | 1788 | 0.497 | 0.474 | 0.520 | -0.052 | 0.004 |
| ALL | M1_empirical | 0.050 | 1422 | 0.496 | 0.470 | 0.522 | -0.054 | 0.007 |
| ALL | M1_empirical | 0.080 | 947 | 0.513 | 0.481 | 0.545 | -0.020 | 0.041 |
| ALL | M1_empirical | 0.120 | 559 | 0.528 | 0.486 | 0.569 | 0.007 | 0.070 |
| ALL | M2_fitted | 0.030 | 1821 | 0.502 | 0.480 | 0.525 | -0.041 | 0.013 |
| ALL | M2_fitted | 0.050 | 1466 | 0.503 | 0.478 | 0.529 | -0.039 | 0.015 |
| ALL | M2_fitted | 0.080 | 1029 | 0.506 | 0.476 | 0.537 | -0.033 | 0.023 |
| ALL | M2_fitted | 0.120 | 611 | 0.514 | 0.474 | 0.553 | -0.019 | 0.045 |
| ALL | M3_quantile_gb | 0.030 | 1916 | 0.500 | 0.478 | 0.522 | -0.045 | 0.008 |
| ALL | M3_quantile_gb | 0.050 | 1557 | 0.505 | 0.480 | 0.530 | -0.036 | 0.020 |
| ALL | M3_quantile_gb | 0.080 | 1110 | 0.522 | 0.492 | 0.551 | -0.004 | 0.058 |
| ALL | M3_quantile_gb | 0.120 | 653 | 0.515 | 0.476 | 0.553 | -0.018 | 0.044 |
| passing_attempts | M0_poisson_normal | 0.030 | 128 | 0.453 | 0.370 | 0.539 | -0.135 | -0.102 |
| passing_attempts | M0_poisson_normal | 0.050 | 109 | 0.422 | 0.334 | 0.516 | -0.194 | -0.162 |
| passing_attempts | M0_poisson_normal | 0.080 | 85 | 0.412 | 0.313 | 0.518 | -0.214 | -0.180 |
| passing_attempts | M0_poisson_normal | 0.120 | 60 | 0.350 | 0.242 | 0.476 | -0.332 | -0.303 |
| passing_attempts | M1_empirical | 0.030 | 106 | 0.396 | 0.308 | 0.491 | -0.244 | -0.211 |
| passing_attempts | M1_empirical | 0.050 | 87 | 0.379 | 0.285 | 0.484 | -0.276 | -0.246 |
| passing_attempts | M1_empirical | 0.080 | 60 | 0.433 | 0.316 | 0.559 | -0.173 | -0.132 |
| passing_attempts | M1_empirical | 0.120 | 32 | 0.500 | 0.336 | 0.664 | -0.045 | -0.008 |
| passing_attempts | M2_fitted | 0.030 | 114 | 0.404 | 0.318 | 0.495 | -0.230 | -0.205 |
| passing_attempts | M2_fitted | 0.050 | 95 | 0.368 | 0.278 | 0.469 | -0.297 | -0.273 |
| passing_attempts | M2_fitted | 0.080 | 55 | 0.364 | 0.249 | 0.496 | -0.306 | -0.276 |
| passing_attempts | M2_fitted | 0.120 | 28 | 0.357 | 0.207 | 0.542 | -0.318 | -0.277 |
| passing_attempts | M3_quantile_gb | 0.030 | 122 | 0.443 | 0.358 | 0.531 | -0.155 | -0.125 |
| passing_attempts | M3_quantile_gb | 0.050 | 102 | 0.461 | 0.367 | 0.557 | -0.120 | -0.088 |
| passing_attempts | M3_quantile_gb | 0.080 | 83 | 0.458 | 0.355 | 0.565 | -0.126 | -0.091 |
| passing_attempts | M3_quantile_gb | 0.120 | 60 | 0.467 | 0.346 | 0.591 | -0.109 | -0.075 |
| passing_interceptions | M0_poisson_normal | 0.030 | 107 | 0.561 | 0.466 | 0.651 | 0.071 | 0.122 |
| passing_interceptions | M0_poisson_normal | 0.050 | 85 | 0.541 | 0.436 | 0.643 | 0.033 | 0.084 |
| passing_interceptions | M0_poisson_normal | 0.080 | 59 | 0.559 | 0.433 | 0.678 | 0.068 | 0.103 |
| passing_interceptions | M0_poisson_normal | 0.120 | 32 | 0.594 | 0.423 | 0.745 | 0.134 | 0.181 |
| passing_interceptions | M1_empirical | 0.030 | 75 | 0.507 | 0.396 | 0.617 | -0.033 | 0.123 |
| passing_interceptions | M1_empirical | 0.050 | 44 | 0.477 | 0.338 | 0.621 | -0.089 | 0.085 |
| passing_interceptions | M2_fitted | 0.030 | 76 | 0.447 | 0.341 | 0.559 | -0.146 | 0.001 |
| passing_interceptions | M2_fitted | 0.050 | 37 | 0.378 | 0.241 | 0.539 | -0.278 | -0.109 |
| passing_interceptions | M3_quantile_gb | 0.030 | 93 | 0.419 | 0.324 | 0.521 | -0.199 | -0.091 |
| passing_interceptions | M3_quantile_gb | 0.050 | 54 | 0.370 | 0.254 | 0.504 | -0.293 | -0.176 |
| passing_interceptions | M3_quantile_gb | 0.080 | 25 | 0.440 | 0.267 | 0.629 | -0.160 | 0.003 |
| passing_tds | M0_poisson_normal | 0.030 | 82 | 0.585 | 0.477 | 0.686 | 0.118 | 0.183 |
| passing_tds | M0_poisson_normal | 0.050 | 62 | 0.565 | 0.441 | 0.681 | 0.078 | 0.159 |
| passing_tds | M0_poisson_normal | 0.080 | 26 | 0.577 | 0.389 | 0.745 | 0.101 | 0.149 |
| passing_tds | M1_empirical | 0.030 | 76 | 0.553 | 0.441 | 0.659 | 0.055 | 0.086 |
| passing_tds | M1_empirical | 0.050 | 51 | 0.529 | 0.395 | 0.659 | 0.011 | 0.090 |
| passing_tds | M1_empirical | 0.080 | 22 | 0.545 | 0.347 | 0.731 | 0.041 | 0.163 |
| passing_tds | M2_fitted | 0.030 | 76 | 0.539 | 0.428 | 0.647 | 0.030 | 0.061 |
| passing_tds | M2_fitted | 0.050 | 42 | 0.548 | 0.399 | 0.688 | 0.045 | 0.097 |
| passing_tds | M2_fitted | 0.080 | 21 | 0.476 | 0.283 | 0.676 | -0.091 | -0.042 |
| passing_tds | M3_quantile_gb | 0.030 | 91 | 0.495 | 0.394 | 0.595 | -0.056 | -0.012 |
| passing_tds | M3_quantile_gb | 0.050 | 67 | 0.522 | 0.405 | 0.637 | -0.003 | 0.032 |
| passing_tds | M3_quantile_gb | 0.080 | 37 | 0.459 | 0.310 | 0.616 | -0.123 | -0.023 |
| passing_tds | M3_quantile_gb | 0.120 | 18 | 0.500 | 0.290 | 0.710 | -0.045 | 0.051 |
| passing_yards | M0_poisson_normal | 0.030 | 105 | 0.457 | 0.365 | 0.552 | -0.127 | -0.088 |
| passing_yards | M0_poisson_normal | 0.050 | 87 | 0.448 | 0.348 | 0.553 | -0.144 | -0.112 |
| passing_yards | M0_poisson_normal | 0.080 | 62 | 0.419 | 0.305 | 0.543 | -0.199 | -0.168 |
| passing_yards | M0_poisson_normal | 0.120 | 34 | 0.382 | 0.239 | 0.550 | -0.270 | -0.243 |
| passing_yards | M1_empirical | 0.030 | 97 | 0.361 | 0.272 | 0.460 | -0.311 | -0.275 |
| passing_yards | M1_empirical | 0.050 | 70 | 0.329 | 0.230 | 0.445 | -0.373 | -0.335 |
| passing_yards | M1_empirical | 0.080 | 37 | 0.351 | 0.218 | 0.512 | -0.329 | -0.299 |
| passing_yards | M1_empirical | 0.120 | 17 | 0.412 | 0.216 | 0.640 | -0.214 | -0.178 |
| passing_yards | M2_fitted | 0.030 | 110 | 0.436 | 0.347 | 0.530 | -0.167 | -0.128 |
| passing_yards | M2_fitted | 0.050 | 95 | 0.411 | 0.317 | 0.511 | -0.216 | -0.180 |
| passing_yards | M2_fitted | 0.080 | 65 | 0.338 | 0.235 | 0.460 | -0.354 | -0.323 |
| passing_yards | M2_fitted | 0.120 | 37 | 0.243 | 0.134 | 0.401 | -0.536 | -0.515 |
| passing_yards | M3_quantile_gb | 0.030 | 114 | 0.482 | 0.393 | 0.573 | -0.079 | -0.029 |
| passing_yards | M3_quantile_gb | 0.050 | 89 | 0.494 | 0.393 | 0.596 | -0.056 | -0.006 |
| passing_yards | M3_quantile_gb | 0.080 | 67 | 0.522 | 0.405 | 0.637 | -0.003 | 0.050 |
| passing_yards | M3_quantile_gb | 0.120 | 35 | 0.543 | 0.382 | 0.695 | 0.036 | 0.091 |
| receiving_yards | M0_poisson_normal | 0.030 | 550 | 0.502 | 0.460 | 0.543 | -0.042 | 0.004 |
| receiving_yards | M0_poisson_normal | 0.050 | 456 | 0.513 | 0.467 | 0.559 | -0.020 | 0.027 |
| receiving_yards | M0_poisson_normal | 0.080 | 320 | 0.484 | 0.430 | 0.539 | -0.075 | -0.031 |
| receiving_yards | M0_poisson_normal | 0.120 | 182 | 0.505 | 0.433 | 0.577 | -0.035 | 0.012 |
| receiving_yards | M1_empirical | 0.030 | 516 | 0.504 | 0.461 | 0.547 | -0.038 | 0.011 |
| receiving_yards | M1_empirical | 0.050 | 419 | 0.513 | 0.465 | 0.561 | -0.020 | 0.030 |
| receiving_yards | M1_empirical | 0.080 | 291 | 0.526 | 0.468 | 0.582 | 0.004 | 0.057 |
| receiving_yards | M1_empirical | 0.120 | 176 | 0.528 | 0.455 | 0.601 | 0.009 | 0.064 |
| receiving_yards | M2_fitted | 0.030 | 526 | 0.506 | 0.463 | 0.548 | -0.035 | 0.014 |
| receiving_yards | M2_fitted | 0.050 | 443 | 0.517 | 0.470 | 0.563 | -0.013 | 0.035 |
| receiving_yards | M2_fitted | 0.080 | 330 | 0.515 | 0.461 | 0.569 | -0.017 | 0.034 |
| receiving_yards | M2_fitted | 0.120 | 197 | 0.558 | 0.489 | 0.626 | 0.066 | 0.123 |
| receiving_yards | M3_quantile_gb | 0.030 | 531 | 0.514 | 0.472 | 0.556 | -0.018 | 0.032 |
| receiving_yards | M3_quantile_gb | 0.050 | 441 | 0.519 | 0.473 | 0.566 | -0.009 | 0.044 |
| receiving_yards | M3_quantile_gb | 0.080 | 304 | 0.543 | 0.487 | 0.598 | 0.036 | 0.093 |
| receiving_yards | M3_quantile_gb | 0.120 | 159 | 0.516 | 0.439 | 0.592 | -0.015 | 0.045 |
| receptions | M0_poisson_normal | 0.030 | 531 | 0.501 | 0.459 | 0.543 | -0.044 | 0.015 |
| receptions | M0_poisson_normal | 0.050 | 457 | 0.499 | 0.453 | 0.545 | -0.048 | 0.010 |
| receptions | M0_poisson_normal | 0.080 | 328 | 0.524 | 0.470 | 0.578 | 0.001 | 0.060 |
| receptions | M0_poisson_normal | 0.120 | 209 | 0.488 | 0.421 | 0.555 | -0.068 | -0.011 |
| receptions | M1_empirical | 0.030 | 520 | 0.506 | 0.463 | 0.549 | -0.034 | 0.031 |
| receptions | M1_empirical | 0.050 | 432 | 0.502 | 0.455 | 0.549 | -0.041 | 0.029 |
| receptions | M1_empirical | 0.080 | 292 | 0.514 | 0.457 | 0.570 | -0.019 | 0.047 |
| receptions | M1_empirical | 0.120 | 178 | 0.511 | 0.438 | 0.584 | -0.024 | 0.061 |
| receptions | M2_fitted | 0.030 | 507 | 0.523 | 0.479 | 0.566 | -0.002 | 0.061 |
| receptions | M2_fitted | 0.050 | 421 | 0.527 | 0.480 | 0.575 | 0.007 | 0.070 |
| receptions | M2_fitted | 0.080 | 291 | 0.519 | 0.462 | 0.576 | -0.009 | 0.057 |
| receptions | M2_fitted | 0.120 | 167 | 0.515 | 0.440 | 0.590 | -0.017 | 0.076 |
| receptions | M3_quantile_gb | 0.030 | 538 | 0.515 | 0.473 | 0.557 | -0.017 | 0.043 |
| receptions | M3_quantile_gb | 0.050 | 434 | 0.516 | 0.469 | 0.563 | -0.015 | 0.057 |
| receptions | M3_quantile_gb | 0.080 | 302 | 0.536 | 0.480 | 0.592 | 0.024 | 0.104 |
| receptions | M3_quantile_gb | 0.120 | 164 | 0.518 | 0.442 | 0.593 | -0.011 | 0.067 |
| rushing_attempts | M0_poisson_normal | 0.030 | 182 | 0.538 | 0.466 | 0.609 | 0.028 | 0.083 |
| rushing_attempts | M0_poisson_normal | 0.050 | 155 | 0.542 | 0.463 | 0.618 | 0.035 | 0.091 |
| rushing_attempts | M0_poisson_normal | 0.080 | 137 | 0.562 | 0.478 | 0.642 | 0.073 | 0.135 |
| rushing_attempts | M0_poisson_normal | 0.120 | 105 | 0.562 | 0.466 | 0.653 | 0.073 | 0.149 |
| rushing_attempts | M1_empirical | 0.030 | 172 | 0.552 | 0.478 | 0.625 | 0.054 | 0.116 |
| rushing_attempts | M1_empirical | 0.050 | 146 | 0.568 | 0.487 | 0.646 | 0.085 | 0.156 |
| rushing_attempts | M1_empirical | 0.080 | 109 | 0.578 | 0.484 | 0.666 | 0.103 | 0.175 |
| rushing_attempts | M1_empirical | 0.120 | 74 | 0.608 | 0.494 | 0.711 | 0.161 | 0.223 |
| rushing_attempts | M2_fitted | 0.030 | 169 | 0.538 | 0.463 | 0.612 | 0.028 | 0.085 |
| rushing_attempts | M2_fitted | 0.050 | 141 | 0.546 | 0.464 | 0.626 | 0.043 | 0.103 |
| rushing_attempts | M2_fitted | 0.080 | 103 | 0.592 | 0.496 | 0.682 | 0.131 | 0.204 |
| rushing_attempts | M2_fitted | 0.120 | 79 | 0.582 | 0.472 | 0.685 | 0.112 | 0.189 |
| rushing_attempts | M3_quantile_gb | 0.030 | 181 | 0.503 | 0.431 | 0.575 | -0.040 | 0.008 |
| rushing_attempts | M3_quantile_gb | 0.050 | 164 | 0.506 | 0.430 | 0.582 | -0.034 | 0.011 |
| rushing_attempts | M3_quantile_gb | 0.080 | 138 | 0.536 | 0.453 | 0.617 | 0.024 | 0.071 |
| rushing_attempts | M3_quantile_gb | 0.120 | 106 | 0.538 | 0.443 | 0.630 | 0.027 | 0.077 |
| rushing_yards | M0_poisson_normal | 0.030 | 244 | 0.484 | 0.422 | 0.546 | -0.077 | -0.032 |
| rushing_yards | M0_poisson_normal | 0.050 | 209 | 0.493 | 0.426 | 0.560 | -0.059 | -0.014 |
| rushing_yards | M0_poisson_normal | 0.080 | 142 | 0.437 | 0.358 | 0.519 | -0.166 | -0.124 |
| rushing_yards | M0_poisson_normal | 0.120 | 93 | 0.495 | 0.395 | 0.594 | -0.056 | -0.011 |
| rushing_yards | M1_empirical | 0.030 | 226 | 0.500 | 0.435 | 0.565 | -0.045 | -0.002 |
| rushing_yards | M1_empirical | 0.050 | 173 | 0.497 | 0.423 | 0.571 | -0.051 | -0.008 |
| rushing_yards | M1_empirical | 0.080 | 122 | 0.516 | 0.429 | 0.603 | -0.014 | 0.030 |
| rushing_yards | M1_empirical | 0.120 | 72 | 0.500 | 0.387 | 0.613 | -0.045 | -0.008 |
| rushing_yards | M2_fitted | 0.030 | 243 | 0.510 | 0.448 | 0.572 | -0.026 | 0.017 |
| rushing_yards | M2_fitted | 0.050 | 192 | 0.516 | 0.445 | 0.585 | -0.016 | 0.026 |
| rushing_yards | M2_fitted | 0.080 | 153 | 0.529 | 0.451 | 0.607 | 0.011 | 0.055 |
| rushing_yards | M2_fitted | 0.120 | 102 | 0.520 | 0.424 | 0.614 | -0.008 | 0.033 |
| rushing_yards | M3_quantile_gb | 0.030 | 246 | 0.504 | 0.442 | 0.566 | -0.038 | 0.006 |
| rushing_yards | M3_quantile_gb | 0.050 | 206 | 0.505 | 0.437 | 0.572 | -0.036 | 0.009 |
| rushing_yards | M3_quantile_gb | 0.080 | 154 | 0.500 | 0.422 | 0.578 | -0.045 | -0.003 |
| rushing_yards | M3_quantile_gb | 0.120 | 102 | 0.490 | 0.395 | 0.586 | -0.064 | -0.023 |


## 7. Anytime TD (RB/WR/TE)

| test_season | method | n | brier | logloss | mean_p | rate | ece |
|---|---|---|---|---|---|---|---|
| 2023 | poisson | 2582 | 0.1775 | 0.5340 | 0.2550 | 0.2552 | 0.0271 |
| 2023 | logistic | 2582 | 0.1774 | 0.5343 | 0.2428 | 0.2552 | 0.0187 |
| 2023 | boosted | 2582 | 0.1818 | 0.5464 | 0.2463 | 0.2552 | 0.0296 |
| 2024 | poisson | 2617 | 0.1839 | 0.5502 | 0.2590 | 0.2740 | 0.0241 |
| 2024 | logistic | 2617 | 0.1847 | 0.5518 | 0.2489 | 0.2740 | 0.0278 |
| 2024 | boosted | 2617 | 0.1869 | 0.5568 | 0.2529 | 0.2740 | 0.0310 |
| 2025 | poisson | 2672 | 0.1819 | 0.5454 | 0.2598 | 0.2668 | 0.0203 |
| 2025 | logistic | 2672 | 0.1820 | 0.5457 | 0.2557 | 0.2668 | 0.0148 |
| 2025 | boosted | 2672 | 0.1810 | 0.5421 | 0.2598 | 0.2668 | 0.0228 |
| 2026 | poisson | 844 | 0.1901 | 0.5677 | 0.2662 | 0.2820 | 0.0380 |
| 2026 | logistic | 844 | 0.1897 | 0.5657 | 0.2624 | 0.2820 | 0.0360 |
| 2026 | boosted | 844 | 0.1905 | 0.5674 | 0.2584 | 0.2820 | 0.0609 |
