## Table 9b. L2-normalized hardened baselines on the 64 shifted cells (E25)

| method | L1 acc (%) | L2 acc (%) | L2 - L1 (pp) | 95% CI | L1 ECE | L2 ECE |
|---|---|---|---|---|---|---|
| Ephris | 79.58 | - | - | - | 0.0970 | - |
| LP | 47.34 | - | - | - | 0.1774 | - |
| GCN | 58.30* | 59.61 | - | - | 0.1653 | 0.2232 |
| GraphSAGE | 71.36 | 74.44 | +3.08 | [+2.32, +3.85] | 0.1338 | 0.1133 |
| APPNP | 55.97 | 58.71 | +2.75 | [+1.30, +4.26] | 0.1872 | 0.2014 |
| GPRGNN | 68.28 | 71.69 | +3.41 | [+2.50, +4.33] | 0.1486 | 0.1538 |
| H2GCN | 73.40 | 75.60 | +2.20 | [+1.26, +3.12] | 0.1303 | 0.1389 |
| MLP | 68.64 | 73.42 | +4.78 | [+3.57, +6.12] | 0.1533 | 0.1054 |

| family | n | Ephris | best L1 | gap L1 (pp) | best L2 | gap L2 (pp) | Ephris ECE | best L1 ECE | best L2 ECE |
|---|---|---|---|---|---|---|---|---|---|
| homophily | 16 | 85.93 | 83.12 | +2.80 | 84.29 | +1.64 | 0.0761 | 0.1103 | 0.0731 |
| feature_noise | 16 | 85.63 | 79.57 | +6.06 | 83.53 | +2.10 | 0.0759 | 0.1320 | 0.0939 |
| query_prior | 4 | 89.74 | 87.09 | +2.64 | 88.01 | +1.73 | 0.0777 | 0.0958 | 0.0729 |
| context_imbalance | 4 | 81.79 | 75.36 | +6.42 | 76.89 | +4.90 | 0.0759 | 0.0941 | 0.1449 |
| degree | 8 | 89.41 | 85.03 | +4.38 | 86.15 | +3.25 | 0.1347 | 0.1646 | 0.1076 |
| budget | 16 | 59.18 | 63.13 | -3.95 | 65.75 | -6.57 | 0.1301 | 0.1773 | 0.1209 |

Note: E25 reruns the seven feature-based baselines with row-L2-normalized inputs, hyperparameters re-selected by three-fold cross-validation on the clean graph under L2 inputs (84 tuning records), 200 full-batch epochs; 1,428 shifted records, no errors. LP uses labels and edges only and Ephris uses raw features, so neither changes. *GCN L1 is the E3 fixed-protocol row (no hardened L1 run under shift); its L2 row uses the same CV protocol as the other baselines. Top: paired L2 - L1 per method over 192 (cell, seed) records. Bottom: paired over the same 192 records, Ephris - best baseline is +1.79 pp under L1 (95% CI [+0.60, +2.94], 124 wins, 55 losses, p = 3 x 10^-6) and -0.78 pp under L2 (95% CI [-1.89, +0.25], 95 wins, 80 losses, p = 0.27); cell means are +2.34 against +0.11 pp, best or tied in 48 against 41 of 64 cells, and the non-noise mean is +1.10 against -0.55 pp. Under L2 the overall ECE gap vanishes (-0.0001, p = 0.96) and the best L2 baseline has lower ECE than Ephris in the homophily, query-prior and degree families. Source: `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`, `outputs/e25_l2_tuning.json`, `outputs/e25_l2_stress.json`, `outputs/e25_l2_stats.json`.
