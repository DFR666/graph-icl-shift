# E25: L2-normalized hardened baselines on the 64-cell shift suite

cells: 64 (4 graphs x 16 shifts), seeds 42/0/1; GCN L1 is the E3 fixed-protocol row (no hardened L1 run under shift)

| method | L1 acc (%) | L2 acc (%) | L2 - L1 (pp) | 95% CI | L1 ECE | L2 ECE |
|---|---|---|---|---|---|---|
| Ephris | 79.58 | - | - | - | 0.0970 | - |
| LP | 47.34 | - | - | - | 0.1774 | - |
| GCN | 58.30 | 59.61 | - | - | 0.1653 | 0.2232 |
| SAGE | 71.36 | 74.44 | +3.08 | [+2.32, +3.85] | 0.1338 | 0.1133 |
| APPNP | 55.97 | 58.71 | +2.75 | [+1.30, +4.26] | 0.1872 | 0.2014 |
| GPRGNN | 68.28 | 71.69 | +3.41 | [+2.50, +4.33] | 0.1486 | 0.1538 |
| H2GCN | 73.40 | 75.60 | +2.20 | [+1.26, +3.12] | 0.1303 | 0.1389 |
| MLP | 68.64 | 73.42 | +4.78 | [+3.57, +6.12] | 0.1533 | 0.1054 |

Ephris - best baseline (L1 inputs): cell mean +2.34 pp, median +2.40, best/tied 48/64; paired n=192, +1.79 pp, 95% CI [+0.59, +2.93], wins/losses 124/55, p=3e-06; dECE -0.0336 (p=0.0); non-noise mean +1.10 pp.

Ephris - best baseline (L2 inputs): cell mean +0.11 pp, median +1.07, best/tied 41/64; paired n=192, -0.78 pp, 95% CI [-1.89, +0.25], wins/losses 95/80, p=0.267569; dECE -0.0001 (p=0.958624); non-noise mean -0.55 pp.

| family | n | Ephris | best L1 | gap L1 | best L2 | gap L2 | Ephris ECE | best L1 ECE | best L2 ECE |
|---|---|---|---|---|---|---|---|---|---|
| homophily | 16 | 85.93 | 83.12 | +2.80 | 84.29 | +1.64 | 0.0761 | 0.1103 | 0.0731 |
| feature_noise | 16 | 85.63 | 79.57 | +6.06 | 83.53 | +2.10 | 0.0759 | 0.1320 | 0.0939 |
| query_prior | 4 | 89.74 | 87.09 | +2.64 | 88.01 | +1.73 | 0.0777 | 0.0958 | 0.0729 |
| context_imbalance | 4 | 81.79 | 75.36 | +6.42 | 76.89 | +4.90 | 0.0759 | 0.0941 | 0.1449 |
| degree | 8 | 89.41 | 85.03 | +4.38 | 86.15 | +3.25 | 0.1347 | 0.1646 | 0.1076 |
| budget | 16 | 59.18 | 63.13 | -3.95 | 65.75 | -6.57 | 0.1301 | 0.1773 | 0.1209 |

Source: `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`, `outputs/e25_l2_tuning.json`, `outputs/e25_l2_stress.json`; script `e25_l2_analyze.py`.
