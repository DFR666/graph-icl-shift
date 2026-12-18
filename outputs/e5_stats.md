# E5 paired statistics

Paired by (dataset, configuration, seed). Bootstrap 95% CI (10,000 resamples) of the mean difference; two-sided Wilcoxon signed-rank p. Accuracy differences are in percentage points (pp); ECE differences are absolute.

## E1 real-graph baselines: Ephris - baseline (accuracy pp)

| Regime | Baseline | n | mean diff pp | 95% CI | wins/losses | p |
| --- | --- | --- | --- | --- | --- | --- |
| high | APPNP | 25 | +19.75 | [+13.87, +25.28] | 22/2 | 2.7e-05 |
| high | GAT | 25 | +22.37 | [+16.29, +28.57] | 24/1 | 1.6e-05 |
| high | GCN | 25 | +19.14 | [+13.89, +24.19] | 24/1 | 1.6e-05 |
| high | LP | 25 | +28.76 | [+21.19, +35.97] | 25/0 | 1.2e-05 |
| high | MLP | 25 | +8.80 | [+7.48, +10.15] | 25/0 | 1.2e-05 |
| high | SAGE | 25 | +8.12 | [+5.72, +10.66] | 24/1 | 2.5e-05 |
| low | APPNP | 25 | +12.95 | [+5.18, +20.64] | 18/7 | 0.003781 |
| low | GAT | 25 | +10.30 | [+4.23, +16.05] | 18/7 | 0.005579 |
| low | GCN | 25 | +8.08 | [+2.74, +13.51] | 17/7 | 0.014005 |
| low | LP | 25 | +22.14 | [+12.97, +31.60] | 17/8 | 0.001027 |
| low | MLP | 25 | +1.99 | [-1.50, +5.82] | 11/14 | 0.798239 |
| low | SAGE | 25 | +5.92 | [+2.06, +9.80] | 17/7 | 0.014005 |
| all | APPNP | 50 | +16.35 | [+11.31, +21.18] | 40/9 | 1e-06 |
| all | GAT | 50 | +16.34 | [+11.69, +20.99] | 42/8 | 1e-06 |
| all | GCN | 50 | +13.61 | [+9.52, +17.71] | 41/8 | 1e-06 |
| all | LP | 50 | +25.45 | [+19.30, +31.44] | 42/8 | 0.0 |
| all | MLP | 50 | +5.39 | [+3.16, +7.54] | 36/14 | 6.2e-05 |
| all | SAGE | 50 | +7.02 | [+4.68, +9.38] | 41/8 | 3e-06 |

## E2 CSBM: structure gain (Ephris - Ephris-noEdge, accuracy pp), s=0.5, high

| h | n | gain pp | 95% CI | wins/losses | p |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 3 | +18.6 | [+18.0, +19.0] | 3/0 | 0.25 |
| 0.3 | 3 | +0.1 | [-0.8, +0.6] | 2/1 | 1.0 |
| 0.5 | 3 | +14.0 | [+12.4, +15.2] | 3/0 | 0.25 |
| 0.7 | 3 | +23.5 | [+22.9, +24.8] | 3/0 | 0.25 |
| 0.9 | 3 | +23.9 | [+23.4, +24.9] | 3/0 | 0.25 |

## E3 distribution shifts: Ephris - method (accuracy pp)

| Subset | Method | n | mean diff pp | 95% CI | wins/losses | p |
| --- | --- | --- | --- | --- | --- | --- |
| distribution_shifts | GILT | 144 | +33.23 | [+30.46, +35.97] | 141/2 | 0.0 |
| distribution_shifts | GCN | 180 | +21.35 | [+19.13, +23.61] | 168/11 | 0.0 |
| distribution_shifts | SAGE | 180 | +8.19 | [+6.97, +9.49] | 157/18 | 0.0 |
| distribution_shifts | APPNP | 180 | +23.72 | [+21.39, +26.02] | 167/12 | 0.0 |
| distribution_shifts | LP | 180 | +28.73 | [+25.97, +31.50] | 171/6 | 0.0 |
| distribution_shifts | MLP | 180 | +13.46 | [+11.67, +15.34] | 164/10 | 0.0 |
| budget | GILT | 48 | +19.85 | [+13.72, +25.81] | 39/9 | 2e-06 |
| budget | GCN | 60 | +7.10 | [+3.27, +11.15] | 39/21 | 0.002511 |
| budget | SAGE | 60 | +5.20 | [+2.31, +8.21] | 41/18 | 0.000815 |
| budget | APPNP | 60 | +13.24 | [+7.84, +18.58] | 39/21 | 0.000246 |
| budget | LP | 60 | +23.03 | [+15.93, +30.06] | 47/13 | 1e-06 |
| budget | MLP | 60 | +2.92 | [+0.08, +5.83] | 30/29 | 0.113808 |

## E3 distribution shifts: Ephris - method (ECE; negative = Ephris lower ECE; wins/losses = pairs where Ephris ECE is higher/lower)

| Method | n | mean diff | 95% CI | Ephris higher/lower | p |
| --- | --- | --- | --- | --- | --- |
| GILT | 144 | -0.1150 | [-0.1334, -0.0972] | 21/123 | 0.0 |
| GCN | 180 | -0.0654 | [-0.0767, -0.0545] | 33/147 | 0.0 |
| SAGE | 180 | -0.0429 | [-0.0516, -0.0348] | 31/149 | 0.0 |
| APPNP | 180 | -0.0885 | [-0.1001, -0.0769] | 29/151 | 0.0 |
| LP | 180 | -0.0788 | [-0.0913, -0.0668] | 31/149 | 0.0 |
| MLP | 180 | -0.0613 | [-0.0702, -0.0527] | 24/156 | 0.0 |

## E4 fixes vs full-context Ephris (accuracy pp / ECE)

| Fix | n | dAcc pp | 95% CI | dECE | 95% CI | p(acc) |
| --- | --- | --- | --- | --- | --- | --- |
| Ephris-75 | 104 | -1.78 | [-2.71, -0.90] | +0.0150 | [+0.0072, +0.0229] | 0.000298 |
| Ephris+F2 | 104 | -2.23 | [-3.55, -0.95] | +0.0401 | [+0.0290, +0.0511] | 5e-05 |
| Ephris+F3 | 104 | -1.78 | [-2.71, -0.91] | +0.0045 | [-0.0070, +0.0176] | 0.000298 |
| Ephris+F3a | 104 | -1.71 | [-2.61, -0.82] | +0.0071 | [-0.0047, +0.0207] | 0.000595 |
| Ephris+F2+F3 | 104 | -2.23 | [-3.56, -0.93] | +0.0079 | [-0.0034, +0.0210] | 5e-05 |

## E4 fixes vs matched control Ephris-75

| Fix | n | dAcc pp | 95% CI | dECE | 95% CI | p(acc) | p(ECE) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ephris+F2 | 104 | -0.45 | [-1.41, +0.46] | +0.0251 | [+0.0155, +0.0348] | 0.283313 | 7e-06 |
| Ephris+F3 | 104 | +0.00 | [+0.00, +0.00] | -0.0105 | [-0.0238, +0.0043] | None | 0.000429 |
| Ephris+F3a | 104 | +0.07 | [-0.07, +0.20] | -0.0079 | [-0.0218, +0.0077] | 0.090881 | 0.001913 |
| Ephris+F2+F3 | 104 | -0.45 | [-1.41, +0.47] | -0.0071 | [-0.0209, +0.0081] | 0.283313 | 0.00259 |

## E4 F2 in the Cora low-budget failure regime (vs full-context Ephris)

| Level | n | Ephris acc | Ephris-75 acc | F2 acc | F2+F3 acc | F2 dAcc pp | F2 ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| k3 | 2 | 34.9 | 35.2 | 52.9 | 52.9 | +18.0 | 0.112 |
| k5 | 2 | 56.6 | 49.6 | 61.5 | 61.5 | +4.9 | 0.134 |
| k10 | 2 | 72.6 | 68.4 | 71.4 | 71.4 | -1.2 | 0.124 |

## E4 F1: PPR - random context selection (accuracy pp)

- n=48, mean diff -2.17 pp, 95% CI [-5.20, +0.83], wins/losses 20/27, Wilcoxon p=0.16561
