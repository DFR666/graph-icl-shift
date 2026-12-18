# E6b hardened baselines under structural shift (4 graphs x 17 configs, seeds 42/0/1)

records: E3 1530 + E6b 1020 = 2550; cells: 68

Missing (cell, method) pairs: 0

## Overall shifted cells (68 - 4 clean = 64 cells)

| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris |
| --- | --- | --- | --- | --- |
| Ephris | 79.58 | 0.0970 | +0.00 | +0.0000 |
| SAGE | 71.36 | 0.1338 | -8.22 | +0.0368 |
| APPNP | 55.97 | 0.1872 | -23.62 | +0.0902 |
| GPRGNN | 68.28 | 0.1486 | -11.30 | +0.0516 |
| H2GCN | 73.40 | 0.1303 | -6.18 | +0.0333 |
| MLP | 68.64 | 0.1533 | -10.94 | +0.0563 |
| LP | 47.34 | 0.1774 | -32.25 | +0.0804 |

## Best method per shifted cell (64 cells)

- Ephris: strictly best 46, tied for best 2
- SAGE: strictly best 1, tied for best 0
- APPNP: strictly best 3, tied for best 0
- GPRGNN: strictly best 4, tied for best 1
- H2GCN: strictly best 0, tied for best 2
- MLP: strictly best 6, tied for best 1
- LP: strictly best 1, tied for best 0

Note: strict-best counts sum to 61; the remaining 3 cells are ties (Ephris-H2GCN on cornell k1, Ephris-MLP on texas degree bottom25, GPRGNN-H2GCN on texas h0.7).

Ephris - best hardened baseline: mean +2.34 pp, median +2.40 pp, min -27.38, max +15.05, wins/ties 48/64

## Per shift family: Ephris - best hardened baseline (pp)

| Shift | Ephris acc | Best baseline acc | Gap (pp) | Ephris ECE | Best baseline ECE |
| --- | --- | --- | --- | --- | --- |
| homophily | 85.93 | 83.12 | +2.80 | 0.0761 | 0.1103 |
| feature_noise | 85.63 | 79.57 | +6.06 | 0.0759 | 0.1320 |
| query_prior | 89.74 | 87.09 | +2.64 | 0.0777 | 0.0958 |
| context_imbalance | 81.79 | 75.36 | +6.42 | 0.0759 | 0.0941 |
| degree | 89.41 | 85.03 | +4.38 | 0.1347 | 0.1646 |
| budget | 59.18 | 63.13 | -3.95 | 0.1301 | 0.1773 |

## Per dataset (shifted cells)

| Dataset | Ephris | Best baseline | Gap (pp) | Ephris wins/ties |
| --- | --- | --- | --- | --- |
| cora | 77.48 | 80.15 | -2.67 | 7/16 |
| cornell | 76.17 | 73.37 | +2.80 | 13/16 |
| texas | 80.57 | 78.08 | +2.50 | 13/16 |
| wisconsin | 84.09 | 77.36 | +6.74 | 15/16 |

## Old E1-protocol baselines vs E6-hardened baselines (mean acc %, 64 shifted cells)

| Method | Old protocol | Hardened | Delta (pp) |
| --- | --- | --- | --- |
| GCN | 58.30 | 58.30 | +0.00 |
| SAGE | 70.39 | 71.36 | +0.97 |
| APPNP | 54.70 | 55.97 | +1.26 |
| MLP | 67.85 | 68.64 | +0.79 |

## Cells where Ephris is not the best (gap < -0.01 pp)

| Dataset | Shift | Level | Ephris | Best method | Best acc | Gap (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| cora | budget | k1 | 20.75 | LP | 38.99 | -18.24 |
| cora | budget | k10 | 71.34 | GPRGNN | 76.79 | -5.45 |
| cora | budget | k20 | 78.23 | APPNP | 80.69 | -2.45 |
| cora | budget | k3 | 40.96 | APPNP | 68.34 | -27.38 |
| cora | degree | bottom25 | 86.79 | APPNP | 87.57 | -0.79 |
| cora | degree | top25 | 89.15 | SAGE | 89.74 | -0.59 |
| cora | feature_noise | snr10 | 88.78 | GPRGNN | 88.86 | -0.07 |
| cora | feature_noise | snr20 | 88.95 | GPRGNN | 89.30 | -0.34 |
| cora | query_prior | rho0.5 | 89.75 | GPRGNN | 89.93 | -0.18 |
| cornell | budget | k10 | 68.17 | MLP | 76.94 | -8.77 |
| cornell | budget | k20 | 82.25 | MLP | 85.51 | -3.26 |
| cornell | budget | k3 | 42.06 | MLP | 44.64 | -2.58 |
| texas | budget | k10 | 69.72 | MLP | 76.06 | -6.34 |
| texas | budget | k3 | 49.80 | MLP | 59.22 | -9.41 |
| texas | homophily | h0.7 | 93.84 | GPRGNN | 97.10 | -3.26 |
| wisconsin | budget | k10 | 71.78 | MLP | 73.43 | -1.65 |

