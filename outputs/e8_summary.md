# E8 F2R summary

records: 210; datasets: citeseer, cora, cornell, pubmed, reed98, texas, wisconsin; seeds: [0, 1, 42]

## Overall shifted cells (all datasets, non-clean configs)

| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris |
| --- | --- | --- | --- | --- |
| Ephris | 52.87 | 0.1301 | +0.00 | +0.0000 |
| Ephris-75 | 49.82 | 0.1408 | -3.05 | +0.0107 |
| Ephris+F2 | 51.68 | 0.1261 | -1.19 | -0.0040 |
| Ephris+F2R | 54.29 | 0.1396 | +1.42 | +0.0095 |
| Ephris+F2R+T | 54.29 | 0.1469 | +1.42 | +0.0168 |

Triggered shifted cells: 18/42

| Dataset | Shift | Level | k_hat | h_feat | h_hat | Trigger |
| --- | --- | --- | --- | --- | --- | --- |
| citeseer | budget | k3 | 3.0 | 4.366 | None | True |
| citeseer | budget | k5 | 5.0 | 4.366 | None | True |
| cora | budget | k3 | 3.0 | 3.006 | None | True |
| cora | budget | k5 | 5.0 | 3.006 | 0.5 | True |
| pubmed | budget | k3 | 3.0 | 3.797 | None | True |
| pubmed | budget | k5 | 5.0 | 3.797 | None | True |

## Per shift family (mean over datasets and levels)

| Shift | Ephris acc | F2R acc | dAcc (pp) | Ephris ECE | F2R ECE | dECE |
| --- | --- | --- | --- | --- | --- | --- |
| budget | 52.87 | 54.29 | +1.42 | 0.1301 | 0.1396 | +0.0095 |

## Per dataset (shifted cells)

| Dataset | Ephris acc | Ephris-75 acc | F2 acc | F2R acc | dF2R vs Ephris (pp) | trigger rate |
| --- | --- | --- | --- | --- | --- | --- |
| citeseer | 44.11 | 38.69 | 40.20 | 40.20 | -3.91 | 1.00 |
| cora | 48.98 | 43.56 | 57.42 | 57.42 | +8.44 | 1.00 |
| cornell | 48.36 | 45.64 | 41.84 | 48.36 | +0.00 | 0.00 |
| pubmed | 56.53 | 52.86 | 61.97 | 61.97 | +5.44 | 1.00 |
| reed98 | 50.72 | 47.34 | 49.92 | 50.72 | +0.00 | 0.00 |
| texas | 59.47 | 57.00 | 53.67 | 59.47 | +0.00 | 0.00 |
| wisconsin | 61.91 | 63.68 | 56.75 | 61.91 | +0.00 | 0.00 |

## Budget cells (per dataset and k)

| Dataset | Level | Ephris | Ephris-75 | F2 | F2R | F2R+T | trigger | lambda(F2) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| citeseer | k3 | 41.32 | 32.33 | 31.11 | 31.11 | 31.11 | True | 0.33 |
| citeseer | k5 | 46.90 | 45.05 | 49.30 | 49.30 | 49.30 | True | 0.33 |
| cora | k3 | 41.07 | 36.45 | 56.17 | 56.17 | 56.17 | True | 0.5 |
| cora | k5 | 56.89 | 50.67 | 58.67 | 58.67 | 58.67 | True | 0.25 |
| cornell | k3 | 41.87 | 37.90 | 37.90 | 41.87 | 41.87 | False | 0.08 |
| cornell | k5 | 54.85 | 53.38 | 45.78 | 54.85 | 54.85 | False | 0.42 |
| pubmed | k3 | 53.59 | 47.45 | 58.10 | 58.10 | 58.10 | True | 0.67 |
| pubmed | k5 | 59.48 | 58.28 | 65.85 | 65.85 | 65.85 | True | 0.67 |
| reed98 | k3 | 51.42 | 45.52 | 52.58 | 51.42 | 51.42 | False | 0.58 |
| reed98 | k5 | 50.02 | 49.16 | 47.25 | 50.02 | 50.02 | False | 0.33 |
| texas | k3 | 49.80 | 45.69 | 39.02 | 49.80 | 49.80 | False | 0.17 |
| texas | k5 | 69.14 | 68.31 | 68.31 | 69.14 | 69.14 | False | 0.08 |
| wisconsin | k3 | 61.86 | 61.72 | 54.94 | 61.86 | 61.86 | False | 0.17 |
| wisconsin | k5 | 61.95 | 65.63 | 58.55 | 61.95 | 61.95 | False | 0.25 |

Non-triggered cells identical to Ephris: True (max diff 0.00e+00)

