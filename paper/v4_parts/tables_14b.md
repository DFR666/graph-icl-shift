## Table 14b. Plug-in rule on Reed98, the seventh graph (E21: C = 2, k in {3, 5}, seeds 42/0/1)

| arm | mean accuracy (%) | mean ECE |
|---|---|---|
| Ephris | 50.78 | 0.1563 |
| grid (trigger-free) | 50.56 | 0.1174 |
| plug-in | 50.41 | 0.1234 |
| mixture NLL | 52.43 | 0.1202 |

| cell | n_oof | lambda_hat* | lambda_cv | Ephris | grid | plug-in | NLL |
|---|---|---|---|---|---|---|---|
| k = 3, seed 0 | 6 | 1.80 | 1.00 | 56.46 | 47.61 | 47.61 | 47.61 |
| k = 3, seed 1 | 6 | 2.36 | 1.00 | 47.26 | 55.88 | 55.88 | 55.88 |
| k = 3, seed 42 | 6 | 0.03 | 0.25 | 50.29 | 51.11 | 50.52 | 57.51 |
| k = 5, seed 0 | 10 | 1.17 | 1.00 | 52.16 | 44.91 | 44.91 | 52.16 |
| k = 5, seed 1 | 10 | 2.99 | 1.00 | 49.12 | 52.05 | 52.05 | 52.05 |
| k = 5, seed 42 | 10 | 0.52 | 0.50 | 49.36 | 51.81 | 51.46 | 49.36 |

Note: Reed98 is binary (h = 0.45, alpha = -0.10) and was not used in any design step; its out-of-fold context has 6 or 10 nodes, the smallest in the study. lambda_hat* exceeds 1 in 4 of 6 cells and is clipped to 1, so the plug-in rule reduces to label propagation there; the rule fires in all 6 cells. Plug-in - Ephris: -0.37 pp (95% CI [-5.14, +4.24], 4 wins / 2 losses, p = 1.0); grid - Ephris: -0.21 pp ([-5.01, +4.47], 4 / 2, p = 1.0). Source: `outputs/e21_reed98.json`, `outputs/e21_reed98_stats.json`.
