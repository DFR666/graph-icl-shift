## Table 3b. Sign of the structure gain by discriminant sign and context regime (E11, 200 cells)

| region | n | mean gain (pp) | negative | predicted negative | sign agree |
|---|---|---|---|---|---|
| alpha < 0, k <= 5 | 36 | -2.95 | 61.1% | 0 | 14 |
| alpha < 0, k >= 10 | 24 | +3.97 | 4.2% | 0 | 23 |
| alpha > 0, k <= 5 | 78 | +9.84 | 30.8% | 0 | 54 |
| alpha > 0, k >= 10 | 52 | +17.24 | 0.0% | 0 | 52 |
| alpha = 0 (C = 2, h = 0.5) | 10 | +0.26 | 20.0% | 0 | 6 |

Note: cells are means over three seeds; "predicted negative" counts cells where the reference of Proposition 3 is negative; "sign agree" counts cells where the sign of the reference matches the observed sign. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`, `outputs/e16_signed_law.json`.

## Table 3c. Signed boundary and effective-weight inversion (E11)

| fit | train | test | k0 | slope |
|---|---|---|---|---|
| all cells (evaluation) | 173/200 | - | 3.75 | 3.25 |
| s = 0.5 -> s = 1.0 | 85/100 | 84/100 | 2.50 | 1.25 |
| s = 1.0 -> s = 0.5 | 92/100 | 81/100 | 3.75 | 3.25 |
| C in {2, 3} -> C in {5, 7} | 86/100 | 83/100 | 2.50 | 1.25 |
| C in {5, 7} -> C in {2, 3} | 89/100 | 82/100 | 4.00 | 5.00 |

| region | k = 1 | k = 3 | k = 5 | k = 10 | k = 20 | optimum b* |
|---|---|---|---|---|---|---|
| alpha < 0: mean b_hat | +0.71 | +1.00 | +0.79 | +0.08 | -0.17 | -1.68 |
| alpha < 0: sign agree | 1/12 | 0/12 | 0/12 | 3/12 | 8/12 | - |
| alpha > 0: mean b_hat | -0.28 | -0.36 | +0.39 | +0.42 | +0.19 | +6.1 |
| alpha > 0: sign agree | 7/25 | 6/21 | 7/16 | 5/7 | 2/3 | - |

Note: top: the boundary k* = k0 - slope * alpha is fitted by maximizing sign agreement; "all cells" is in-sample evaluation, the other rows fit on one subset and test on the complement. Bottom: b_hat inverts the observed Ephris accuracy through the plug-in reference of Proposition 4 (root closest to b*; cells at 100% accuracy have no root and are excluded; the alpha > 0 samples at k = 10 and k = 20 are 7 and 3); the optimum b* is averaged over the cells with a root; sign agree counts cells where b_hat and b* have the same sign. Source: `outputs/e16_signed_law.json`.
