## Table 3b. Sign of the structure gain by discriminant sign and context regime (E11, 200 cells)

| region | n | mean gain (pp) | negative | predicted negative | sign agree |
|---|---|---|---|---|---|
| alpha < 0, k <= 5 | 36 | -2.95 | 61.1% | 0 | 14 |
| alpha < 0, k >= 10 | 24 | +3.97 | 4.2% | 0 | 23 |
| alpha > 0, k <= 5 | 78 | +9.84 | 30.8% | 0 | 54 |
| alpha > 0, k >= 10 | 52 | +17.24 | 0.0% | 0 | 52 |
| alpha = 0 (C = 2, h = 0.5) | 10 | +0.26 | 20.0% | 0 | 8 |

Note: cells are means over three seeds; the reference of Proposition 3 predicts a non-negative gain (exactly zero at alpha = 0) and never a negative one; "sign agree" counts cells where this non-negative prediction matches the observed sign (overall 151/200 = 75.5%; the ten alpha = 0 cells have a zero prediction and agree in the eight cells with a positive observed gain). Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`, `outputs/e16_signed_law.json`.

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

## Table 3d. Independent validation of the signed boundary (E17: seeds 7/8, budgets 2/4/6/8/12/15, C = 2..7)

| split | sign accuracy |
|---|---|
| all cells | 312/360 (86.7%) |
| abs gain >= 2 pp | 237/247 (96.0%) |
| C = 2, 3, 4, 5, 6, 7 | 48, 53, 51, 52, 56, 52 of 60 |
| s = 0.5 / s = 1.0 | 156/180 / 156/180 |
| k = 2, 4, 6, 8, 12, 15 | 42, 52, 49, 54, 58, 57 of 60 |

| region | n | mean gain (pp) | negative |
|---|---|---|---|
| alpha < 0, k <= 4 | 32 | -2.67 | 75.0% |
| alpha < 0, k in {6, 8} | 32 | +1.21 | 28.1% |
| alpha < 0, k >= 12 | 32 | +3.44 | 6.2% |
| alpha > 0, k <= 4 | 84 | +11.30 | 17.9% |
| alpha > 0, k in {6, 8} | 84 | +18.58 | 4.8% |
| alpha > 0, k >= 12 | 84 | +17.31 | 1.2% |

| predictor | sign accuracy | harmful cells detected | balanced accuracy | MCC |
|---|---|---|---|---|
| unsigned reference (Proposition 3) | 298/360 (82.8%) | 6/61 (9.8%) | 53.9% | 0.163 |
| semi-empirical boundary (Propositions 4-5) | 312/360 (86.7%) | 33/61 (54.1%) | 73.9% | 0.509 |

Note: the semi-empirical boundary k* = 3.75 - 3.25 alpha is fitted on E11 and not refitted; cells are means over two seeds. A refit on E17 gives k0 = 2.75, slope 6.25, 314/360. The last block compares the two predictors on the same 360 cells (61 harmful); Wilson 95% CI for the boundary sign accuracy is [82.8, 89.8] and [92.7, 97.8] for |gain| >= 2 pp. Source: `outputs/e17_boundary_validation.json`, `outputs/e18_boundary_validation.json`, `outputs/e20_law_comparison.json`.
