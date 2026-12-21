# Tables for the v2 manuscript (generated from outputs/*.json)

## Table 1. CSBM structure gain (C = 3, s = 0.5, high budget)

| h | alpha | Ephris | Ephris-noEdge | MLP | Gain (pp) |
| --- | --- | --- | --- | --- | --- |
| 0.1 | -0.35 | 94.6 | 76.0 | 75.6 | +18.6 |
| 0.3 | -0.05 | 76.1 | 76.0 | 75.6 | +0.1 |
| 0.5 | +0.25 | 90.0 | 76.0 | 75.6 | +14.0 |
| 0.7 | +0.55 | 99.6 | 76.0 | 75.6 | +23.6 |
| 0.9 | +0.85 | 100.0 | 76.0 | 75.6 | +24.0 |

**C = 2, s = 0.5, high**

| h | alpha | Ephris | Ephris-noEdge | Gain (pp) |
| --- | --- | --- | --- | --- |
| 0.1 | -0.80 | 95.5 | 84.9 | +10.7 |
| 0.3 | -0.40 | 97.4 | 84.9 | +12.5 |
| 0.5 | +0.00 | 84.5 | 84.9 | -0.3 |
| 0.7 | +0.40 | 97.0 | 84.9 | +12.1 |
| 0.9 | +0.80 | 100.0 | 84.9 | +15.1 |

**C = 5, s = 0.5, high**

| h | alpha | Ephris | Ephris-noEdge | Gain (pp) |
| --- | --- | --- | --- | --- |
| 0.1 | -0.12 | 75.9 | 67.9 | +8.0 |
| 0.3 | +0.12 | 74.9 | 67.9 | +7.0 |
| 0.5 | +0.38 | 95.9 | 67.9 | +28.0 |
| 0.7 | +0.62 | 99.8 | 67.9 | +31.9 |
| 0.9 | +0.88 | 100.0 | 67.9 | +32.1 |

## Table 2. CSBM accuracy (%) vs context budget k (C = 3, s = 1.0, high budget)

**h = 0.3 (alpha = -0.05)**

| k | Ephris | GCN | SAGE | APPNP | LP | MLP |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 63.2 ± 8.3 | 49.7 ± 8.8 | 71.7 ± 5.4 | 67.3 ± 8.6 | 33.7 ± 1.0 | 75.3 ± 4.3 |
| 3 | 73.7 ± 10.4 | 52.8 ± 2.6 | 86.1 ± 1.0 | 80.3 ± 3.3 | 31.5 ± 1.2 | 90.5 ± 1.7 |
| 5 | 84.8 ± 2.0 | 58.5 ± 1.5 | 89.7 ± 1.9 | 88.1 ± 0.6 | 32.5 ± 1.4 | 91.4 ± 1.0 |
| 10 | 94.3 ± 0.6 | 65.4 ± 0.5 | 93.1 ± 0.4 | 92.6 ± 1.2 | 33.4 ± 1.4 | 95.4 ± 0.6 |
| 20 | 95.9 ± 0.5 | 69.2 ± 1.0 | 94.6 ± 1.2 | 93.8 ± 1.1 | 29.9 ± 1.6 | 95.9 ± 0.8 |

**h = 0.5 (alpha = +0.25)**

| k | Ephris | GCN | SAGE | APPNP | LP | MLP |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 65.7 ± 6.2 | 64.8 ± 7.6 | 85.0 ± 7.9 | 87.0 ± 0.6 | 37.4 ± 2.5 | 75.3 ± 4.3 |
| 3 | 76.8 ± 8.3 | 84.1 ± 5.0 | 94.6 ± 1.9 | 95.5 ± 1.3 | 39.4 ± 3.4 | 90.5 ± 1.7 |
| 5 | 89.4 ± 1.8 | 86.4 ± 3.6 | 96.2 ± 0.7 | 97.9 ± 0.3 | 45.1 ± 2.0 | 91.4 ± 1.0 |
| 10 | 96.6 ± 0.5 | 89.3 ± 1.1 | 97.4 ± 0.6 | 98.7 ± 0.3 | 49.1 ± 2.9 | 95.4 ± 0.6 |
| 20 | 97.4 ± 0.7 | 89.7 ± 1.3 | 98.0 ± 0.4 | 98.0 ± 0.6 | 52.3 ± 2.8 | 95.9 ± 0.8 |

**h = 0.9 (alpha = +0.85)**

| k | Ephris | GCN | SAGE | APPNP | LP | MLP |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 87.1 ± 11.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.8 ± 0.4 | 75.3 ± 4.3 |
| 3 | 99.8 ± 0.2 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.6 ± 0.0 | 90.5 ± 1.7 |
| 5 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 98.1 ± 0.3 | 91.4 ± 1.0 |
| 10 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.4 | 95.4 ± 0.6 |
| 20 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 95.9 ± 0.8 |

## Table 3. Finite-context law: reference prediction vs observed structure gain on the CSBM grid (E11)

| k | n | Spearman | MAE (pp) | bias (pp) |
|---|---|---|---|---|
| 1 | 40 | -0.054 | 10.87 | +10.49 |
| 3 | 40 | 0.403 | 9.57 | +4.62 |
| 5 | 40 | 0.536 | 6.08 | -0.37 |
| 10 | 40 | 0.956 | 3.98 | -3.61 |
| 20 | 40 | 0.978 | 3.31 | -3.26 |
| 1-5 (pooled) | 120 | 0.251 | 8.84 | +4.91 |
| 10-20 (pooled) | 80 | 0.966 | 3.64 | -3.43 |

Note: observed gain = accuracy(Ephris) - accuracy(Ephris-noEdge); prediction = Delta_ref(alpha, k) of Proposition 3 with no free parameter; bias = prediction - observation. Grid: C in {2, 3, 5, 7} x h in {0.1, 0.3, 0.5, 0.7, 0.9} x s in {0.5, 1.0} x 3 seeds. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`.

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

## Table 3e. Signed boundary on real graphs (E24: six graphs, k in {1, 3, 5, 10, 20})

| graph | C | h | alpha | k* | gain at k = 1 | k = 3 | k = 5 | k = 10 | k = 20 | agree |
|---|---|---|---|---|---|---|---|---|---|---|
| cora | 7 | 0.81 | +0.78 | 1.22 | +0.46±2.17 | +8.09±5.14 | +15.76±2.67 | - | - | 2/3 |
| citeseer | 6 | 0.74 | +0.68 | 1.53 | -0.69±2.29 | +5.86±1.99 | +7.54±2.03 | - | - | 3/3 |
| pubmed | 3 | 0.80 | +0.70 | 1.47 | +0.51±1.32 | +0.01±1.99 | -1.25±1.91 | - | - | 1/3 |
| cornell | 5 | 0.12 | -0.10 | 4.06 | +0.94±8.19 | -0.40±1.91 | +1.27±1.10 | +2.51±3.71 | +6.52±1.88 | 4/5 |
| texas | 5 | 0.06 | -0.17 | 4.32 | -0.75±1.81 | +2.75±1.89 | +9.26±9.09 | +2.58±6.54 | +7.62±3.43 | 4/5 |
| wisconsin | 5 | 0.18 | -0.03 | 3.84 | -1.90±8.76 | -0.56±3.85 | +0.44±2.90 | +0.49±5.51 | +2.88±3.77 | 5/5 |

| region | n | mean gain (pp) | negative |
|---|---|---|---|
| alpha < 0, k <= k* | 6 | +0.01 | 66.7% |
| alpha < 0, k > k* | 9 | +3.73 | 0.0% |
| alpha > 0, k <= k* | 3 | +0.09 | 33.3% |
| alpha > 0, k > k* | 6 | +6.00 | 16.7% |

Note: top: gain = accuracy(Ephris) - accuracy(Ephris-noEdge) in pp, mean ± seed SD over 3 (WebKB) or 5 (citation) seeds; alpha = (C h - 1)/(C - 1) from the graph's class count and edge homophily; k* = 3.75 - 3.25 alpha; the boundary predicts a negative gain iff k <= k*; "agree" counts cells whose observed sign matches. The citation graphs were not run at k = 10 and 20; their k = 1 cells (the predicted harm region, k* = 1.22 to 1.53) give +0.46 (Cora), -0.69 (Citeseer) and +0.51 (PubMed) pp. Bottom: sign agreement is 19/24 (79.2%, Wilson 95% CI [59.5, 90.8]), against 18/24 (75.0%) for a rule that always predicts a gain; recall on the six negative cells 5/6 (83.3%), specificity 14/18 (77.8%), balanced accuracy 80.6%, MCC 0.547; one-sided Mann-Whitney for alpha < 0 below against above k*, p = 0.0088. The six negative cells lose at most 1.9 pp against seed SD of 1.8 to 8.8 pp, and the mean gain below the boundary on the heterophilous graphs (+0.01 pp) is a null effect. Spearman(h_feat, alpha) = 0.903 over the 24 cells (0.771 over the six graphs). Source: `outputs/e14_abstain.json` (k = 3, 5), `outputs/e24_realgraph_boundary.json` (WebKB k = 1, 10, 20), `outputs/e24_realgraph_boundary_cite_k1.json` (citation k = 1), `outputs/e24_realgraph_boundary_stats.json`.

## Table 4. In-context efficiency gap EG = A_C(m_feat(k)) - acc(no-edge) (pp) by C and k (E11)

| k | C = 2 | C = 3 | C = 5 | C = 7 |
|---|---|---|---|---|
| 1 | 8.12 | 8.15 | 5.21 | 7.94 |
| 3 | 21.07 | 16.44 | 7.02 | 7.80 |
| 5 | 16.40 | 11.90 | 6.00 | 4.31 |
| 10 | 5.32 | 2.29 | 5.40 | 1.45 |
| 20 | 3.89 | 1.28 | 1.73 | 1.06 |

Note: mean over h in {0.1, 0.3, 0.5, 0.7, 0.9}, s in {0.5, 1.0}, and 3 seeds. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`.

## Table 5. Dataset statistics

| Dataset | Nodes | Edges | Features | Classes | Homophily | Mean degree |
| --- | --- | --- | --- | --- | --- | --- |
| cora | 2708 | 6632 | 1433 | 7 | 0.810 | 4.90 |
| citeseer | 3327 | 6215 | 3703 | 6 | 0.736 | 3.74 |
| pubmed | 19717 | 54182 | 500 | 3 | 0.802 | 5.50 |
| cornell | 183 | 368 | 1703 | 5 | 0.123 | 4.02 |
| texas | 183 | 370 | 1703 | 5 | 0.061 | 4.04 |
| wisconsin | 251 | 575 | 1703 | 5 | 0.178 | 4.58 |
| reed98 | 962 | 19293 | 745 | 2 | 0.450 | 40.11 |

## Table 6 (high). Clean accuracy (%) on seven graphs, mean ± std over five seeds

| Dataset | Ephris | GCN | GAT | SAGE | APPNP | MLP | GPRGNN | H2GCN | LP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cora | 88.72 ± 0.61 | 87.84 ± 0.64 | 88.19 ± 0.62 | 88.56 ± 0.46 | 88.59 ± 0.51 | 76.06 ± 0.62 | 88.92 ± 0.74 | 87.42 ± 0.25 | 84.74 ± 0.71 |
| citeseer | 77.02 ± 0.17 | 76.47 ± 0.69 | 75.85 ± 0.49 | 76.79 ± 0.49 | 75.99 ± 0.80 | 72.87 ± 0.57 | 75.37 ± 0.77 | 74.66 ± 0.45 | 67.33 ± 0.49 |
| pubmed | 91.83 ± 0.10 | 86.67 ± 0.20 | 85.51 ± 0.14 | 88.26 ± 0.19 | 86.28 ± 0.11 | 86.29 ± 0.23 | 87.87 ± 0.41 | 88.70 ± 0.30 | 83.04 ± 0.31 |
| cornell | 82.39 ± 1.60 | 51.09 ± 3.77 | 47.39 ± 1.47 | 68.70 ± 5.47 | 47.17 ± 3.04 | 76.52 ± 3.04 | 60.00 ± 6.13 | 70.87 ± 3.18 | 38.26 ± 3.60 |
| texas | 88.48 ± 1.90 | 63.26 ± 2.11 | 57.17 ± 4.22 | 76.09 ± 3.70 | 61.52 ± 2.63 | 77.17 ± 2.57 | 74.57 ± 4.59 | 82.17 ± 2.02 | 50.65 ± 2.24 |
| wisconsin | 89.68 ± 1.81 | 58.41 ± 1.56 | 55.40 ± 1.05 | 82.06 ± 2.64 | 60.63 ± 2.68 | 83.17 ± 1.45 | 78.89 ± 3.04 | 79.05 ± 1.19 | 40.16 ± 3.35 |
| reed98 | 66.24 ± 1.03 | 57.97 ± 2.45 | 60.09 ± 1.80 | 63.97 ± 2.30 | 62.73 ± 2.31 | 61.20 ± 1.47 | 60.42 ± 1.17 | 61.71 ± 2.84 | 57.92 ± 0.31 |

## Table 6 (low). Clean accuracy (%) on seven graphs, mean ± std over five seeds

| Dataset | Ephris | GCN | GAT | SAGE | APPNP | MLP | GPRGNN | H2GCN | LP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cora | 56.27 ± 2.27 | 68.30 ± 1.88 | 69.94 ± 4.80 | 62.57 ± 3.86 | 73.15 ± 3.04 | 40.16 ± 1.40 | 72.86 ± 4.25 | 68.28 ± 4.39 | 63.11 ± 1.91 |
| citeseer | 46.84 ± 2.08 | 53.39 ± 5.79 | 55.12 ± 5.21 | 51.27 ± 2.74 | 56.04 ± 5.93 | 26.81 ± 9.92 | 54.71 ± 4.48 | 52.41 ± 4.04 | 37.91 ± 3.81 |
| pubmed | 58.00 ± 1.97 | 66.09 ± 5.09 | 68.29 ± 5.27 | 65.86 ± 4.96 | 71.09 ± 4.67 | 58.64 ± 4.28 | 70.36 ± 5.50 | 67.14 ± 4.96 | 68.06 ± 3.03 |
| cornell | 56.84 ± 5.83 | 42.66 ± 9.51 | 37.59 ± 11.37 | 47.34 ± 5.16 | 42.03 ± 7.64 | 58.99 ± 6.81 | 41.65 ± 12.04 | 50.13 ± 9.69 | 28.61 ± 4.34 |
| texas | 69.26 ± 5.86 | 55.93 ± 5.13 | 51.48 ± 6.68 | 59.38 ± 5.49 | 36.17 ± 10.77 | 67.41 ± 7.51 | 42.35 ± 7.66 | 62.35 ± 6.84 | 21.11 ± 11.02 |
| wisconsin | 62.39 ± 4.79 | 39.73 ± 4.16 | 33.81 ± 3.43 | 45.58 ± 5.68 | 33.81 ± 3.16 | 62.48 ± 5.88 | 34.78 ± 4.29 | 59.12 ± 7.71 | 20.27 ± 2.30 |
| reed98 | 50.90 ± 1.79 | 50.29 ± 2.81 | 50.67 ± 1.51 | 52.42 ± 1.20 | 50.92 ± 2.04 | 52.00 ± 3.95 | 52.65 ± 1.53 | 51.30 ± 1.52 | 51.86 ± 4.26 |

## Table 7. Clean reference on the five core graphs (E3 protocol, seeds 42/0/1), accuracy % / ECE

| Dataset | Ephris | GILT | GCN | SAGE | APPNP | LP | MLP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cora | 88.81 / 0.028 | 77.93 / 0.304 | 87.43 / 0.160 | 88.12 / 0.055 | 88.00 / 0.175 | 84.82 / 0.158 | 75.62 / 0.161 |
| cornell | 82.25 / 0.100 | 34.78 / 0.137 | 52.17 / 0.121 | 69.93 / 0.149 | 48.55 / 0.173 | 37.68 / 0.129 | 75.72 / 0.114 |
| texas | 89.49 / 0.088 | 48.19 / 0.132 | 62.68 / 0.147 | 75.36 / 0.084 | 58.70 / 0.170 | 50.00 / 0.168 | 77.17 / 0.104 |
| wisconsin | 90.74 / 0.086 | 42.06 / 0.104 | 58.47 / 0.117 | 80.16 / 0.110 | 60.58 / 0.173 | 40.48 / 0.169 | 83.60 / 0.131 |
| reed98 | 65.43 / 0.050 | — | 59.12 / 0.045 | 61.66 / 0.094 | 60.97 / 0.066 | 57.97 / 0.042 | 60.89 / 0.083 |

## Table 8. Accuracy by shift family over four graphs (hardened baselines, 3 seeds)

| Shift | Ephris | Best hardened baseline | Gap (pp) | Ephris ECE | Best baseline ECE |
| --- | --- | --- | --- | --- | --- |
| homophily | 85.93 | 83.12 | +2.80 | 0.0761 | 0.1103 |
| feature_noise | 85.63 | 79.57 | +6.06 | 0.0759 | 0.1320 |
| query_prior | 89.74 | 87.09 | +2.64 | 0.0777 | 0.0958 |
| context_imbalance | 81.79 | 75.36 | +6.42 | 0.0759 | 0.0941 |
| degree | 89.41 | 85.03 | +4.38 | 0.1347 | 0.1646 |
| budget | 59.18 | 63.13 | -3.95 | 0.1301 | 0.1773 |

**Table 9. Per-method mean accuracy over the 64 shifted cells (%)**

| Method | Acc (%) | ECE | Source |
| --- | --- | --- | --- |
| Ephris | 79.58 | 0.0970 | E3 |
| GCN | 58.30 | 0.1653 | E3 (fixed protocol) |
| SAGE | 71.36 | 0.1338 | E6b (hardened) |
| APPNP | 55.97 | 0.1872 | E6b (hardened) |
| MLP | 68.64 | 0.1533 | E6b (hardened) |
| GPRGNN | 68.28 | 0.1486 | E6b (hardened) |
| H2GCN | 73.40 | 0.1303 | E6b (hardened) |
| LP | 47.34 | 0.1774 | E3 |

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

## Table 10. Robustness summary over the 64 shifted cells (hardened comparison)

| Method | Mean shifted acc (%) | Mean OOD gap (pp) | Worst OOD gap (pp) | Best/tied cells | Mean ECE |
| --- | --- | --- | --- | --- | --- |
| Ephris | 79.58 | +8.24 | +68.06 | 48/64 | 0.0970 |
| GCN | 58.30 | +29.52 | +67.57 | 0/64 | 0.1653 |
| SAGE | 71.36 | +16.46 | +70.02 | 1/64 | 0.1338 |
| APPNP | 55.97 | +31.86 | +74.14 | 3/64 | 0.1872 |
| GPRGNN | 68.28 | +19.54 | +63.91 | 5/64 | 0.1486 |
| H2GCN | 73.40 | +14.42 | +69.47 | 2/64 | 0.1303 |
| MLP | 68.64 | +19.18 | +70.02 | 7/64 | 0.1533 |
| LP | 47.34 | +40.49 | +77.70 | 1/64 | 0.1774 |

Note: GCN uses the fixed-protocol baseline run (E3); SAGE, APPNP, MLP, GPRGNN, H2GCN use the hardened E6b run; Ephris and LP are shared.

## Table 11. Normalization control on Cora: accuracy (%) by input normalization

| Method | Norm | Clean | snr20 | snr10 | snr5 | snr2 |
| --- | --- | --- | --- | --- | --- | --- |
| GCN | L1 (official) | 87.43 | 85.95 | 72.30 | 45.93 | 34.93 |
| GCN | l2 | 88.52 | 88.49 | 88.30 | 88.08 | 87.93 |
| GCN | zscore | 85.90 | 85.61 | 85.46 | 85.79 | 85.42 |
| GCN | pca | 87.82 | 88.15 | 88.08 | 87.93 | 87.64 |
| SAGE | L1 (official) | 88.12 | 88.59 | 87.31 | 82.24 | 75.67 |
| SAGE | l2 | 88.38 | 88.45 | 88.04 | 87.82 | 87.60 |
| SAGE | zscore | 87.82 | 87.23 | 86.79 | 86.53 | 86.27 |
| SAGE | pca | 88.04 | 88.38 | 87.64 | 87.42 | 87.34 |
| MLP | L1 (official) | 75.62 | 72.45 | 59.61 | 41.67 | 34.22 |
| MLP | l2 | 76.31 | 75.79 | 74.17 | 70.66 | 66.75 |
| MLP | zscore | 73.06 | 71.37 | 69.74 | 65.79 | 62.84 |
| MLP | pca | 69.52 | 69.74 | 68.56 | 68.34 | 67.05 |
| Ephris | native | 88.81 | 88.95 | 88.78 | 88.81 | 88.76 |
| GILT | native | 77.93 | 76.73 | 76.97 | 78.75 | 78.11 |

## Table 12. Training-free fixes over 104 shifted cells (E4: 13 shifted configs x 4 graphs x 2 seeds)

| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris | dAcc vs Ephris-75 (pp) | dECE vs Ephris-75 |
| --- | --- | --- | --- | --- | --- | --- |
| Ephris | 79.94 | 0.0981 | +0.00 | +0.0000 | +1.78 | -0.0150 |
| Ephris-75 | 78.17 | 0.1131 | -1.78 | +0.0150 | +0.00 | +0.0000 |
| Ephris+F2 | 77.72 | 0.1382 | -2.23 | +0.0401 | -0.45 | +0.0251 |
| Ephris+F3 | 78.17 | 0.1026 | -1.78 | +0.0045 | +0.00 | -0.0105 |
| Ephris+F3a | 78.24 | 0.1052 | -1.71 | +0.0071 | +0.07 | -0.0079 |
| Ephris+F2+F3 | 77.72 | 0.1060 | -2.23 | +0.0079 | -0.45 | -0.0071 |

## Table 13. Regime-aware fusion on the budget grid (7 graphs, k in {3, 5}, 3 seeds)

| Dataset | Level | Ephris | Ephris-75 | F2 (always) | F2R | F2R+T | F2R-CV | F2R-CV+T |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cora | k3 | 41.07 | 36.45 | 56.17 | 56.17 | 56.17 | 64.06 | 64.06 |
| cora | k5 | 56.89 | 50.67 | 58.67 | 58.67 | 58.67 | 67.35 | 67.35 |
| citeseer | k3 | 41.32 | 32.33 | 31.11 | 31.11 | 31.11 | 45.18 | 45.18 |
| citeseer | k5 | 46.90 | 45.05 | 49.30 | 49.30 | 49.30 | 51.42 | 51.42 |
| pubmed | k3 | 53.59 | 47.45 | 58.10 | 58.10 | 58.10 | 64.20 | 64.20 |
| pubmed | k5 | 59.48 | 58.28 | 65.85 | 65.85 | 65.85 | 67.42 | 67.42 |
| cornell | k3 | 41.87 | 37.90 | 37.90 | 41.87 | 41.87 | — | — |
| cornell | k5 | 54.85 | 53.38 | 45.78 | 54.85 | 54.85 | — | — |
| texas | k3 | 49.80 | 45.69 | 39.02 | 49.80 | 49.80 | — | — |
| texas | k5 | 69.14 | 68.31 | 68.31 | 69.14 | 69.14 | — | — |
| wisconsin | k3 | 61.86 | 61.72 | 54.94 | 61.86 | 61.86 | — | — |
| wisconsin | k5 | 61.95 | 65.63 | 58.55 | 61.95 | 61.95 | — | — |
| reed98 | k3 | 51.42 | 45.52 | 52.58 | 51.42 | 51.42 | — | — |
| reed98 | k5 | 50.02 | 49.16 | 47.25 | 50.02 | 50.02 | — | — |

**ECE on the same cells**

| Dataset | Level | Ephris | F2R | F2R-CV | F2R-CV+T |
| --- | --- | --- | --- | --- | --- |
| cora | k3 | 0.080 | 0.144 | 0.149 | 0.096 |
| cora | k5 | 0.066 | 0.113 | 0.132 | 0.066 |
| citeseer | k3 | 0.042 | 0.158 | 0.054 | 0.121 |
| citeseer | k5 | 0.053 | 0.061 | 0.056 | 0.101 |
| pubmed | k3 | 0.158 | 0.130 | 0.046 | 0.177 |
| pubmed | k5 | 0.171 | 0.098 | 0.107 | 0.163 |

## Table 14. Plug-in Brier-optimal fusion vs the grid rule (E12): accuracy (%), decisions, and weight agreement

| group | n cells | Ephris | grid (trigger-free) | plug-in | plug-in + guard | mixture NLL | decisions plug / guard / grid | Spearman(lambda_cv, lambda_hat*) |
|---|---|---|---|---|---|---|---|---|
| citation, design seeds 42/0/1 | 18 | 49.90 | 59.70 | 58.60 | 57.46 | 49.09 | 16 / 11 / 15 | 0.859 |
| citation, held-out seeds 2/3 | 12 | 48.88 | 55.27 | 56.69 | 55.39 | 46.41 | 12 / 8 / 10 | 0.864 |
| WebKB (trigger never fires) | 18 | 56.50 | 54.53 | 56.10 | 56.42 | 35.84 | 6 / 1 / 6 | 0.565 |
| all six graphs, all seeds | 48 | 52.12 | 56.65 | 57.19 | 56.55 | 43.45 | 34 / 20 / 31 | 0.865 |

Note: grid = F2R-CV weight selection applied to every cell without the hand-set trigger; plug-in = lambda_hat* > 0 with lambda = clip(lambda_hat*, 0, 1); guard = plug-in with the out-of-fold accuracy guard described in Section 8.5; mixture NLL = convex log-loss minimiser. Paired differences against Ephris on the citation design seeds: plug-in +8.70 pp (95% CI [+5.23, +12.72], 16/0, p = 4.4 x 10^-4), grid +9.80 pp ([+6.29, +13.68], 15/0, p = 6.6 x 10^-4), plug-in - grid -1.10 pp (p = 0.036); on the held-out seeds: plug-in +7.82 pp ([+4.83, +10.94], 12/0, p = 4.9 x 10^-4), grid +6.39 pp ([+3.00, +9.64], 9/1, p = 0.0059), plug-in - grid +1.43 pp (p = 0.37); on WebKB: grid -1.97 pp ([−5.76, +0.06], p = 0.17), plug-in -0.40 pp ([−1.19, +0.07], p = 0.29). Mean ECE on the citation cells (design / held-out): Ephris 0.0961 / 0.0961, grid 0.0878 / 0.0832, plug-in 0.0825 / 0.0735. Source: `outputs/e12_plugin_fusion.json`, `outputs/e12_stats.json`.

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

## Table 14c. Per-query adaptive fusion weight (E22) vs the global plug-in rule (48 cells)

| group | n | Ephris | global plug-in | per-query ridge | per-query bin | per-query oracle | ridge - plug (pp) | bin - plug (pp) |
|---|---|---|---|---|---|---|---|---|
| citation, design seeds | 18 | 49.88 | 58.61 | 59.19 | 59.92 | 72.75 | +0.58 | +1.31 |
| citation, held-out seeds | 12 | 48.89 | 56.69 | 56.08 | 56.99 | 68.77 | -0.62 | +0.30 |
| WebKB | 18 | 56.64 | 56.21 | 51.02 | 53.61 | 65.74 | -5.19 | -2.60 |
| all | 48 | 52.17 | 57.23 | 55.35 | 56.82 | 69.13 | -1.88 | -0.41 |

Note: per-query ridge regresses the per-node optimal weight lambda_i on seven label-free observables of a node (LP confidence, LP entropy, backbone confidence, backbone entropy, ||p_L - p_E||, argmax agreement, LP top-two margin), fitted on the pooled out-of-fold nodes of the cell and clipped to [0, 1]; per-query bin uses three quantile bins of the LP margin with per-bin mean lambda_i shrunk to the global mean by n/(n + 5); per-query oracle uses the query labels and is a diagnostic upper bound only. Paired differences against the global plug-in rule: design +0.58 (95% CI [-0.83, +1.74], 13/5, p = 0.17) and +1.31 ([+0.38, +2.15], 15/3, p = 0.0056); held-out -0.62 ([-2.31, +0.94], 5/7, p = 0.52) and +0.30 ([-1.17, +1.84], 6/6, p = 0.96); WebKB -5.19 ([-10.09, -1.94], 1/14, p = 0.001) and -2.60 ([-4.82, -1.03], 2/16, p = 0.001); all 48 cells -1.88 ([-4.04, -0.30], 19/26, p = 0.08) and -0.41 ([-1.51, +0.52], 23/25, p = 0.87). Mean ECE over 48 cells: Ephris 0.1184, global 0.1072, ridge 0.1153, bin 0.1095, oracle 0.1477. Source: `outputs/e22_perquery_lambda.json`, `outputs/e22_stats.json`.

## Table 14d. Plug-in fusion on the large graph (E23: Coauthor-CS; 18,333 nodes, 6,805 features, 15 classes)

| arm | mean accuracy (%) | mean macro-F1 (%) | mean ECE |
|---|---|---|---|
| Ephris | 84.31 | 81.74 | 0.1941 |
| grid (trigger-free) | 84.47 | 81.80 | 0.2408 |
| plug-in | 84.51 | 82.00 | 0.2077 |
| mixture NLL | 68.91 | 65.72 | 0.2172 |

| cell | n_oof | lambda_hat* | lambda_cv | Ephris | grid | plug-in | NLL |
|---|---|---|---|---|---|---|---|
| k = 3, seed 0 | 45 | 0.216 | 0.25 | 78.94 | 80.01 | 80.04 | 63.33 |
| k = 3, seed 1 | 45 | -0.070 | 0.25 | 81.41 | 82.53 | 81.41 | 68.27 |
| k = 3, seed 42 | 45 | 0.014 | 0.00 | 84.50 | 84.50 | 84.58 | 58.32 |
| k = 5, seed 0 | 75 | -0.152 | 0.00 | 85.90 | 85.90 | 85.90 | 66.26 |
| k = 5, seed 1 | 75 | 0.038 | 0.50 | 87.03 | 85.77 | 87.06 | 69.21 |
| k = 5, seed 42 | 75 | -0.188 | 0.00 | 88.08 | 88.08 | 88.08 | 88.08 |

Note: six cells (k in {3, 5}, seeds 42/0/1) on Coauthor-CS. The graph has 15 classes, above the 10-way head of the checkpoint, so Ephris decodes with an eight-column ECOC codebook; each cell is therefore run once (3-fold out-of-fold context, n_oof = 45 at k = 3 and 75 at k = 5; n_query = 18,288 and 18,258). The feature homophily is h_feat = 6.647 and the old trigger fires in all six cells. Paired differences: plug-in - Ephris +0.20 pp (95% CI [0.00, +0.57], 3 wins, 0 losses, p = 0.25), grid - Ephris +0.15 pp ([-0.45, +0.74], 2 wins, 1 loss, p = 1.0), plug-in - grid +0.05 pp ([-0.54, +0.66], 3 wins, 1 loss, p = 0.63). lambda_hat* is positive in three cells (0.216, 0.038, 0.014) and negative in three (-0.070, -0.152, -0.188), where clipping to 0 makes the plug-in rule abstain from fusion and coincide with Ephris; it exceeds 1 in none of the six cells, and Spearman(lambda_cv, lambda_hat*) = 0.679. Out-of-fold accuracy is 74.7-88.9% for Ephris against 57.8-66.7% for label propagation. The NLL arm drops to 68.91% because lambda_nll = 1.5 in five cells and -0.5 in one, so clipping to [0, 1] sends it to pure label propagation (five cells) or pure Ephris (one). On this graph the plug-in rule does not lower ECE (0.2077 against 0.1941 for Ephris and 0.2408 for the grid rule). Source: `outputs/e23_coauthor.json`, `outputs/e23_coauthor_stats.json`; script `scripts/e23_coauthor_analyze.py`.

## Table 15. Second backbone: GILT on the budget grid with the plug-in and grid rules (E13)

| dataset | level | GILT | GILT+LPplug | GILT+F2R-CV | LP | lambda_hat* | lambda_cv | decisions |
|---|---|---|---|---|---|---|---|---|
| cora | k3 | 65.7 | 64.4 | 68.0 | 59.4 | 0.70 | 0.40 | 5/5 |
| cora | k5 | 69.2 | 67.2 | 69.5 | 63.1 | 0.81 | 0.30 | 5/5 |
| citeseer | k3 | 49.2 | 49.2 | 47.4 | 35.8 | 0.08 | 0.25 | 3/5 |
| citeseer | k5 | 50.6 | 51.1 | 50.4 | 37.9 | 0.18 | 0.05 | 4/5 |
| pubmed | k3 | 56.6 | 61.0 | 61.4 | 61.6 | 0.46 | 0.50 | 4/5 |
| pubmed | k5 | 63.8 | 66.9 | 65.7 | 68.1 | 0.25 | 0.20 | 4/5 |

Note: mean over five seeds (seeds 42, 0, 1, 2, 3); lambda_hat* is the mean closed-form Brier weight and lambda_cv the mean grid weight selected by F2R-CV; decisions = seeds with lambda_hat* > 0. Source: `outputs/e13_gilt_budget.json`.

## Table A1. Paired statistics on seven graphs (E6 + E7): Ephris - baseline

| Regime | Baseline | n | dAcc (pp) | 95% CI | wins/losses | p | dECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| high | GCN | 35 | +14.66 | [+10.32, +19.11] | 33/2 | 0.0 | -0.0574 |
| high | GAT | 35 | +16.39 | [+11.44, +21.46] | 34/1 | 0.0 | -0.0744 |
| high | SAGE | 35 | +5.70 | [+3.78, +7.78] | 31/4 | 2e-06 | -0.0292 |
| high | APPNP | 35 | +14.49 | [+9.92, +19.18] | 32/3 | 1e-06 | -0.0830 |
| high | MLP | 35 | +7.29 | [+6.18, +8.43] | 35/0 | 0.0 | -0.0727 |
| high | GPRGNN | 35 | +8.33 | [+5.80, +11.14] | 33/2 | 1e-06 | -0.0355 |
| high | H2GCN | 35 | +5.68 | [+4.34, +7.11] | 34/1 | 0.0 | -0.0470 |
| high | LP | 35 | +23.18 | [+17.20, +29.35] | 35/0 | 0.0 | -0.0625 |
| low | GCN | 35 | +3.44 | [-0.95, +8.12] | 19/16 | 0.27261 | -0.0497 |
| low | GAT | 35 | +4.80 | [-0.76, +10.57] | 17/18 | 0.222356 | -0.0625 |
| low | SAGE | 35 | +2.30 | [-1.07, +5.74] | 14/20 | 0.5439 | -0.0263 |
| low | APPNP | 35 | +5.32 | [-1.23, +11.93] | 18/17 | 0.195418 | -0.0281 |
| low | MLP | 35 | +4.86 | [+1.27, +8.63] | 21/14 | 0.061866 | -0.0301 |
| low | GPRGNN | 35 | +4.45 | [-1.63, +10.78] | 15/20 | 0.294711 | -0.0983 |
| low | H2GCN | 35 | -1.46 | [-4.58, +1.73] | 11/24 | 0.238288 | -0.0521 |
| low | LP | 35 | +15.65 | [+8.15, +23.40] | 22/13 | 0.002667 | -0.0291 |

## Table A2. Paired statistics under shift (E6b, 64 cells x 3 seeds): Ephris - baseline

| Baseline | n | dAcc (pp) | 95% CI | wins/losses | p | dECE |
| --- | --- | --- | --- | --- | --- | --- |
| GCN | 192 | +21.28 | [+18.98, +23.50] | 175/17 | 0.0 | -0.0683 |
| SAGE | 192 | +8.22 | [+6.94, +9.54] | 163/25 | 0.0 | -0.0368 |
| APPNP | 192 | +23.62 | [+21.16, +26.01] | 174/17 | 0.0 | -0.0902 |
| MLP | 192 | +10.94 | [+9.04, +12.94] | 159/25 | 0.0 | -0.0563 |
| GPRGNN | 192 | +11.30 | [+9.44, +13.11] | 163/27 | 0.0 | -0.0516 |
| H2GCN | 192 | +6.18 | [+4.91, +7.41] | 161/23 | 0.0 | -0.0333 |
| LP | 192 | +32.25 | [+29.33, +35.05] | 185/7 | 0.0 | -0.0804 |
| best per cell | 192 | +1.79 | [+0.60, +2.94] | 124/55 | 3e-06 | -0.0351 |

## Table A3. Paired statistics for F2R and F2R-CV (method - Ephris)

| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ephris-75 | 42 | -3.05 | [-4.88, -1.30] | 15/26 | 0.005664 | +0.0107 | 0.326788 |
| Ephris+F2 | 42 | -1.19 | [-4.52, +2.04] | 22/19 | 0.741069 | -0.0040 | 0.568881 |
| Ephris+F2R | 42 | +1.42 | [-0.57, +3.53] | 11/7 | 0.231059 | +0.0095 | 0.445982 |
| Ephris+F2R+T | 42 | +1.42 | [-0.61, +3.58] | 11/7 | 0.231059 | +0.0168 | 0.031104 |

**Table A3b. Triggered budget cells only (Cora/Citeseer/PubMed, k3/k5, 3 seeds; n = 18)**

| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ephris-75 | 18 | -4.84 | [-7.71, -1.95] | 4/14 | 0.006577 | +0.0247 | 0.129738 |
| Ephris+F2 | 18 | +3.32 | [-1.36, +7.94] | 11/7 | 0.246208 | +0.0222 | 0.468292 |
| Ephris+F2R | 18 | +3.32 | [-1.45, +7.92] | 11/7 | 0.246208 | +0.0222 | 0.468292 |
| Ephris+F2R+T | 18 | +3.32 | [-1.26, +7.77] | 11/7 | 0.246208 | +0.0392 | 0.030365 |
| Ephris+F2R-CV | 18 | +10.06 | [+6.72, +13.82] | 17/1 | 2.3e-05 | -0.0045 | 0.898575 |
| Ephris+F2R-CV+T | 18 | +10.06 | [+6.76, +13.89] | 17/1 | 2.3e-05 | +0.0256 | 0.089767 |

