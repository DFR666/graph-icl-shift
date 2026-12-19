## Table 14c. Per-query adaptive fusion weight (E22) vs the global plug-in rule (48 cells)

| group | n | Ephris | global plug-in | per-query ridge | per-query bin | per-query oracle | ridge - plug (pp) | bin - plug (pp) |
|---|---|---|---|---|---|---|---|---|
| citation, design seeds | 18 | 49.88 | 58.61 | 59.19 | 59.92 | 72.75 | +0.58 | +1.31 |
| citation, held-out seeds | 12 | 48.89 | 56.69 | 56.08 | 56.99 | 68.77 | -0.62 | +0.30 |
| WebKB | 18 | 56.64 | 56.21 | 51.02 | 53.61 | 65.74 | -5.19 | -2.60 |
| all | 48 | 52.17 | 57.23 | 55.35 | 56.82 | 69.13 | -1.88 | -0.41 |

Note: per-query ridge regresses the per-node optimal weight lambda_i on seven label-free observables of a node (LP confidence, LP entropy, backbone confidence, backbone entropy, ||p_L - p_E||, argmax agreement, LP top-two margin), fitted on the pooled out-of-fold nodes of the cell and clipped to [0, 1]; per-query bin uses three quantile bins of the LP margin with per-bin mean lambda_i shrunk to the global mean by n/(n + 5); per-query oracle uses the query labels and is a diagnostic upper bound only. Paired differences against the global plug-in rule: design +0.58 (95% CI [-0.83, +1.74], 13/5, p = 0.17) and +1.31 ([+0.38, +2.15], 15/3, p = 0.0056); held-out -0.62 ([-2.31, +0.94], 5/7, p = 0.52) and +0.30 ([-1.17, +1.84], 6/6, p = 0.96); WebKB -5.19 ([-10.09, -1.94], 1/14, p = 0.001) and -2.60 ([-4.82, -1.03], 2/16, p = 0.001); all 48 cells -1.88 ([-4.04, -0.30], 19/26, p = 0.08) and -0.41 ([-1.51, +0.52], 23/25, p = 0.87). Mean ECE over 48 cells: Ephris 0.1184, global 0.1072, ridge 0.1153, bin 0.1095, oracle 0.1477. Source: `outputs/e22_perquery_lambda.json`, `outputs/e22_stats.json`.
