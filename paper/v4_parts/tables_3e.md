## Table 3e. Signed boundary on real graphs (E24: six graphs, k in {1, 3, 5, 10, 20})

| graph | C | h | alpha | k* | gain at k = 1 | k = 3 | k = 5 | k = 10 | k = 20 | agree |
|---|---|---|---|---|---|---|---|---|---|---|
| cora | 7 | 0.81 | +0.78 | 1.22 | - | +8.09 | +15.76 | - | - | 2/2 |
| citeseer | 6 | 0.74 | +0.68 | 1.53 | - | +5.86 | +7.54 | - | - | 2/2 |
| pubmed | 3 | 0.80 | +0.70 | 1.47 | - | +0.01 | -1.25 | - | - | 1/2 |
| cornell | 5 | 0.12 | -0.10 | 4.06 | +0.94 | -0.40 | +1.27 | +2.51 | +6.52 | 4/5 |
| texas | 5 | 0.06 | -0.17 | 4.32 | -0.75 | +2.75 | +9.26 | +2.58 | +7.62 | 4/5 |
| wisconsin | 5 | 0.18 | -0.03 | 3.84 | -1.90 | -0.56 | +0.44 | +0.49 | +2.88 | 5/5 |

| region | n | mean gain (pp) | negative |
|---|---|---|---|
| alpha < 0, k <= k* | 6 | +0.01 | 66.7% |
| alpha < 0, k > k* | 9 | +3.73 | 0.0% |
| alpha > 0, k > k* | 6 | +6.00 | 16.7% |

Note: top: gain = accuracy(Ephris) - accuracy(Ephris-noEdge) in pp, mean over 3 (WebKB) or 5 (citation) seeds; alpha = (C h - 1)/(C - 1) from the graph's class count and edge homophily; k* = 3.75 - 3.25 alpha; the boundary predicts a negative gain iff k <= k*; "agree" counts cells whose observed sign matches. The citation graphs were not run at k = 1, 10, 20. Bottom: sign agreement is 18/21 (85.7%, Wilson 95% CI [65.4, 95.0]), recall on the five negative cells 4/5 (80.0%), specificity 14/16 (87.5%), balanced accuracy 83.8%, MCC 0.636; one-sided Mann-Whitney for alpha < 0 below against above k*, p = 0.0088. Spearman(h_feat, alpha) = 0.957 across the six graphs. Source: `outputs/e14_abstain.json` (k = 3, 5), `outputs/e24_realgraph_boundary.json` (WebKB k = 1, 10, 20), `outputs/e24_realgraph_boundary_stats.json`.
