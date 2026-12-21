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
