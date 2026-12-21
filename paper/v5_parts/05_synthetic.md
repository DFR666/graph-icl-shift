### 5.1 The reference on the CSBM grid

We evaluate the CSBM grid of Section 3.3 (200 cells, three seeds, 3000 runs). For k >= 10 the finite-context reference of Proposition 3 is quantitative with no free parameter: Spearman correlation 0.966 between predicted and observed gain, mean absolute error 3.64 pp, bias -3.43 pp (n = 80). For k <= 5 it fails (Spearman 0.251, MAE 8.84 pp, bias +4.91 pp, n = 120). The in-context efficiency gap, defined as A_C(m_feat(k); 1/2) minus the observed no-edge accuracy, is largest exactly where the reference fails: 13.08 pp on average at k = 3, up to 21.07 pp at C = 2, against 3.62 pp at k = 10. Low context is therefore where the graph can substitute for labels, and where a training-free correction has something to correct.

### 5.2 The harm region and the signed boundary

The reference is sign-adaptive and predicts a non-negative gain in all 200 cells, yet 48 of the 120 low-context cells (k <= 5) are negative. The negatives concentrate where Proposition 4 places them. For alpha < 0 and k <= 5 (n = 36 cells) the mean gain is -2.95 pp and 61.1% of the cells are negative; the same alpha < 0 cells at k >= 10 (n = 24) average +3.97 pp and are negative in 4.2% of cases. For alpha > 0 the harm is confined to small k (30.8% negative at k <= 5, none at k >= 10), and at alpha = 0 (C = 2, h = 0.5) the mean gain is +0.26 pp. A rule that always predicts a gain already agrees with the observed sign in 151 of 200 cells (75.5%).

The semi-empirical boundary k* = 3.75 - 3.25 alpha, fitted on these cells, agrees with the observed sign in 173 of 200 cells (86.5%) and in 125 of 132 cells with |gain| >= 2 pp (94.7%). Fitting the line on one half of the design and testing on the other gives 84, 81, 83 and 82 of 100 for the four splits (signal scale and class count), so the boundary is not carried by one corner of the grid. Fig. 1 (left) shows the sign map and the fitted line; the lower panel of Table 2 collects the validation. An inversion of the observed accuracy through A_C(m_b(k); 1/2) locates the mechanism: for alpha < 0 the inverted weight is positive at small k (+0.71, +1.00, +0.79 at k = 1, 3, 5) while the optimum is negative (-1.68), and it crosses zero between k = 5 and k = 10 (+0.08 at k = 10, -0.17 at k = 20; Fig. 1, right). For alpha > 0 the inverted weight is negative at k = 1 and 3 (-0.28, -0.36) and turns positive at k = 5 (+0.39). The weight starts with the wrong sign and is corrected later for alpha < 0 than for alpha > 0, consistent with the larger boundary there.

![](outputs/figures/fig10_v4_boundary.png)

**Fig. 1.** The semi-empirical signed boundary. Left: sign of the observed structure gain for the 200 cells of the CSBM grid (circles: gain > 0; squares: gain < 0; k on a log scale) against the discriminant alpha = (C h - 1)/(C - 1), with the fitted line k = 3.75 - 3.25 alpha (dashed). Right: effective neighbor weight b_hat inferred from the observed accuracy against the sign-adaptive optimum b*, by sign of alpha and context k.

### 5.3 Out-of-sample validation on an independent grid

To test the boundary out of sample we ran a second CSBM grid with new seeds (7 and 8), new budgets (k in {2, 4, 6, 8, 12, 15}) and new class counts (C = 4 and 6), using only Ephris and its no-edge control (1440 runs, 360 cells). With the constants fitted on the first grid and not refitted, the line agrees with the sign of the observed gain in 312 of 360 cells (86.7%, Wilson 95% CI [82.8, 89.8]) and in 237 of 247 cells with |gain| >= 2 pp (96.0%). A rule that always predicts a gain already scores 299 of 360 (83.1%), so overall sign accuracy understates the contribution: on the 61 harmful cells the unsigned reference predictor flags only 6 (recall 9.8%, balanced accuracy 53.9%, MCC 0.163; 298/360 overall), whereas the boundary predicts 52 negative cells and detects 33 of the 61 (recall 54.1%, balanced accuracy 73.9%, MCC 0.509). The harm region reproduces: for alpha < 0 and k <= 4 the mean gain is -2.67 pp with 75.0% negative cells (n = 32), against +1.21 pp and 28.1% for k in {6, 8} and +3.44 pp and 6.2% for k >= 12. A refit on this grid gives k_0 = 2.75 and slope 6.25 with 314/360, so the level of the boundary is tightly identified while its slope is less so; the fixed line is the conservative choice because it was not tuned on these cells.

### 5.4 Transfer to real graphs

The boundary is a statement about the sign of the structure gain, so it can be tested on public graphs by measuring the gain directly as accuracy(Ephris with edges) minus accuracy(Ephris without edges). We evaluate six graphs at k in {1, 3, 5, 10, 20} per class (24 cells): three citation graphs with alpha in [0.68, 0.78] at k = 1, 3 and 5, and the three WebKB graphs with alpha in [-0.17, -0.03] at all five budgets. Table 3 lists the cells. With alpha computed from each graph's class count and edge homophily and the constants left untouched, the boundary predicts the sign in 19 of 24 cells (79.2%, Wilson 95% CI [59.5, 90.8], against 18 of 24 = 75.0% for always predicting a gain); it detects 5 of the 6 negative cells (recall 83.3%, specificity 77.8%, balanced accuracy 80.6%, MCC 0.547). The contrast on the heterophilous graphs is clear: below the boundary (k <= k*, n = 6) the mean gain is +0.01 pp with 67% negative cells, while above it (k > k*, n = 9) the mean gain is +3.73 pp with no negative cell (one-sided Mann-Whitney p = 0.0088). The predicted harm region of the citation graphs is the single cell at k = 1: there the gain is +0.46 (Cora), -0.69 (Citeseer) and +0.51 (PubMed) pp, a mean of +0.09 pp with one of three negative, so the boundary locates the weakest citation cell but misses its sign on two of the three graphs; above the boundary the citation cells are positive in five of six cases (mean +6.00 pp; PubMed at k = 5 is -1.25 pp). The harm on real graphs is small: the six negative cells lose at most 1.9 pp against a seed SD of 1.8 to 8.8 pp, the mean below the boundary on the heterophilous graphs (+0.01 pp) is a null effect, and a boundary-gated predictor that switches to the no-edge variant whenever k <= k* changes 9 of 24 cells and is neutral (net -0.35 pp, 5 wins and 4 losses). The boundary locates where structure stops helping; on these graphs the abstention it recommends is a wash rather than a gain. Two caveats bound the test: the citation graphs were not run at k = 10 and 20, and alpha needs labels, although the label-free feature-homophily ratio h_feat ranks the 24 cells as alpha does (Spearman 0.903; 0.771 over the six graphs).

**Table 2.** Sign accuracy of the semi-empirical boundary, in sample and out of sample.

| test | cells | sign accuracy | always-positive | harmful recall | balanced acc. | MCC |
|---|---|---|---|---|---|---|
| CSBM grid, in sample (line fitted here) | 200 | 173 (86.5%) | 151 (75.5%) | - | - | - |
| CSBM grid, split-half (four splits) | 400 | 81-84% per split | - | - | - | - |
| Independent CSBM grid (new seeds, budgets, C) | 360 | 312 (86.7%) | 299 (83.1%) | 33/61 (54.1%) | 73.9% | 0.509 |
| Six real graphs, k in {1, 3, 5, 10, 20} | 24 | 19 (79.2%) | 18 (75.0%) | 5/6 (83.3%) | 80.6% | 0.547 |

Note: "always-positive" is a rule that predicts a non-negative gain in every cell. On the independent grid the unsigned reference predictor of Proposition 3 reaches 298/360 (82.8%) overall and 6/61 (9.8%) on the harmful cells (balanced accuracy 53.9%, MCC 0.163); a refit of the line on that grid gives k_0 = 2.75 and slope 6.25 with 314/360. Wilson 95% CI for the boundary sign accuracy is [82.8, 89.8] on the independent grid and [59.5, 90.8] on the six real graphs. The per-cell table is Table 3.

**Table 3.** Signed boundary on real graphs (six graphs, k in {1, 3, 5, 10, 20}).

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

Note: top: gain = accuracy(Ephris) - accuracy(Ephris-noEdge) in pp, mean ± seed SD over 3 (WebKB) or 5 (citation) seeds; alpha = (C h - 1)/(C - 1) from the graph's class count and edge homophily; k* = 3.75 - 3.25 alpha; the boundary predicts a negative gain iff k <= k*; "agree" counts cells whose observed sign matches. The citation graphs were not run at k = 10 and 20; their k = 1 cells (the predicted harm region, k* = 1.22 to 1.53) give +0.46 (Cora), -0.69 (Citeseer) and +0.51 (PubMed) pp. Bottom: sign agreement is 19/24 (79.2%, Wilson 95% CI [59.5, 90.8]), against 18/24 (75.0%) for a rule that always predicts a gain; recall on the six negative cells 5/6 (83.3%), specificity 14/18 (77.8%), balanced accuracy 80.6%, MCC 0.547; one-sided Mann-Whitney for alpha < 0 below against above k*, p = 0.0088. The six negative cells lose at most 1.9 pp against seed SD of 1.8 to 8.8 pp, and the mean gain below the boundary on the heterophilous graphs (+0.01 pp) is a null effect. Spearman(h_feat, alpha) = 0.903 over the 24 cells (0.771 over the six graphs).
