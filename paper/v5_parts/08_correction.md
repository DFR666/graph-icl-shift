### 8.1 From a grid rule to a plug-in rule

Before Proposition 6, the fusion weight was a hyperparameter. A hand-set trigger (2 <= k_hat <= 5, at least three classes, feature homophily h_feat >= 1.5) decided whether to fuse, and a five-point grid {0, 0.25, 0.5, 0.75, 1} decided how much. The cross-validated grid rule F2R-CV selects the grid weight by three-fold out-of-fold accuracy and gains +10.06 pp over Ephris on the six triggered budget cells (17 wins, 1 loss, p = 2.3 x 10^-5) without raising ECE (0.0951 to 0.0905). Three simpler fixes fail: always-on LP fusion loses 0.45 pp and raises ECE by 0.0251; temperature scaling restores about 70% of the calibration cost of a held-out context (dECE -0.0105) but cannot recover accuracy and does not transfer to the fused posterior; and context selection by personalized PageRank loses 2.17 pp. The grid rule works, but it carries three thresholds, a grid, and a trigger region that was identified on the same budget cells.

### 8.2 The plug-in rule on six graphs

Proposition 6 replaces the grid by a single scalar. Table 7 reports the comparison on the six graphs of the fusion suite (k in {3, 5}, five seeds on the three citation graphs and three seeds on WebKB). On the 18 citation design cells the plug-in rule averages 58.60% against 49.90% for Ephris (+8.70 pp, 95% CI [+5.23, +12.72], 16 wins, 0 losses, p = 4.4 x 10^-4), the grid rule 59.70% (+9.80 pp), the guarded variant 57.46% and the NLL variant 49.09%. On the 12 held-out cells (seeds 2 and 3, not used to fix the rule) the plug-in rule averages 56.69% against 48.88% (+7.82 pp, 95% CI [+4.83, +10.94], 12 wins, 0 losses) and is 1.43 pp ahead of the grid rule. The two weights agree closely: Spearman(lambda_cv, lambda_hat*) = 0.865 over all 48 cells. Calibration improves with accuracy on the citation cells (ECE 0.0961 for Ephris, 0.0825 for the plug-in rule on the design seeds and 0.0735 on the held-out seeds). On the 18 WebKB cells, where the hand-set trigger never fires, the plug-in rule loses only 0.40 pp (1 win, 2 losses, p = 0.29) against 1.97 pp for the trigger-free grid rule, because the sign condition makes it abstain in 12 of 18 cells: the mean lambda_hat* is -0.07 at Cornell k = 3, -0.09 at Texas k = 5, and -0.23 and -0.18 at Wisconsin k = 3 and k = 5. The out-of-fold guard reduces the WebKB false positives to 1 of 18 cells and -0.07 pp, at a cost of 1.1 pp on the design seeds and 1.3 pp on the held-out seeds; we report the plain rule as the method and the guarded version as a conservative variant. Across all 48 cells the plug-in rule averages 57.19% against 52.12% for Ephris and 56.65% for the grid rule. Fig. 5 shows the weight agreement and the citation accuracy.

![](outputs/figures/fig9_v3_fusion.png)

**Fig. 5.** Plug-in fusion versus the grid rule. Left: closed-form weight lambda_hat* (Brier) against the grid weight lambda_cv selected by F2R-CV for all 48 budget cells, with the diagonal dashed (Spearman 0.865). Right: accuracy on the six citation-graph budget cells (Cora, Citeseer, PubMed at k = 3 and k = 5) for Ephris, F2R-CV and the plug-in rule.

**Table 7.** Plug-in fusion against the grid rule and the NLL variant (six graphs, k in {3, 5}).

| split | cells | Ephris | grid | plug-in | guard | NLL | plug-in - Ephris (pp) | wins/losses | p | ECE Ephris / plug-in |
|---|---|---|---|---|---|---|---|---|---|---|
| citation, design seeds | 18 | 49.90 | 59.70 | 58.60 | 57.46 | 49.09 | +8.70 | 16/0 | 4.4 x 10^-4 | 0.0961 / 0.0825 |
| citation, held-out seeds | 12 | 48.88 | 55.27 | 56.69 | 55.39 | 46.41 | +7.82 | 12/0 | 4.9 x 10^-4 | 0.0961 / 0.0735 |
| WebKB (trigger never fires) | 18 | 56.50 | 54.53 | 56.10 | 56.42 | 35.84 | -0.40 | 1/2 | 0.29 | - |
| all six graphs, all seeds | 48 | 52.12 | 56.65 | 57.19 | 56.55 | 43.45 | +5.07 | - | - | - |

Note: grid = F2R-CV weight selection applied to every cell without the hand-set trigger; plug-in = lambda_hat* > 0 with lambda = clip(lambda_hat*, 0, 1); guard = plug-in with the out-of-fold accuracy guard; NLL = convex log-loss minimiser. Paired differences: grid - Ephris +9.80 pp on the design seeds (15/0, p = 6.6 x 10^-4), +6.39 pp on the held-out seeds (9/1, p = 0.0059), -1.97 pp on WebKB (p = 0.17); plug-in - grid -1.10 pp on the design seeds (p = 0.036, Holm-adjusted p = 0.21) and +1.43 pp on the held-out seeds (p = 0.37). Decisions (plug-in / guard / grid): 16/11/15 on the design seeds, 12/8/10 on the held-out seeds, 6/1/6 on WebKB. The per-cell table is Appendix Table B12.

### 8.3 A second backbone and negative results

On GILT the fusion boundary is the same property of the pair of predictors, but the plug-in rule's advantage over the grid rule depends on the strength of the backbone: when the backbone is weak and its out-of-fold posteriors are noisy, the grid rule can be ahead (Appendix Table B16). Two further negative results bound the correction: context selection by personalized PageRank loses 2.17 pp on the shifted cells, and temperature scaling fitted on out-of-fold fusion does not transfer to the deployed full-context fusion.

### 8.4 The boundaries of the rule

Three scope results mark where the scalar rule stops working (Table 8). First, a context-size floor: on Reed98 (C = 2, k in {3, 5}), the out-of-fold context has only 6 or 10 nodes, the closed-form weight leaves the convex range in four of six cells (lambda_hat* = 1.17, 1.80, 2.36, 2.99) and is clipped to 1, so the rule reduces to label propagation and the mean gain vanishes (-0.37 pp, ECE 0.1563 to 0.1234). The failure boundary is the size of the out-of-fold context rather than the graph: lambda_hat* is a ratio of two sample covariances with O(1/n_oof) noise. Even at n_oof >= 9 the rule is not risk-free: on the six graphs of Table 7 the smallest out-of-fold context is 9 and single-cell losses of up to 6.47 pp occur, which the guard removes. Second, per-query weights: the Brier-optimal weight of a single query varies across queries (47% of the out-of-fold nodes have lambda_i = 0, 36% have lambda_i = 1) and an oracle using query labels gains +11.9 pp over the global rule (95% CI [+10.37, +13.65], 48 wins, 0 losses), but a label-free mapping from query-time observables fitted on the 9 to 35 out-of-fold nodes of a cell does not realise this headroom (ridge -1.88 pp, p = 0.08; three-bin rule -0.41 pp, p = 0.87; pooled over 48 cells), and neither improves ECE (0.1072 for the global rule, 0.1153 and 0.1095). Third, scale: on Coauthor-CS (18,333 nodes, 15 classes, eight-column ECOC, n_oof 45 and 75) the plug-in rule averages 84.51% against 84.31% for Ephris (+0.20 pp, 95% CI [0.00, +0.57], 3 wins, 0 losses, p = 0.25), abstains in three of six cells (lambda_hat* between -0.19 and 0.22), never exceeds 1, and does not improve ECE (0.1941 to 0.2077). Finally, abstaining from fusion is not the same as abstaining from the graph: removing edges altogether costs accuracy on WebKB (-2.13 pp, 6 of 18 cells), Cora (-11.9 pp, 0 of 10) and Citeseer (-6.7 pp, 0 of 10), and helps only on PubMed (+0.62 pp, 7 of 10), where the no-edge control still remains 9.0 pp below label propagation.

**Table 8.** Boundaries of the plug-in rule.

| setting | cells | result |
|---|---|---|
| Reed98 (C = 2, n_oof 6 or 10) | 6 | lambda_hat* > 1 in 4 of 6 cells, clipped to 1; plug-in 50.41 against 50.78 for Ephris (-0.37 pp, 95% CI [-5.14, +4.24], 4 wins, 2 losses); ECE 0.1563 to 0.1234 |
| per-query weights, six graphs | 48 | oracle +11.9 pp over the global rule (48 wins, 0 losses); label-free ridge -1.88 pp (p = 0.08), bin rule -0.41 pp (p = 0.87); ECE 0.1072 (global) against 0.1153 / 0.1095 |
| Coauthor-CS (15 classes, n_oof 45 or 75) | 6 | plug-in 84.51 against 84.31 for Ephris (+0.20 pp, 95% CI [0.00, +0.57], 3 wins, 0 losses); lambda_hat* in [-0.19, 0.22], abstains in 3 of 6 cells; ECE 0.1941 to 0.2077 |
| no-edge control instead of fusion | 4 graphs | WebKB -2.13 pp (6 of 18), Cora -11.9 pp (0 of 10), Citeseer -6.7 pp (0 of 10), PubMed +0.62 pp (7 of 10) |

Note: details of the three scope results are Appendix Tables B13 to B15; the no-edge control is reported in Section 8.4.
