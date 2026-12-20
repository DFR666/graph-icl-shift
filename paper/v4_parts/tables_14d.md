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

Note: six cells (k in {3, 5}, seeds 42/0/1) on Coauthor-CS. The graph has 15 classes, above the 10-way head of the checkpoint, so Ephris decodes with an eight-column ECOC codebook and one inference takes 10 to 12 minutes; each cell is therefore run once (3-fold out-of-fold context, n_oof = 45 at k = 3 and 75 at k = 5; n_query = 18,288 and 18,258). The feature homophily is h_feat = 6.647 and the old trigger fires in all six cells. Paired differences: plug-in - Ephris +0.20 pp (95% CI [0.00, +0.57], 3 wins, 0 losses, p = 0.25), grid - Ephris +0.15 pp ([-0.45, +0.74], 2 wins, 1 loss, p = 1.0), plug-in - grid +0.05 pp ([-0.54, +0.66], 3 wins, 1 loss, p = 0.63). lambda_hat* is positive in three cells (0.216, 0.038, 0.014) and negative in three (-0.070, -0.152, -0.188), where clipping to 0 makes the plug-in rule abstain from fusion and coincide with Ephris; it exceeds 1 in none of the six cells, and Spearman(lambda_cv, lambda_hat*) = 0.679. Out-of-fold accuracy is 74.7-88.9% for Ephris against 57.8-66.7% for label propagation. The NLL arm drops to 68.91% because lambda_nll = 1.5 in five cells and -0.5 in one, so clipping to [0, 1] sends it to pure label propagation (five cells) or pure Ephris (one). On this graph the plug-in rule does not lower ECE (0.2077 against 0.1941 for Ephris and 0.2408 for the grid rule). Source: `outputs/e23_coauthor.json`, `outputs/e23_coauthor_stats.json`; script `scripts/e23_coauthor_analyze.py`.
