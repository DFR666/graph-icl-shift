### 3.1 Datasets, budgets and metrics

We use seven public node classification graphs (Table 1): five core graphs (Cora, Cornell, Texas, Wisconsin [55, 56] and Reed98 [57]) and two larger citation graphs (Citeseer and PubMed [55, 58, 59]). An eighth graph, Coauthor-CS (18,333 nodes, 6,805 features, 15 classes, homophily 0.808), is used only for the large-graph test of Section 8.4; because 15 classes exceed the 10-way head of the Ephris checkpoint, the model decodes with an eight-column error-correcting output code. Label budgets follow the earlier protocol: the high regime puts 50% of the labeled nodes per class in the context, the low regime k = 5 per class, and the shift suite uses k in {1, 3, 10, 20} per class. Splits are stratified and class-balanced unless a shift changes the balance; seeds are 42, 0, 1, 2, 3 for the baseline suite and 42, 0, 1 for the shift and fusion suites.

**Table 1.** Dataset statistics.

| Dataset | Nodes | Edges | Features | Classes | Homophily | Mean degree |
|---|---|---|---|---|---|---|
| Cora | 2708 | 6632 | 1433 | 7 | 0.810 | 4.90 |
| Citeseer | 3327 | 6215 | 3703 | 6 | 0.736 | 3.74 |
| PubMed | 19717 | 54182 | 500 | 3 | 0.802 | 5.50 |
| Cornell | 183 | 368 | 1703 | 5 | 0.123 | 4.02 |
| Texas | 183 | 370 | 1703 | 5 | 0.061 | 4.04 |
| Wisconsin | 251 | 575 | 1703 | 5 | 0.178 | 4.58 |
| Reed98 | 962 | 19293 | 745 | 2 | 0.450 | 40.11 |

Metrics are accuracy, macro-F1, and expected calibration error (ECE) with 15 equal-width bins [45]. The structure gain of a cell is accuracy(full graph) minus accuracy(no-edge control), where the no-edge control is the same model with all edges removed. Paired comparisons use two-sided Wilcoxon signed-rank tests over (cell, seed) records; where a family of such tests supports one claim, Holm-adjusted p values are reported alongside the raw ones (Section 9.3).

### 3.2 Backbones and baselines

The primary backbone is Ephris [1], a sparse message-passing graph ICL model with released weights; it consumes raw node features. The second backbone is GILT [2], a tuning-free graph transformer that uses its own preprocessing (PCA to 128 dimensions and batch normalization) and test-time augmentation; it is evaluated on Cora, the three WebKB graphs, and two reproduction checks. The baselines are GCN [60], GAT [61], GraphSAGE [62], APPNP [63], GPRGNN [9], H2GCN [10], label propagation (LP) with normalized adjacency and alpha = 0.9 [33, 34], and a two-layer MLP. All models are implemented in PyTorch Geometric [64], and all baselines are trained on the context nodes only, with 200 full-batch epochs, dropout 0.5, weight decay 5 x 10^-4, and hyperparameters (learning rate in {0.01, 0.005}, hidden width in {64, 128}) selected by three-fold stratified cross-validation inside the context and refit on the full context. The official protocol row-normalizes inputs to unit L1 norm for the GNN baselines; Ephris receives raw features. Section 7 shows that this asymmetry matters, and reruns the full shift suite with L2-normalized baselines.

### 3.3 Shift operators and synthetic protocol

The shift suite applies sixteen perturbations in six families to the four core graphs (Cora, Cornell, Texas, Wisconsin): four homophily levels (rewiring to target h in {0.7, 0.5, 0.3, 0.2}), four feature-noise levels (SNR 20, 10, 5, 2 dB), a long-tailed query prior (rho = 0.5), a 20:1 context class imbalance, two degree strata (top and bottom 25%), and four label budgets (k = 1, 3, 10, 20). The CSBM experiments use C in {2, 3, 5, 7}, h in {0.1, 0.3, 0.5, 0.7, 0.9}, s in {0.5, 1.0}, k in {1, 3, 5, 10, 20}, orthogonal class means with d = 10 and mean degree 20.05. Protocol details, the full baseline grid, and the normalization control are in Appendix B.
