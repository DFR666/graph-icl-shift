# When Does Graph Structure Hurt Graph In-Context Learning? A Semi-Empirical Signed Boundary and a Principled Fusion Rule

## Abstract

Graph in-context learning (graph ICL) predicts node labels from a few labeled context nodes without parameter updates. We ask when graph structure helps, when it hurts, and which training-free correction follows. In a finite-context CSBM we show that the neighbor-mean signal is proportional to the discriminant alpha = (C h - 1)/(C - 1), that a prior-locked positive propagator loses whenever alpha < 0 and alpha^2 <= tau^2, and that its effective weight stays anti-aligned until the context exceeds k* = k_0 ln(1 + b_0/|b*|). On a 3000-run grid the semi-empirical boundary k* = 3.75 - 3.25 alpha reproduces the observed sign in 173 of 200 cells in sample; out of sample it predicts 312 of 360 signs on an independent grid (86.7%, against 83.1% for always predicting a gain; on the 61 harmful cells recall 54.1%, MCC 0.509) and 19 of 24 signs on six real graphs (79.2%, against 75.0%). A Brier-optimal fusion rule with a closed-form out-of-fold weight decides whether and how much to fuse: it gains +8.70 pp over the backbone on design seeds and +7.82 pp on held-out seeds, matches a cross-validated grid rule, and abstains by itself on 12 of 18 out-of-trigger cells. Its limits are explicit: a context-size floor, an unrealised per-query oracle gap (+11.9 pp), and marginal large-graph gains. Finally, an L2 rerun of the 64-cell shift suite shows that the L1 protocol accounts for most of graph ICL's margin over tuned GNNs: the paired advantage falls from +1.79 to -0.78 pp.

**Keywords:** graph in-context learning; graph foundation models; finite-context estimation; structural bias; calibration; label propagation; node classification

## 1. Introduction

Graph neural networks (GNNs) are the default tool for node classification, yet their deployment still assumes a labeled training set of reasonable size for every new graph. Graph foundation models have recently challenged this assumption. A particularly clean form of adaptation is graph in-context learning (graph ICL): a model pretrained on synthetic graphs receives a handful of labeled context nodes of a test graph and predicts the labels of all remaining nodes in a single forward pass, with no parameter updates [1, 2, 6]. Backbones differ in architecture and in the pretraining prior, and a growing benchmark literature ranks them [3, 7].

The ranking question has crowded out a prior one. Structure is not free information: a neighbor average helps only when neighbors carry the class signal, and it hurts when they do not. Prior work on heterophily shows that GNNs fail when the homophily assumption breaks [9, 10, 30], and work on contextual stochastic block models (CSBMs) quantifies when structure helps a Bayes classifier [8, 22, 23]. For graph ICL, however, three questions remain open. First, why does structure help at all, and when should it stop helping? Second, how does graph ICL behave when the structural properties of the graph change at test time, and how much of its apparent robustness is real? Third, can a training-free correction extend its operating envelope, and when should such a correction abstain?

This paper answers these questions with a finite-context theory, a controlled synthetic grid, a stress test on public graphs, and a principled fusion rule. The theory starts from the neighbor-mean discriminant alpha = (C h - 1)/(C - 1) and a finite-context variance term, then models the pretrained predictor as a prior-locked propagator whose effective neighbor weight is anti-aligned at small context and is corrected only once the context is large enough. This yields a signed boundary in (k, alpha): on the CSBM grid it is well approximated by the semi-empirical line k* = 3.75 - 3.25 alpha, with two constants fitted once, and it predicts out of sample both on an independent grid and on six public graphs. The same analysis yields a Brier-optimal fusion weight lambda* with a closed-form out-of-fold estimate, which decides both whether and how much to fuse label propagation with the backbone, and which abstains on its own when label propagation is weaker than the backbone. We also document where the rule stops working: a context-size floor, an unrealised per-query oracle gap, and a safe but marginal behaviour on the largest graph.

**Contributions.** (i) A finite-context theory of graph ICL with a semi-empirical signed boundary: two first-moment propositions for the discriminant, a finite-context reference with no free parameter, two propositions for a prior-locked propagator that give the boundary k* = k_0 ln(1 + b_0/|b*|) and its empirical approximation k* = 3.75 - 3.25 alpha, and a Brier-optimal fusion proposition with a closed-form weight and an automatic fusion test. (ii) Out-of-sample evidence for the boundary: 312 of 360 signs on an independent 1440-run grid (86.7%, against 83.1% for always predicting a gain; on the 61 harmful cells recall 54.1%, MCC 0.509) and 19 of 24 signs on six real graphs (79.2%, against 75.0%). (iii) A training-free fusion rule that matches a cross-validated grid rule on six graphs while removing three hand-set thresholds, and an explicit map of its boundaries. (iv) A methodological finding with consequences beyond this paper: under the official L1 input normalization graph ICL looks more robust than it is; when the same baselines are retrained with L2-normalized inputs, the paired margin on the 64-cell shift suite falls from +1.79 pp to -0.78 pp.

Section 2 positions the work; Section 3 fixes the protocol; Section 4 develops the theory; Section 5 validates the boundary on CSBMs and real graphs; Sections 6 and 7 report the clean comparison and the shift stress test; Section 8 derives and evaluates the fusion rule; Section 9 discusses limitations and Section 10 concludes.

## 2. Related Work

**In-context learning and graph foundation models.** In-context learning (ICL) was popularised by large language models, where a handful of input-output pairs in the prompt steers a frozen model [11], and was then isolated in controlled settings [12]; theoretical work reads ICL as implicit gradient descent or Bayesian inference [13, 14, 15, 16]. Graph ICL transfers the idea to graphs. GILT is a tuning-free graph transformer that uses class semantics and node features as tokens [2]; Ephris replaces dense attention with sparse message passing and is pretrained on synthetic structural causal models [1]; Node4All, NodePFN, Acacia, GTAlign and NodeGround extend the family with different pretraining corpora, priors and benchmarks [3, 4, 5, 6, 7]. Closely related are prompt- and propagation-based approaches for node classification [17, 18, 19, 20, 21]. Most of this literature compares architectures or ranks models; we instead ask when the graph channel itself helps or hurts, and our theory is orthogonal to the choice of backbone.

**Heterophily, oversmoothing and structural theory.** GNNs degrade when edges connect different classes, and heterophily-aware designs such as GPRGNN and H2GCN recover part of the loss [9, 10]; related analyses of homophily and heterophily include [27, 28, 29, 30, 31, 32]. Graph convolutions and oversmoothing have been analysed in terms of propagation operators and random walks [22, 23, 24, 25, 26]. Our Propositions 1 to 3 are close in spirit to the known-mean CSBM analysis of [8] but add the finite-context estimation variance and, more importantly, a model of the pretrained predictor as a prior-locked propagator; that model explains why a predictor that ignores the sign of the discriminant can lose to its own no-edge control, a regime that sign-adaptive analyses cannot represent. Distribution shift on graphs has been studied through invariance, robustness and out-of-distribution detection [38, 39, 40, 41, 42]; our shift suite complements these methods with a controlled structural perturbation grid.

**Calibration, abstention and training-free correction.** Expected calibration error [45], modern calibration analyses [46, 47, 48, 49, 50] and conformal or selective prediction [51, 52] are standard tools for deciding when a prediction should be trusted. Test-time adaptation modifies the predictor at deployment [43, 44]; our fusion rule is training-free and closed-form instead: the Brier-optimal mixture weight is a ratio of two out-of-fold covariances, and its sign decides whether to fuse at all. This connects to classical label-propagation and graph-diffusion scores [33, 34, 35, 36, 37]. Evaluation methodology also matters here: unfair splits, missing repeated runs and weak baselines distort graph-learning comparisons [53, 54], and our L1/L2 result is a case in point.

## 3. Problem Setup and Protocol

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

Metrics are accuracy, macro-F1, and expected calibration error (ECE) with 15 equal-width bins [45]. The structure gain of a cell is accuracy(full graph) minus accuracy(no-edge control), where the no-edge control is the same model with all edges removed.

### 3.2 Backbones and baselines

The primary backbone is Ephris [1], a sparse message-passing graph ICL model with released weights; it consumes raw node features. The second backbone is GILT [2], a tuning-free graph transformer that uses its own preprocessing (PCA to 128 dimensions and batch normalization) and test-time augmentation; it is evaluated on Cora, the three WebKB graphs, and two reproduction checks. The baselines are GCN [60], GAT [61], GraphSAGE [62], APPNP [63], GPRGNN [9], H2GCN [10], label propagation (LP) with normalized adjacency and alpha = 0.9 [33, 34], and a two-layer MLP. All models are implemented in PyTorch Geometric [64], and all baselines are trained on the context nodes only, with 200 full-batch epochs, dropout 0.5, weight decay 5 x 10^-4, and hyperparameters (learning rate in {0.01, 0.005}, hidden width in {64, 128}) selected by three-fold stratified cross-validation inside the context and refit on the full context. The official protocol row-normalizes inputs to unit L1 norm for the GNN baselines; Ephris receives raw features. Section 7 shows that this asymmetry matters, and reruns the full shift suite with L2-normalized baselines.

### 3.3 Shift operators and synthetic protocol

The shift suite applies sixteen perturbations in six families to the four core graphs (Cora, Cornell, Texas, Wisconsin): four homophily levels (rewiring to target h in {0.7, 0.5, 0.3, 0.2}), four feature-noise levels (SNR 20, 10, 5, 2 dB), a long-tailed query prior (rho = 0.5), a 20:1 context class imbalance, two degree strata (top and bottom 25%), and four label budgets (k = 1, 3, 10, 20). The CSBM experiments use C in {2, 3, 5, 7}, h in {0.1, 0.3, 0.5, 0.7, 0.9}, s in {0.5, 1.0}, k in {1, 3, 5, 10, 20}, orthogonal class means with d = 10 and mean degree 20.05. Protocol details, the full baseline grid, and the normalization control are in Appendix B.

## 4. A Finite-Context Theory of Graph Structure in In-Context Learning

### 4.1 Setting and the discriminant

We work with a contextual stochastic block model (CSBM) with C classes, orthogonal class means mu_c (||mu_c||^2 = mu^2, &lt;mu_c, mu_c'&gt; = 0 for c != c'), node features x_i = mu_{c_i} + eps_i with eps_i ~ N(0, I_d), edge homophily h, and average degree d_bar. The neighbor mean of node i is x_bar_i = (x_i + sum_{j in N(i)} x_j)/(1 + d_bar); when the self-loop is removed we write x_bar_i^0 = sum_{j in N(i)} x_j/d_bar. We write alpha = (C h - 1)/(C - 1) for the discriminant and consider the family of propagated representations z_b = x + b x_bar with b in R: b = d_bar is the self-loop graph, b = 0 the no-edge control, and b > 0 a prior-locked positive propagator. Given the class, z_b has mean gamma_b mu_c with gamma_b = 1 + b alpha and covariance sigma_b^2 I_d with sigma_b^2 = 1 + b^2 tau^2 + 2 b c, where c = 1/(1 + d_bar) and tau^2 = (1 + d_bar (mu^2 (1 - alpha^2) + 1))/(1 + d_bar)^2 are the covariance parameters of the self-loop pair (x, x_bar). For two classes let L^2 = ||mu_c - mu_c'||^2 and m_0 = &lt;mu_c, mu_c - mu_c'&gt; (m_0 = mu^2 and L^2 = 2 mu^2 for orthogonal means). For C classes with equal pairwise margins m and equicorrelation rho of the C - 1 pairwise score differences, A_C(m; rho) = integral phi(z) Phi((m - sqrt(rho) z)/sqrt(1 - rho))^{C-1} dz is the accuracy of the maximum-score rule; it is strictly increasing in m, and rho = 1/2 for orthogonal means.

**Proposition 1 (neighbor-mean signal).** E[x_bar_i | c_i = c] = alpha mu_c. The neighbor mean carries class information in proportion to alpha, is uninformative at h = 1/C, and is anti-aligned when h < 1/C.

**Proposition 2 (structure gain is monotone in |alpha|).** Assume in addition that, given the class, x_i ~ N(mu_c, I_d) and the self-loop-free neighbor mean x_bar_i^0 ~ N(alpha mu_c, tau^2 I_d) are independent, and let r(alpha) = mu sqrt(1 + alpha^2/tau^2). Then (1) the Bayes classifier on (x_i, x_bar_i^0) has accuracy A_C(r(alpha)); (2) A_C is strictly increasing in r; (3) the structure gain Delta(alpha) = A_C(r(alpha)) - A_C(mu) satisfies Delta(alpha) >= 0, with equality if and only if alpha = 0, and Delta is strictly increasing in |alpha|. The discriminant alpha, not the homophily h alone, is the quantity that governs whether structure helps.

### 4.2 Finite-context reference

Let hat mu_c be the bias-corrected Gaussian prototype built from k exemplars of class c, hat mu_c = mu_c + bar eps_c with bar eps_c ~ N(0, I_d/k), and let the plug-in score be g_c(x, x_bar) = &lt;(x, x_bar), (hat mu_c, alpha_eff hat mu_c)&gt; - (1 + alpha_eff^2)||hat mu_c||^2/2, with alpha_eff = (1 + d_bar alpha)/(1 + d_bar).

**Proposition 3 (finite-context reference).** (1) Feature-only: the pairwise score difference D_{cc'} = g_c(x) - g_{c'}(x) has mean m_0 and variance V(k) = L^2 + 2 mu^2/k + 2 d/k + d/k^2, so the standardized margin is m_feat(k) = m_0/sqrt(V(k)) and the accuracy is A_C(m_feat(k); rho); as k tends to infinity m_feat(k) tends to m_0/L, the known-mean value of Proposition 2. (2) With the self-loop graph: the pair (x, x_bar) has mean difference (Delta, alpha_eff Delta) and covariance M tensor I_d with M = [[1, c], [c, tau^2]], and the standardized margin is m_graph^2(k) = (mu^2/2) v^T M^{-1} v phi(k), where v = (1, alpha_eff)^T and phi(k) = 2 mu^2/(2 mu^2 + 2 mu^2/k + 2 d/k + d/k^2). The reference structure gain is Delta_ref(alpha, k) = A_C(m_graph(k); 1/2) - A_C(m_feat(k); 1/2), which is non-negative for every alpha and k because the reference classifier is free to choose the sign of the neighbor term. For a regular simplex the attenuation is governed by (C - 1)/k, so the same k is much less sufficient when there are many classes; the reference is quantitative for k >= 10 and fails for k <= 5 (Section 5.1).

### 4.3 The prior-locked propagator and the semi-empirical signed boundary

A pretrained graph ICL model is not free to choose the sign of the neighbor term: its propagation is learned on homophilous pretraining graphs, and a short context cannot tell it whether neighbors are informative or anti-informative. A plug-in classifier built from k context nodes on z_b = x + b x_bar has standardized margin m_b(k) = gamma_b^2 mu^2 / sqrt(V_b(k)) with V_b(k) = 2 gamma_b^2 sigma_b^2 mu^2 (1 + 1/k) + 2 d sigma_b^4/k + d sigma_b^4/k^2, and accuracy A_C(m_b(k); 1/2). Maximizing the limiting signal-to-noise ratio gamma_b^2/sigma_b^2 gives the sign-adaptive optimum b* = (alpha - c)/(tau^2 - alpha c).

**Proposition 4 (sign of a prior-locked propagator).** Let G(b, k) = A_C(m_b(k); 1/2) - A_C(m_0(k); 1/2). Then (1) sign G(b, k) = sign(m_b(k) - m_0(k)); (2) as k tends to infinity, G(b, infinity) > 0 if and only if b (alpha - c + (b/2)(alpha^2 - tau^2)) > 0; (3) for b > 0: (a) if alpha < 0 and alpha^2 <= tau^2, then G(b, infinity) < 0 for every b > 0; (b) if alpha < 0 and alpha^2 > tau^2, then G(b, infinity) < 0 for 0 < b < b_H = 2(c - alpha)/(alpha^2 - tau^2) and G(b, infinity) > 0 for b > b_H; (c) if alpha > c, then G(b, infinity) > 0 for every b > 0. In words, a predictor that always propagates with a positive weight cannot benefit from a graph whose neighbor signal is anti-aligned, because the propagated representation dilutes the class mean; only the cells with alpha^2 > tau^2 and a large enough positive weight escape.

**Proposition 5 (finite-context adaptation).** At finite k the predictor does not know b*. Model its effective weight by b_k = b* + (b_0 - b*) exp(-k/k_0) with a positive prior b_0 and a rate k_0 > 0, and let G_k = A_C(m_{b_k}(k); 1/2) - A_C(m_0(k); 1/2). If alpha < 0 and alpha^2 <= tau^2, the boundary k* at which G_k changes sign solves b_{k*} = 0, that is k* = k_0 ln(1 + b_0/|b*|). If alpha > c, the interpolation produces no sign change; the gain can be negative only through the finite-k variance term, which is largest at k = 1.

**Remark 4.1 (semi-empirical boundary).** Proposition 5 fixes the functional form of the boundary but not its constants. Because b* is approximately proportional to alpha for small |alpha|, the boundary is slowly varying in alpha, and on the CSBM grid it is well approximated by the line k* = 3.75 - 3.25 alpha, with two constants fitted on that grid. We therefore call it a semi-empirical signed boundary and separate fitting from validation: in sample the line reproduces the observed sign in 173 of 200 cells; split-half transfer gives 81 to 84%; with the constants fixed it predicts 312 of 360 signs on an independent grid (86.7%, against 83.1% for always predicting a gain; on the 61 harmful cells recall 54.1%, MCC 0.509) and 19 of 24 signs on six real graphs (79.2%, against 75.0%). The condition alpha^2 <= tau^2 of Proposition 5 does not hold everywhere: at C = 2, h = 0.1 (alpha = -0.8) the bracket of Proposition 4(2) turns positive for b > b_H and the observed gain is +13.8 and +14.8 pp at k = 10 and 20, so that cell is outside the proposition and covered only by the fitted line. A numerical check of Propositions 4 and 5 on 480 simulated cells agrees with the predicted sign in 114/120, 116/120 and 117/120 cells at k = 3, 5 and 10 (Appendix A).

### 4.4 Brier-optimal fusion and the plug-in rule

Suppose two posteriors are available for each query: the backbone p_E and label propagation p_L. Consider the mixture p_lambda = (1 - lambda) p_E + lambda p_L and the Brier risk E ||p_lambda - e||^2, where e is the one-hot label.

**Proposition 6 (Brier-optimal fusion).** The Brier risk is a convex quadratic in lambda and is minimized by lambda* = &lt;e - p_E, p_L - p_E&gt; / ||p_L - p_E||^2, clipped to [0, 1], with R(lambda*) < R(0) if and only if &lt;e - p_E, p_L - p_E&gt; > 0. The condition lambda* > 0 is therefore a test of whether fusing beats not fusing: when the two posteriors disagree in the direction of the label, lambda* is positive; when label propagation is weaker and anti-correlated with the residual, lambda* is negative and the rule abstains.

The weight is not available at deployment because query labels are hidden, but both posteriors are computable on the labeled context. We split the context into three stratified folds, compute p_E and p_L out of fold, and form the plug-in estimate lambda_hat* as the ratio of the averaged inner products to the averaged squared norm. The deployed weight is clip(lambda_hat*, 0, 1) when lambda_hat* > 0 and zero otherwise, and the deployed prediction uses the full-context posteriors. A conservative variant (the out-of-fold guard) fuses only when lambda_hat* > 0 and the out-of-fold accuracy of the fused prediction exceeds that of the backbone. Neither variant uses query labels, and neither has a hand-set threshold: the sign of lambda_hat* is the fusion test.

## 5. Synthetic Evidence: The Semi-Empirical Signed Boundary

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

The boundary is a statement about the sign of the structure gain, so it can be tested on public graphs by measuring the gain directly as accuracy(Ephris with edges) minus accuracy(Ephris without edges). We evaluate six graphs at k in {1, 3, 5, 10, 20} per class (24 cells): three citation graphs with alpha in [0.68, 0.78] at k = 1, 3 and 5, and the three WebKB graphs with alpha in [-0.17, -0.03] at all five budgets. With alpha computed from each graph's class count and edge homophily and the constants left untouched, the boundary predicts the sign in 19 of 24 cells (79.2%, Wilson 95% CI [59.5, 90.8], against 18 of 24 = 75.0% for always predicting a gain); it detects 5 of the 6 negative cells (recall 83.3%, specificity 77.8%, balanced accuracy 80.6%, MCC 0.547). The contrast on the heterophilous graphs is clear: below the boundary (k <= k*, n = 6) the mean gain is +0.01 pp with 67% negative cells, while above it (k > k*, n = 9) the mean gain is +3.73 pp with no negative cell (one-sided Mann-Whitney p = 0.0088). The predicted harm region of the citation graphs is the single cell at k = 1: there the gain is +0.46 (Cora), -0.69 (Citeseer) and +0.51 (PubMed) pp, a mean of +0.09 pp with one of three negative, so the boundary locates the weakest citation cell but misses its sign on two of the three graphs; above the boundary the citation cells are positive in five of six cases (mean +6.00 pp; PubMed at k = 5 is -1.25 pp). The harm on real graphs is small: the six negative cells lose at most 1.9 pp against a seed SD of 1.8 to 8.8 pp, the mean below the boundary on the heterophilous graphs (+0.01 pp) is a null effect, and a boundary-gated predictor that switches to the no-edge variant whenever k <= k* changes 9 of 24 cells and is neutral (net -0.35 pp, 5 wins and 4 losses). The boundary locates where structure stops helping; on these graphs the abstention it recommends is a wash rather than a gain. Two caveats bound the test: the citation graphs were not run at k = 10 and 20, and alpha needs labels, although the label-free feature-homophily ratio h_feat ranks the 24 cells as alpha does (Spearman 0.903; 0.771 over the six graphs).

**Table 2.** Sign accuracy of the semi-empirical boundary, in sample and out of sample.

| test | cells | sign accuracy | always-positive | harmful recall | balanced acc. | MCC |
|---|---|---|---|---|---|---|
| CSBM grid, in sample (line fitted here) | 200 | 173 (86.5%) | 151 (75.5%) | - | - | - |
| CSBM grid, split-half (four splits) | 400 | 81-84% per split | - | - | - | - |
| Independent CSBM grid (new seeds, budgets, C) | 360 | 312 (86.7%) | 299 (83.1%) | 33/61 (54.1%) | 73.9% | 0.509 |
| Six real graphs, k in {1, 3, 5, 10, 20} | 24 | 19 (79.2%) | 18 (75.0%) | 5/6 (83.3%) | 80.6% | 0.547 |

Note: "always-positive" is a rule that predicts a non-negative gain in every cell. On the independent grid the unsigned reference predictor of Proposition 3 reaches 298/360 (82.8%) overall and 6/61 (9.8%) on the harmful cells (balanced accuracy 53.9%, MCC 0.163); a refit of the line on that grid gives k_0 = 2.75 and slope 6.25 with 314/360. Wilson 95% CI for the boundary sign accuracy is [82.8, 89.8] on the independent grid and [59.5, 90.8] on the six real graphs. The per-cell table is Appendix Table B5.

## 6. Graph ICL versus Hardened Baselines on Seven Graphs

Under the clean protocol (hardened baselines, five seeds) Ephris is the most accurate method on five of the seven graphs at the high budget: 82.39% on Cornell (against 76.52% for the MLP), 88.48% on Texas (against 82.17% for H2GCN), 89.68% on Wisconsin (against 83.17% for the MLP), 91.83% on PubMed (against 88.70% for H2GCN) and 66.24% on Reed98 (against 63.97% for GraphSAGE). On Cora and Citeseer it is statistically tied with the strongest baseline (88.72% against 88.92% for GPRGNN; 77.02% against 76.79% for GraphSAGE). The picture reverses at the low budget on the multi-class citation graphs, where APPNP leads: Cora 56.27% against 73.15%, Citeseer 46.84% against 56.04%, PubMed 58.00% against 71.09%. Its clean ECE is the lowest of all methods on three of the five core graphs (0.028 on Cora, 0.086 on Wisconsin, 0.100 on Cornell; on Texas GraphSAGE reaches 0.084 against 0.088, and on Reed98 GCN and LP reach 0.045 and 0.042 against 0.050). GILT, the second backbone, is weaker throughout: 78.08% on Cora at the high budget (69.18% at the low budget), 35.65%, 51.09% and 41.90% on the three WebKB graphs, and 49.56% on Reed98. The full tables are Appendix Tables B6 to B8.

The clean ranking already contains the seed of the shift result: graph ICL is strong when the context is large and the graph is homophilous, and it loses to simple propagation when the context is tiny on a multi-class graph. The next section asks what happens when the graph itself changes at test time.

## 7. Structural Shift and the L1 Artifact

### 7.1 Design and the L1 result

The shift suite applies sixteen perturbations in six families to four graphs (Cora, Cornell, Texas, Wisconsin) with three seeds: 64 shifted cells. Ephris and LP come from the original shift run; the supervised baselines are the hardened ones of Section 3.2, with hyperparameters selected by cross-validation on the clean graph and not re-tuned per shift. The full per-family tables are in Appendix Tables B9 and B10.

Under the official L1 inputs Ephris attains the best or tied accuracy in 48 of 64 shifted cells (46 strictly best, 2 ties), with a paired margin of +1.79 pp over the best hardened baseline (n = 192 pairs, 95% CI [+0.60, +2.94], 124 wins, 55 losses, p = 3 x 10^-6). Its mean accuracy over the 64 cells is 79.58%, against 73.40% for H2GCN, 71.36% for GraphSAGE, 68.64% for the MLP, 68.28% for GPRGNN, 55.97% for APPNP and 47.34% for LP, and its ECE is lower by 0.0351 (p < 10^-4). Under the earlier fixed-protocol baselines the count was 53 of 64 with a margin of +5.35 pp, so hardening the baselines removes more than half of the apparent advantage. The family decomposition (Table 3, columns "L1") shows where the remaining margin sits: +2.80 pp on homophily cells, +6.06 pp under feature noise, +2.64 pp under the query prior, +6.42 pp under context imbalance, +4.38 pp on degree strata, and -3.95 pp on the budget family, which is the main failure mode.

### 7.2 The L1 artifact: an L2 rerun of the full suite

The feature-noise gap has an uncomfortable explanation. The official protocol row-normalizes features to unit L1 norm; when isotropic Gaussian noise is added, the row norm grows with the noise variance, so dividing by the L1 norm shrinks the signal along with the noise and amplifies the relative noise level. Ephris, which receives raw features, is unaffected. A first control on the noise family showed that under L2 normalization GCN loses only 2.14 pp at 2 dB instead of 18.88 pp, GraphSAGE 4.87 pp instead of 13.63 pp, and the MLP 6.78 pp instead of 26.11 pp (Appendix Table B11).

The natural question is whether the artifact is confined to the noise family. We therefore reran the whole 64-cell suite for the seven feature-based baselines (GCN, GAT, GraphSAGE, APPNP, GPRGNN, H2GCN, MLP) with row-L2-normalized inputs, re-selecting hyperparameters by three-fold cross-validation on the clean graph under L2 inputs with the same protocol (84 tuning records, 1,428 shifted records, no errors). Every baseline gains: GraphSAGE +3.08 pp (95% CI [+2.32, +3.85]), APPNP +2.75 ([+1.30, +4.26]), GPRGNN +3.41 ([+2.50, +4.33]), H2GCN +2.20 ([+1.26, +3.12]) and the MLP +4.78 ([+3.57, +6.12]); GCN reaches 59.61% against 58.30% for its fixed-protocol L1 row (no hardened L1 run of GCN exists under shift, so this pair is not symmetric; every other baseline is compared under the same hardened protocol on both sides). The gap to the best baseline therefore collapses: from +2.34 pp to +0.11 pp by cell mean (median +1.07 pp), from 48 to 41 of 64 cells where Ephris is best or tied, and from +1.79 pp to -0.78 pp paired (95% CI [-1.89, +0.25], 95 wins, 80 losses, p = 0.27). The family decomposition (Table 3, Fig. 2) is informative. The noise-family gap falls from +6.06 to +2.10 pp, but the mean over the 48 non-noise cells falls from +1.10 to -0.55 pp, the homophily gap from +2.80 to +1.64 pp, the query-prior gap from +2.64 to +1.73 pp, and the budget gap widens from -3.95 to -6.57 pp; only context imbalance (+4.90 pp) and degree (+3.25 pp) remain clearly in Ephris's favour. In other words, the L1 protocol accounts not only for the apparent noise robustness of graph ICL but for most of its overall margin over tuned GNNs on this suite.

![](outputs/figures/fig12_v5_l1l2.png)

**Fig. 2.** The L1 artifact. Left: Ephris minus the best baseline by shift family under L1 and L2 inputs (64 shifted cells). Right: L2 minus L1 accuracy of each baseline on the same cells, with 95% CI.

### 7.3 Calibration

Under L1 inputs Ephris has lower ECE than every hardened baseline over the 64 cells (0.0970 against 0.1303 for H2GCN, 0.1338 for GraphSAGE, 0.1486 for GPRGNN, 0.1533 for the MLP, 0.1774 for LP and 0.1872 for APPNP), and the paired ECE reduction is 0.033 to 0.090 (all p < 10^-4). The per-family gaps show where calibration fails: degree top-25 (+0.076), budget k = 1 (+0.099) and budget k = 3 (+0.073); feature noise and homophily change ECE by at most 0.012 for Ephris. Under L2 inputs the mean ECE over the 64 cells is 0.0970 for Ephris against 0.1054 for the MLP, 0.1133 for GraphSAGE, 0.1389 for H2GCN, 0.1538 for GPRGNN, 0.2014 for APPNP and 0.2232 for GCN, but the ECE gap vanishes in the paired comparison (-0.0001, p = 0.96), and the best L2 baseline has lower ECE than Ephris in the homophily (0.0731 against 0.0761), query-prior (0.0729 against 0.0777) and degree (0.1076 against 0.1347) families. Graph ICL is therefore well calibrated on average, but its confidence is not reliable when the query set is degree-biased or the context is minimal, and the calibration advantage over tuned baselines is partly an L1 effect as well.

### 7.4 What the stress test establishes

Graph ICL is not fragile under structural shift in general, but its advantage over tuned GNNs is smaller than the L1 protocol suggests. Under L1 inputs it is best or tied in 48 of 64 shifted cells; under L2 inputs the margin is +0.11 pp by cell mean (41 of 64; paired -0.78 pp), with a clear edge only on context imbalance and degree shift and a clear deficit on small budgets. Its degradation under shift is predictable from the discriminant and the context size: it fails when the context is too small to estimate class-conditional structure on a multi-class graph (the budget family), when the context class ratio reverses the query prior on a binary graph (Reed98 with a 20:1 ratio), and for calibration when queries are high-degree or the context is minimal. That boundary is the target for the training-free corrections studied next.

**Table 3.** Ephris against the best baseline by shift family under L1 and L2 inputs (64 shifted cells, 3 seeds).

| family | n | Ephris | best L1 | gap L1 (pp) | best L2 | gap L2 (pp) | Ephris ECE | best L1 ECE | best L2 ECE |
|---|---|---|---|---|---|---|---|---|---|
| homophily | 16 | 85.93 | 83.12 | +2.80 | 84.29 | +1.64 | 0.0761 | 0.1103 | 0.0731 |
| feature noise | 16 | 85.63 | 79.57 | +6.06 | 83.53 | +2.10 | 0.0759 | 0.1320 | 0.0939 |
| query prior | 4 | 89.74 | 87.09 | +2.64 | 88.01 | +1.73 | 0.0777 | 0.0958 | 0.0729 |
| context imbalance | 4 | 81.79 | 75.36 | +6.42 | 76.89 | +4.90 | 0.0759 | 0.0941 | 0.1449 |
| degree | 8 | 89.41 | 85.03 | +4.38 | 86.15 | +3.25 | 0.1347 | 0.1646 | 0.1076 |
| budget | 16 | 59.18 | 63.13 | -3.95 | 65.75 | -6.57 | 0.1301 | 0.1773 | 0.1209 |
| all 64 (cell mean) | 64 | 79.58 | 77.24 | +2.34 | 79.47 | +0.11 | 0.0970 | 0.1303 | 0.1054 |

Note: best L1 is the best hardened baseline per cell under the official L1 inputs (Ephris and LP unchanged); best L2 is the best baseline under row-L2-normalized inputs (seven feature-based baselines with hyperparameters re-selected under L2, 1,428 records). Paired over 192 (cell, seed) records, Ephris - best baseline is +1.79 pp under L1 and -0.78 pp under L2 (Table B12). Per-method averages and the full per-family details are Appendix Tables B9 and B12.

## 8. Training-Free Corrections: From a Grid Rule to a Principled Rule

### 8.1 From a grid rule to a plug-in rule

Before Proposition 6, the fusion weight was a hyperparameter. A hand-set trigger (2 <= k_hat <= 5, at least three classes, feature homophily h_feat >= 1.5) decided whether to fuse, and a five-point grid {0, 0.25, 0.5, 0.75, 1} decided how much. The cross-validated grid rule F2R-CV selects the grid weight by three-fold out-of-fold accuracy and gains +10.06 pp over Ephris on the six triggered budget cells (17 wins, 1 loss, p = 2.3 x 10^-5) without raising ECE (0.0951 to 0.0905). Three simpler fixes fail: always-on LP fusion loses 0.45 pp and raises ECE by 0.0251; temperature scaling restores about 70% of the calibration cost of a held-out context (dECE -0.0105) but cannot recover accuracy and does not transfer to the fused posterior; and context selection by personalized PageRank loses 2.17 pp. The grid rule works, but it carries three thresholds, a grid, and a trigger region that was identified on the same budget cells.

### 8.2 The plug-in rule on six graphs

Proposition 6 replaces the grid by a single scalar. Table 4 reports the comparison on the six graphs of the fusion suite (k in {3, 5}, five seeds on the three citation graphs and three seeds on WebKB). On the 18 citation design cells the plug-in rule averages 58.60% against 49.90% for Ephris (+8.70 pp, 95% CI [+5.23, +12.72], 16 wins, 0 losses, p = 4.4 x 10^-4), the grid rule 59.70% (+9.80 pp), the guarded variant 57.46% and the NLL variant 49.09%. On the 12 held-out cells (seeds 2 and 3, not used to fix the rule) the plug-in rule averages 56.69% against 48.88% (+7.82 pp, 95% CI [+4.83, +10.94], 12 wins, 0 losses) and is 1.43 pp ahead of the grid rule. The two weights agree closely: Spearman(lambda_cv, lambda_hat*) = 0.865 over all 48 cells. Calibration improves with accuracy on the citation cells (ECE 0.0961 for Ephris, 0.0825 for the plug-in rule on the design seeds and 0.0735 on the held-out seeds). On the 18 WebKB cells, where the hand-set trigger never fires, the plug-in rule loses only 0.40 pp (1 win, 2 losses, p = 0.29) against 1.97 pp for the trigger-free grid rule, because the sign condition makes it abstain in 12 of 18 cells: the mean lambda_hat* is -0.07 at Cornell k = 3, -0.09 at Texas k = 5, and -0.23 and -0.18 at Wisconsin k = 3 and k = 5. The out-of-fold guard reduces the WebKB false positives to 1 of 18 cells and -0.07 pp, at a cost of 1.1 pp on the design seeds and 1.3 pp on the held-out seeds; we report the plain rule as the method and the guarded version as a conservative variant. Across all 48 cells the plug-in rule averages 57.19% against 52.12% for Ephris and 56.65% for the grid rule. Fig. 3 shows the weight agreement and the citation accuracy.

![](outputs/figures/fig9_v3_fusion.png)

**Fig. 3.** Plug-in fusion versus the grid rule. Left: closed-form weight lambda_hat* (Brier) against the grid weight lambda_cv selected by F2R-CV for all 48 budget cells, with the diagonal dashed (Spearman 0.865). Right: accuracy on the six citation-graph budget cells (Cora, Citeseer, PubMed at k = 3 and k = 5) for Ephris, F2R-CV and the plug-in rule.

**Table 4.** Plug-in fusion against the grid rule and the NLL variant (six graphs, k in {3, 5}).

| split | cells | Ephris | grid | plug-in | guard | NLL | plug-in - Ephris (pp) | wins/losses | p | ECE Ephris / plug-in |
|---|---|---|---|---|---|---|---|---|---|---|
| citation, design seeds | 18 | 49.90 | 59.70 | 58.60 | 57.46 | 49.09 | +8.70 | 16/0 | 4.4 x 10^-4 | 0.0961 / 0.0825 |
| citation, held-out seeds | 12 | 48.88 | 55.27 | 56.69 | 55.39 | 46.41 | +7.82 | 12/0 | 4.9 x 10^-4 | 0.0961 / 0.0735 |
| WebKB (trigger never fires) | 18 | 56.50 | 54.53 | 56.10 | 56.42 | 35.84 | -0.40 | 1/2 | 0.29 | - |
| all six graphs, all seeds | 48 | 52.12 | 56.65 | 57.19 | 56.55 | 43.45 | +5.07 | - | - | - |

Note: grid = F2R-CV weight selection applied to every cell without the hand-set trigger; plug-in = lambda_hat* > 0 with lambda = clip(lambda_hat*, 0, 1); guard = plug-in with the out-of-fold accuracy guard; NLL = convex log-loss minimiser. Paired differences: grid - Ephris +9.80 pp on the design seeds (15/0, p = 6.6 x 10^-4), +6.39 pp on the held-out seeds (9/1, p = 0.0059), -1.97 pp on WebKB (p = 0.17); plug-in - grid -1.10 pp on the design seeds (p = 0.036) and +1.43 pp on the held-out seeds (p = 0.37). Decisions (plug-in / guard / grid): 16/11/15 on the design seeds, 12/8/10 on the held-out seeds, 6/1/6 on WebKB. The per-cell table is Appendix Table B14.

### 8.3 A second backbone and negative results

On GILT the fusion boundary is the same property of the pair of predictors, but the plug-in rule's advantage over the grid rule depends on the strength of the backbone: when the backbone is weak and its out-of-fold posteriors are noisy, the grid rule can be ahead (Appendix Table B18). Two further negative results bound the correction: context selection by personalized PageRank loses 2.17 pp on the shifted cells, and temperature scaling fitted on out-of-fold fusion does not transfer to the deployed full-context fusion.

### 8.4 The boundaries of the rule

Three scope results mark where the scalar rule stops working (Table 5). First, a context-size floor: on Reed98 (C = 2, k in {3, 5}), the out-of-fold context has only 6 or 10 nodes, the closed-form weight leaves the convex range in four of six cells (lambda_hat* = 1.17, 1.80, 2.36, 2.99) and is clipped to 1, so the rule reduces to label propagation and the mean gain vanishes (-0.37 pp, ECE 0.1563 to 0.1234). The failure boundary is the size of the out-of-fold context rather than the graph: lambda_hat* is a ratio of two sample covariances with O(1/n_oof) noise. Even at n_oof >= 9 the rule is not risk-free: on the six graphs of Table 4 the smallest out-of-fold context is 9 and single-cell losses of up to 6.47 pp occur, which the guard removes. Second, per-query weights: the Brier-optimal weight of a single query varies across queries (47% of the out-of-fold nodes have lambda_i = 0, 36% have lambda_i = 1) and an oracle using query labels gains +11.9 pp over the global rule (95% CI [+10.37, +13.65], 48 wins, 0 losses), but a label-free mapping from query-time observables fitted on the 9 to 35 out-of-fold nodes of a cell does not realise this headroom (ridge -1.88 pp, p = 0.08; three-bin rule -0.41 pp, p = 0.87; pooled over 48 cells), and neither improves ECE (0.1072 for the global rule, 0.1153 and 0.1095). Third, scale: on Coauthor-CS (18,333 nodes, 15 classes, eight-column ECOC, n_oof 45 and 75) the plug-in rule averages 84.51% against 84.31% for Ephris (+0.20 pp, 95% CI [0.00, +0.57], 3 wins, 0 losses, p = 0.25), abstains in three of six cells (lambda_hat* between -0.19 and 0.22), never exceeds 1, and does not improve ECE (0.1941 to 0.2077). Finally, abstaining from fusion is not the same as abstaining from the graph: removing edges altogether costs accuracy on WebKB (-2.13 pp, 6 of 18 cells), Cora (-11.9 pp, 0 of 10) and Citeseer (-6.7 pp, 0 of 10), and helps only on PubMed (+0.62 pp, 7 of 10), where the no-edge control still remains 9.0 pp below label propagation.

**Table 5.** Boundaries of the plug-in rule.

| setting | cells | result |
|---|---|---|
| Reed98 (C = 2, n_oof 6 or 10) | 6 | lambda_hat* > 1 in 4 of 6 cells, clipped to 1; plug-in 50.41 against 50.78 for Ephris (-0.37 pp, 95% CI [-5.14, +4.24], 4 wins, 2 losses); ECE 0.1563 to 0.1234 |
| per-query weights, six graphs | 48 | oracle +11.9 pp over the global rule (48 wins, 0 losses); label-free ridge -1.88 pp (p = 0.08), bin rule -0.41 pp (p = 0.87); ECE 0.1072 (global) against 0.1153 / 0.1095 |
| Coauthor-CS (15 classes, n_oof 45 or 75) | 6 | plug-in 84.51 against 84.31 for Ephris (+0.20 pp, 95% CI [0.00, +0.57], 3 wins, 0 losses); lambda_hat* in [-0.19, 0.22], abstains in 3 of 6 cells; ECE 0.1941 to 0.2077 |
| no-edge control instead of fusion | 4 graphs | WebKB -2.13 pp (6 of 18), Cora -11.9 pp (0 of 10), Citeseer -6.7 pp (0 of 10), PubMed +0.62 pp (7 of 10) |

Note: details of the three scope results are Appendix Tables B15 to B17; the no-edge control is reported in Section 8.4.

## 9. Discussion and Limitations

### 9.1 What the theory adds

Three statements follow from the theory. First, the failure of the finite-context reference at low k is not a variance error but a sign error: the effective neighbor weight of a prior-locked predictor is anti-aligned with the optimum until the context is large enough, and it is corrected later for alpha < 0 than for alpha > 0. Second, the harm region is explicit and falsifiable: alpha < 0 with k below the boundary, with the boundary itself fixed in functional form by Proposition 5 and in level by two constants fitted once. Third, the same boundary is where a training-free correction has the most to recover and where it must abstain rather than fuse. The boundary is semi-empirical rather than first-principles: the functional form is derived, the two constants are fitted, and the out-of-sample evidence (86.7% against 83.1% for always predicting a gain, with harmful-cell MCC 0.509; 79.2% against 75.0% on six real graphs) is what separates it from a post-hoc line.

### 9.2 Implications for evaluation

Four methodological lessons follow. First, feature normalization must be controlled when comparing graph ICL with GNNs, not only under feature noise: the L1 protocol makes GNNs look far more fragile than they are, and on the full 64-cell suite it accounts for most of the margin (the paired advantage falls from +1.79 pp under L1 to -0.78 pp when the baselines receive L2 inputs). Second, fixes that hold out context labels must be compared with a matched control that receives the same reduced context, otherwise the cost of the holdout is attributed to the fix. Third, baseline strength matters: hardening the baselines with cross-validated hyperparameters and two heterophily-specific GNNs cut the mean shift margin from +5.35 pp to +1.79 pp and the number of best cells from 53/64 to 48/64, and retraining the same baselines with L2-normalized inputs removes the remaining margin; the honest statement is parity with tuned GNNs on this suite, with clear edges on context imbalance and degree shift and a deficit on small budgets. Fourth, a rule with a trigger region must be evaluated outside that region: on WebKB the trigger never fires, yet the trigger-free grid rule still changes 6 of 18 cells and loses 1.97 pp, whereas the plug-in rule loses only 0.40 pp because its sign condition abstains by itself.

### 9.3 Limitations

(i) The study uses two backbones; the only backbone that is competitive throughout is Ephris, while GILT is weaker, reproduces the published numbers only partly, and collapses on WebKB. (ii) The shift operators are synthetic perturbations (rewiring, Gaussian noise, resampling); they allow controlled attribution but do not capture all forms of real-world drift. (iii) The signed boundary is semi-empirical: the constants k_0 = 3.75 and slope 3.25 are fitted on the CSBM grid, a refit changes the slope (k_0 = 2.75, slope 6.25) while the level is stable, the condition alpha^2 <= tau^2 of Proposition 5 excludes cells such as C = 2, h = 0.1 that only the fitted line covers, alpha itself needs labels, and on real graphs the harm is small (at most 1.9 pp against seed SD of 1.8 to 8.8 pp). (iv) The plug-in rule of Proposition 6 is a small-sample estimate with a context-size floor: on Reed98 (6 to 10 out-of-fold nodes) lambda_hat* exceeds 1 in 4 of 6 cells and the mean gain is -0.37 pp; on Coauthor-CS (15 classes, one run per cell) the rule is safe but gains only +0.20 pp and does not improve ECE. (v) The per-query extension is closed-form only with query labels: the oracle headroom of +11.9 pp is not realised by a label-free mapping fitted on 9 to 35 out-of-fold nodes. (vi) The evidence base is narrow in several respects: the baselines are trained from scratch on the 9 to 21 context nodes; the shift suite covers four graphs, two of which (Cornell, Texas) have 183 nodes and an accuracy granularity of 0.55 pp; the F2R-CV gain of +10.06 pp rests on six triggered cells (18 records); and the paired tests are reported without family-wise correction.

## 10. Conclusion

We studied graph in-context learning through a finite-context theory of structure. The neighbor-mean signal is alpha = (C h - 1)/(C - 1) times the class mean, and a sign-adaptive classifier gains from structure that increases monotonically with |alpha|; with finite context the prototype-estimation variance V(k) turns this into a reference with no free parameter. A prior-locked positive propagator loses whenever alpha < 0 and alpha^2 <= tau^2, and its effective weight stays anti-aligned until the context exceeds k* = k_0 ln(1 + b_0/|b*|). On the CSBM grid this boundary is well approximated by the semi-empirical line k* = 3.75 - 3.25 alpha, which reproduces the sign in 173 of 200 cells in sample and, out of sample, predicts 312 of 360 signs on an independent grid (86.7% against 83.1% for always predicting a gain, with harmful-cell MCC 0.509) and 19 of 24 signs on six real graphs (79.2% against 75.0%).

Proposition 6 turns the fusion problem into a single cross-fitted scalar: the Brier-optimal weight lambda* decides both whether and how much to fuse, removes three hand-set thresholds and a five-point grid, gains +8.70 pp over the backbone on the design seeds and +7.82 pp on held-out seeds, matches the cross-validated grid rule within 1.4 pp, and abstains by itself on 12 of 18 out-of-trigger cells. Its limits are explicit: a context-size floor, an unrealised per-query oracle gap, and a safe but marginal large-graph behaviour.

On the stress test, graph ICL is not fragile under structural shift, but its margin over tuned GNNs is smaller than the official protocol suggests: under L1 inputs it is best or tied in 48 of 64 shifted cells (+1.79 pp paired), and when the baselines are retrained with L2-normalized inputs the margin falls to +0.11 pp by cell mean (41 of 64, paired -0.78 pp) and the ECE gap vanishes. Most of the apparent robustness of graph ICL in prior protocols is therefore an artifact of input normalization. The boundary we describe is semi-empirical and the evidence base is narrow, but the questions it asks, when structure hurts, where the harm region lies, and when a training-free correction should abstain, are the ones that determine whether graph in-context learning is a robust default or a protocol artifact.

## Declarations

**Data and code availability.** All datasets are public benchmarks. The code, the shift operators, the fusion rule and every result file reported in this paper are available in the accompanying repository (graph-icl-shift), and all tables and figures can be regenerated from the recorded JSON files.

**Competing interests.** The author declares no competing interests.

**Funding.** This research received no specific grant from any funding agency in the public, commercial or not-for-profit sectors.

**Author contributions.** Fengrui Dong is the sole author: conceptualization, methodology, theory, software, experiments, formal analysis, writing, and revision.

**Declaration of generative AI and AI-assisted technologies.** During the preparation of this work the author used generative AI tools for code debugging and language editing. The author reviewed and edited all content, verified every experiment and number against the recorded result files, and takes full responsibility for the content of the publication.

## References

[1] Lee, D., Lee, J., Jeong, M., Shin, K., Yoo, J. Message Passing Does More with Less for In-Context Learning on Graphs (Ephris). arXiv:2609.37057, 2026.

[2] Ma, W., Wang, Y., Wang, X., Zou, L., Zhang, M. GILT: An LLM-Free, Tuning-Free Graph Foundational Model for In-Context Learning. arXiv:2510.04567, 2025.

[3] Lee, D., Yoo, J. Node4All: Learning Node Representation Beyond Datasets. arXiv:2607.17272, KDD 2026.

[4] Choi, J., Kim, J., Kang, W., Park, N. Learning Posterior Predictive Distributions for Node Classification from Synthetic Graph Priors (NodePFN). arXiv:2604.19028, ICLR 2026.

[5] Sato, R. Training Graph Foundation Models on The Web Graph (Acacia). arXiv:2609.30894, 2026.

[6] Hu, C., Liao, T., Lan, G., Zhang, X., Li, J., Cui, P., Zhang, Z. Surprisingly Simple and Effective Multi-Domain Graph Foundation Model through Graph-to-Table Alignment (GTAlign). arXiv:2607.11374, 2026.

[7] Lee, J., Lee, D., Jeong, M., Yoo, J. NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era. arXiv:2609.39673, 2026.

[8] Deshpande, Y., Sen, S., Montanari, A., Mossel, E. Contextual Stochastic Block Models. NeurIPS, 2018.

[9] Chien, E., Peng, W.-C., Li, P., Milenkovic, O. Adaptive Universal Generalized PageRank Graph Neural Network. ICLR, 2021.

[10] Zhu, J., Yan, Y., Zhao, L., He, M., Li, L., Cui, B. Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs. NeurIPS, 2020.

[11] Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., et al. Language Models are Few-Shot Learners. NeurIPS, 2020.

[12] Garg, S., Tsipras, D., Liang, P., Valiant, G. What Can Transformers Learn In-Context? A Case Study of Simple Function Classes. NeurIPS, 2022.

[13] Akyürek, E., Schuurmans, D., Andreas, J., Ma, T., Zhou, D. What Learning Algorithm Is In-Context Learning? Investigations with Linear Models. ICLR, 2023.

[14] von Oswald, J., Niklasson, E., Randazzo, E., Sacramento, J., Mordvintsev, A., Zhmoginov, A., Vladymyrov, M. Transformers Learn In-Context by Gradient Descent. ICML, 2023.

[15] Müller, S., Hollmann, N., Arango, S. P., Grabocka, J., Hutter, F. Transformers Can Do Bayesian Inference. ICLR, 2022.

[16] Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Gao, H. P., Hutter, F. Accurate Predictions on Small Data with a Tabular Foundation Model. Nature, 2025.

[17] Liu, Z., Yu, X., Fang, Y., Zhang, X. GraphPrompt: Unifying Pre-Training and Downstream Tasks for Graph Neural Networks. WWW, 2023.

[18] Sun, X., Cheng, H., Li, J., Liu, B., Guan, J. All in One: Multi-Task Prompting for Graph Neural Networks. KDD, 2023.

[19] Huang, Q., Ren, H., Chen, P., Kržmanc, G., Zeng, D., Liang, P., Leskovec, J. PRODIGY: Enabling In-Context Learning over Graphs. NeurIPS (Spotlight), 2023.

[20] Zhao, J., Zhu, Z., Galkin, M., Mostafa, H., Bronstein, M., Tang, J. GraphAny: A Foundation Model for Node Classification on Any Graph (Fully-Inductive Node Classification on Arbitrary Graphs). ICLR, 2025; arXiv:2405.20445.

[21] Tang, J., Yang, Y., Wei, W., Shi, L., Su, L., Cheng, S., Yin, D., Huang, C. GraphGPT: Graph Instruction Tuning for Large Language Models. SIGIR, 2024.

[22] Baranwal, A., Fountoulakis, K., Jagannath, A. Graph Convolution for Semi-Supervised Classification: Improved Linear Separability and Out-of-Distribution Generalization. ICML, 2021.

[23] Baranwal, A., Fountoulakis, K., Jagannath, A. Effects of Graph Convolutions in Deep Networks. NeurIPS, 2022.

[24] Oono, K., Suzuki, T. Graph Neural Networks Exponentially Lose Expressive Power for Node Classification. ICLR, 2020.

[25] Cai, C., Wang, Y. A Note on Over-Smoothing for Graph Neural Networks. arXiv:2006.13318, 2020.

[26] Abu-El-Haija, S., Perozzi, B., Kapoor, A., Alipourfard, N., Liao, K., Harutyunyan, H., Steeg, G. V., Galstyan, A. MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing. ICML, 2019.

[27] Pei, H., Wei, B., Chang, K. C.-C., Lei, Y., Yang, B. Geom-GCN: Geometric Graph Convolutional Networks. ICLR, 2020.

[28] Luan, S., Hua, C., Lu, Q., Zhu, J., Zhao, M., Zhang, S., Chang, X.-W., Precup, D. Revisiting Heterophily for Graph Neural Networks. NeurIPS, 2022.

[29] Suresh, S., Li, V., Hao, Z., Wu, L. Understanding and Exploiting the Role of Homophily in Graph Representation Learning: An Analysis Using the Stochastic Block Model. KDD, 2021.

[30] Platonov, O., Kuznedelev, D., Diskin, M., Babenko, A., Prokhorenkova, L. A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress? ICLR, 2023.

[31] Lim, D., Hohne, F., Li, X., Huang, S. L., Gupta, V., Bhalerao, O., Lim, S.-N. Large Scale Learning on Non-Homophilous Graphs: New Benchmarks and Strong Simple Methods. NeurIPS, 2021.

[32] Ma, Y., Liu, X., Shah, N., Tang, J. Is Homophily a Necessity for Graph Neural Networks? ICLR, 2022.

[33] Zhu, X., Ghahramani, Z. Learning from Labeled and Unlabeled Data with Label Propagation. Technical Report CMU-CALD-02-107, Carnegie Mellon University, 2002.

[34] Zhou, D., Bousquet, O., Lal, T., Weston, J., Schölkopf, B. Learning with Local and Global Consistency. NeurIPS, 2004.

[35] Bengio, Y., Delalleau, O., Le Roux, N. Label Propagation and Quadratic Criterion. Semi-Supervised Learning, MIT Press, 2006.

[36] Wang, H., Leskovec, J. Unifying Graph Convolutional Neural Networks and Label Propagation. arXiv:2002.06755, 2020.

[37] Huang, Q., He, H., Singh, A., Lim, S.-N., Benson, A. R. Combining Label Propagation and Simple Models Out-Performs Graph Neural Networks. ICLR, 2021.

[38] Arjovsky, M., Bottou, L., Gulrajani, I., Lopez-Paz, D. Invariant Risk Minimization. arXiv:1907.02893, 2019.

[39] Wu, Q., Zhao, H., Long, B., Jiang, J. Handling Distribution Shifts on Graphs: An Invariance Perspective. ICLR, 2022.

[40] Zhu, Q., Ponomareva, N., Han, J., Perozzi, B. Shift-Robust GNNs: Overcoming the Limitations of Localized Graph Training Data. NeurIPS, 2021.

[41] Li, H., Wang, X., Zhang, Z., Zhu, W. OOD-GNN: Out-of-Distribution Generalized Graph Neural Network. IEEE TKDE, 2022.

[42] Gui, S., Li, X., Wang, L., Ji, S. GOOD-D: On Unsupervised Graph Out-of-Distribution Detection. WSDM, 2023.

[43] Wang, D., Shelhamer, E., Liu, S., Olshausen, B., Darrell, T. Tent: Fully Test-Time Adaptation by Entropy Minimization. ICLR, 2021.

[44] Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., Hardt, M. Test-Time Training with Self-Supervision for Generalization under Distribution Shifts. ICML, 2020.

[45] Naeini, M. P., Cooper, G. F., Hauskrecht, M. Obtaining Well Calibrated Probabilities Using Bayesian Binning. AAAI, 2015.

[46] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML, 2017.

[47] Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., Snoek, J. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift. NeurIPS, 2019.

[48] Minderer, M., Djolonga, J., Romijnders, R., Hubis, F., Zhai, X., Houlsby, N., Tran, D., Lucic, M. Revisiting the Calibration of Modern Neural Networks. NeurIPS, 2021.

[49] Thulasidasan, S., Chennupati, G., Bilmes, J. A., Bhattacharya, T., Michalak, S. On Mixup Training: Improved Calibration and Predictive Uncertainty under Distributional Shift. NeurIPS, 2019.

[50] Mukhoti, J., Kulharia, V., Sanyal, A., Golodetz, S., Torr, P. H. S., Dokania, P. K. Calibrating Deep Neural Networks Using Focal Loss. NeurIPS, 2020.

[51] Angelopoulos, A. N., Bates, S. Conformal Prediction: A Gentle Introduction. Foundations and Trends in Machine Learning, 2023.

[52] Zargarbashi, S. H., Antonelli, S., Bojchevski, A. Conformal Prediction Sets for Graph Neural Networks. ICML, 2023.

[53] Shchur, O., Mumme, M., Bojchevski, A., Günnemann, S. Pitfalls of Graph Neural Network Evaluation. arXiv:1811.05868, 2018.

[54] Errica, F., Podda, M., Bacciu, D., Micheli, A. A Fair Comparison of Graph Neural Networks for Graph Classification. ICLR, 2020.

[55] Yang, Z., Cohen, W. W., Salakhutdinov, R. Revisiting Semi-Supervised Learning with Graph Embeddings. ICML, 2016.

[56] Craven, M., DiPasquale, D., Freitag, D., McCallum, A., Mitchell, T., Nigam, K., Slattery, S. Learning to Extract Symbolic Knowledge from the World Wide Web. AAAI, 1998.

[57] Hu, W., Fey, M., Zitnik, M., Dong, Y., Ren, H., Liu, B., Catasta, M., Leskovec, J. Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS, 2020.

[58] Giles, C. L., Bollacker, K. D., Lawrence, S. CiteSeer: An Automatic Citation Indexing System. ACM DL, 1998.

[59] Sen, P., Namata, G., Bilgic, M., Getoor, L., Galligher, B., Eliassi-Rad, T. Collective Classification in Network Data. AI Magazine, 29(3), 2008.

[60] Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.

[61] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. Graph Attention Networks. ICLR, 2018.

[62] Hamilton, W. L., Ying, R., Leskovec, J. Inductive Representation Learning on Large Graphs. NeurIPS, 2017.

[63] Klicpera, J., Bojchevski, A., Günnemann, S. Predict Then Propagate: Graph Neural Networks Meet Personalized PageRank. ICLR, 2019.

[64] Fey, M., Lenssen, J. E. Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop, 2019.

---

## Appendix A. Proofs and numerical check

**Proof of Proposition 1.** For a node of class c, each neighbor is same-class with probability h and otherwise uniform over the other C - 1 classes. With zero-mean class means, E[x_bar_i | c] = h mu_c + (1 - h)(-mu_c)/(C - 1) = ((C h - 1)/(C - 1)) mu_c = alpha mu_c. The statements about h = 1/C and h < 1/C follow immediately.

**Proof of Proposition 2.** (1) The log-likelihood of class c given (x, x_bar^0) is, up to a class-independent constant, &lt;x, mu_c&gt; + (alpha/tau^2) &lt;x_bar^0, mu_c&gt; - (1 + alpha^2)||mu_c||^2/2, so the pair enters the likelihood only through the sufficient statistic T = x + (alpha/tau^2) x_bar^0. Given c, T ~ N(s mu_c, s I_d) with s = 1 + alpha^2/tau^2; dividing by s gives an observation with mean mu_c and noise variance 1/s, i.e. signal-to-noise ratio r(alpha) = mu sqrt(s). (2) For r_1 < r_2 an observation T_1 ~ N(mu_c, r_1^{-2} I) can be written as (r_1/r_2) T_2 + xi with T_2 ~ N(mu_c, r_2^{-2} I) and xi ~ N(0, (r_1^{-2} - r_2^{-2}) I) independent of T_2, so any rule on T_1 is a rule on T_2 and A_C(r_2) >= A_C(r_1); strictness follows because the Gaussian vector of pairwise scores has full support and the correct-decision event is strictly nested as r grows. (3) r(alpha)^2 = mu^2 (1 + alpha^2/tau^2) is strictly increasing in |alpha|, so A_C(r(alpha)) is strictly increasing in |alpha|; at alpha = 0, r = mu and Delta(0) = 0.

**Proof of Proposition 3.** (1) With x = mu_c + eps and hat mu_c = mu_c + bar eps_c, the bias-corrected score difference expands into five zero-mean terms: &lt;mu_c, bar eps_c - bar eps_{c'}&gt; (variance 2 mu^2/k), &lt;eps, mu_c - mu_{c'}&gt; (variance L^2), &lt;eps, bar eps_c - bar eps_{c'}&gt; (variance 2 d/k), -&lt;mu_c, bar eps_c&gt; + &lt;mu_{c'}, bar eps_{c'}&gt; (variance 2 mu^2/k) and -||bar eps_c||^2/2 + ||bar eps_{c'}||^2/2 (variance d/k^2). The only non-zero covariance is between the first and fourth terms, -mu^2/k; summing gives V(k) = L^2 + 2 mu^2/k + 2 d/k + d/k^2. The mean is &lt;mu_c, mu_c - mu_{c'}&gt; = m_0 because the quadratic bias terms have zero mean, hence m_feat(k) = m_0/sqrt(V(k)). (2) The mean of x_bar_i given c_i = c is alpha_eff mu_c up to a class-independent constant (Proposition 1 with self-loops), and its covariance follows from the independent neighbor draws, giving M = [[1, c], [c, tau^2]]; the optimal linear score in (x, x_bar) is M^{-1}(Delta, alpha_eff Delta), whose standardized mean is the Mahalanobis distance divided by two, m_graph^2(k) = (mu^2/2) v^T M^{-1} v phi(k) with v = (1, alpha_eff)^T. The finite-context attenuation phi(k) is the ratio of the known-mean to the finite-context feature variance, applied to both blocks. Since A_C is strictly increasing in m and m_graph(k) >= m_feat(k), Delta_ref >= 0.

**Proof of Proposition 4.** (1) A_C is strictly increasing in m. (2) As k tends to infinity, V_b tends to 2 gamma_b^2 sigma_b^2 mu^2, so m_b^2 tends to gamma_b^2 mu^2/(2 sigma_b^2) and m_0^2 tends to mu^2/2; the difference of the squares has the sign of gamma_b^2/sigma_b^2 - 1 = [(1 + b alpha)^2 - (1 + b^2 tau^2 + 2 b c)]/sigma_b^2, whose numerator is b [2(alpha - c) + b(alpha^2 - tau^2)]. (3) For b > 0 the bracket is affine in b: if alpha < 0 and alpha^2 <= tau^2 it is at most 2(alpha - c) < 0; if alpha < 0 and alpha^2 > tau^2 it vanishes at b_H = 2(c - alpha)/(alpha^2 - tau^2); if alpha > c it is positive at b = 0 and increasing in b. In each case the sign of G follows from (2).

**Proof of Proposition 5.** By Proposition 4(3a), for alpha < 0 and alpha^2 <= tau^2 the gain is negative for every b > 0 and positive for every b < 0, since the bracket in Proposition 4(2) is negative for 0 < b < b_H and the product b (alpha - c + (b/2)(alpha^2 - tau^2)) is positive for b < 0. Under the interpolation b_k decreases monotonically from b_0 > 0 to b* < 0, so G_k changes sign exactly when b_k crosses zero; solving for k gives the stated boundary. The condition alpha^2 <= tau^2 is not satisfied everywhere: at C = 2, h = 0.1 (alpha = -0.8) the bracket turns positive for b > b_H and the observed gain is +13.8 and +14.8 pp at k = 10 and 20, a cell that Proposition 5 does not cover and that only the empirical line of Remark 4.1 extends to.

**Proof of Proposition 6.** E ||p_lambda - e||^2 = E ||p_E - e||^2 - 2 lambda &lt;e - p_E, p_L - p_E&gt; + lambda^2 ||p_L - p_E||^2 is a convex quadratic in lambda with minimizer lambda* = &lt;e - p_E, p_L - p_E&gt;/||p_L - p_E||^2; clipping to [0, 1] gives the constrained minimizer, and R(lambda*) < R(0) holds exactly when the inner product is positive, i.e. when the two posteriors disagree in the direction of the label.

**Numerical check.** We simulated the plug-in classifier on z_b directly (orthogonal simplex, d = 10, 400 queries per class, 480 cells over C in {2, 3, 5}, s in {0.5, 1.0}, h in {0.1, 0.3, 0.5, 0.7, 0.9}, k in {1, 3, 5, 10} and b in {0.5, 1, 2, 5}). The simulated accuracy matches A_C(m_b(k); 1/2) with mean absolute error 2.6, 1.9 and 1.4 pp at k = 3, 5 and 10, and the sign of the simulated gain matches Proposition 4 in 114/120, 116/120 and 117/120 cells; for alpha < 0 and b > 0 the simulated gain is negative in 90.6% of the 160 cells. At k = 1 the approximation is coarser (MAE 5.2 pp, 104/120).

## Appendix B. Additional tables

## Table B1. Finite-context law: reference prediction vs observed structure gain on the CSBM grid

| k | n | Spearman | MAE (pp) | bias (pp) |
|---|---|---|---|---|
| 1 | 40 | -0.054 | 10.87 | +10.49 |
| 3 | 40 | 0.403 | 9.57 | +4.62 |
| 5 | 40 | 0.536 | 6.08 | -0.37 |
| 10 | 40 | 0.956 | 3.98 | -3.61 |
| 20 | 40 | 0.978 | 3.31 | -3.26 |
| 1-5 (pooled) | 120 | 0.251 | 8.84 | +4.91 |
| 10-20 (pooled) | 80 | 0.966 | 3.64 | -3.43 |

Note: observed gain = accuracy(Ephris) - accuracy(Ephris-noEdge); prediction = Delta_ref(alpha, k) of Proposition 3 with no free parameter; bias = prediction - observation. Grid: C in {2, 3, 5, 7} x h in {0.1, 0.3, 0.5, 0.7, 0.9} x s in {0.5, 1.0} x 3 seeds.

## Table B2. Sign of the structure gain by discriminant sign and context regime (, 200 cells)

| region | n | mean gain (pp) | negative | predicted negative | sign agree |
|---|---|---|---|---|---|
| alpha < 0, k <= 5 | 36 | -2.95 | 61.1% | 0 | 14 |
| alpha < 0, k >= 10 | 24 | +3.97 | 4.2% | 0 | 23 |
| alpha > 0, k <= 5 | 78 | +9.84 | 30.8% | 0 | 54 |
| alpha > 0, k >= 10 | 52 | +17.24 | 0.0% | 0 | 52 |
| alpha = 0 (C = 2, h = 0.5) | 10 | +0.26 | 20.0% | 0 | 8 |

Note: cells are means over three seeds; the reference of Proposition 3 predicts a non-negative gain (exactly zero at alpha = 0) and never a negative one; "sign agree" counts cells where this non-negative prediction matches the observed sign (overall 151/200 = 75.5%; the ten alpha = 0 cells have a zero prediction and agree in the eight cells with a positive observed gain).

## Table B3. Signed boundary and effective-weight inversion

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

Note: top: the boundary k* = k0 - slope * alpha is fitted by maximizing sign agreement; "all cells" is in-sample evaluation, the other rows fit on one subset and test on the complement. Bottom: b_hat inverts the observed Ephris accuracy through the plug-in reference of Proposition 4 (root closest to b*; cells at 100% accuracy have no root and are excluded; the alpha > 0 samples at k = 10 and k = 20 are 7 and 3); the optimum b* is averaged over the cells with a root; sign agree counts cells where b_hat and b* have the same sign.

## Table B4. Independent validation of the signed boundary (seeds 7/8, budgets 2/4/6/8/12/15, C = 2..7)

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

Note: the semi-empirical boundary k* = 3.75 - 3.25 alpha is fitted on the CSBM grid and not refitted; cells are means over two seeds. A refit on the independent grid gives k0 = 2.75, slope 6.25, 314/360. The last block compares the two predictors on the same 360 cells (61 harmful); Wilson 95% CI for the boundary sign accuracy is [82.8, 89.8] and [92.7, 97.8] for |gain| >= 2 pp.

## Table B5. Signed boundary on real graphs (six graphs, k in {1, 3, 5, 10, 20})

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

## Table B6. Clean accuracy (%) on seven graphs, mean ± std over five seeds

| Dataset | Ephris | GCN | GAT | SAGE | APPNP | MLP | GPRGNN | H2GCN | LP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cora | 88.72 ± 0.61 | 87.84 ± 0.64 | 88.19 ± 0.62 | 88.56 ± 0.46 | 88.59 ± 0.51 | 76.06 ± 0.62 | 88.92 ± 0.74 | 87.42 ± 0.25 | 84.74 ± 0.71 |
| citeseer | 77.02 ± 0.17 | 76.47 ± 0.69 | 75.85 ± 0.49 | 76.79 ± 0.49 | 75.99 ± 0.80 | 72.87 ± 0.57 | 75.37 ± 0.77 | 74.66 ± 0.45 | 67.33 ± 0.49 |
| pubmed | 91.83 ± 0.10 | 86.67 ± 0.20 | 85.51 ± 0.14 | 88.26 ± 0.19 | 86.28 ± 0.11 | 86.29 ± 0.23 | 87.87 ± 0.41 | 88.70 ± 0.30 | 83.04 ± 0.31 |
| cornell | 82.39 ± 1.60 | 51.09 ± 3.77 | 47.39 ± 1.47 | 68.70 ± 5.47 | 47.17 ± 3.04 | 76.52 ± 3.04 | 60.00 ± 6.13 | 70.87 ± 3.18 | 38.26 ± 3.60 |
| texas | 88.48 ± 1.90 | 63.26 ± 2.11 | 57.17 ± 4.22 | 76.09 ± 3.70 | 61.52 ± 2.63 | 77.17 ± 2.57 | 74.57 ± 4.59 | 82.17 ± 2.02 | 50.65 ± 2.24 |
| wisconsin | 89.68 ± 1.81 | 58.41 ± 1.56 | 55.40 ± 1.05 | 82.06 ± 2.64 | 60.63 ± 2.68 | 83.17 ± 1.45 | 78.89 ± 3.04 | 79.05 ± 1.19 | 40.16 ± 3.35 |
| reed98 | 66.24 ± 1.03 | 57.97 ± 2.45 | 60.09 ± 1.80 | 63.97 ± 2.30 | 62.73 ± 2.31 | 61.20 ± 1.47 | 60.42 ± 1.17 | 61.71 ± 2.84 | 57.92 ± 0.31 |

## Table B7. Clean accuracy (%) on seven graphs, mean ± std over five seeds

| Dataset | Ephris | GCN | GAT | SAGE | APPNP | MLP | GPRGNN | H2GCN | LP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cora | 56.27 ± 2.27 | 68.30 ± 1.88 | 69.94 ± 4.80 | 62.57 ± 3.86 | 73.15 ± 3.04 | 40.16 ± 1.40 | 72.86 ± 4.25 | 68.28 ± 4.39 | 63.11 ± 1.91 |
| citeseer | 46.84 ± 2.08 | 53.39 ± 5.79 | 55.12 ± 5.21 | 51.27 ± 2.74 | 56.04 ± 5.93 | 26.81 ± 9.92 | 54.71 ± 4.48 | 52.41 ± 4.04 | 37.91 ± 3.81 |
| pubmed | 58.00 ± 1.97 | 66.09 ± 5.09 | 68.29 ± 5.27 | 65.86 ± 4.96 | 71.09 ± 4.67 | 58.64 ± 4.28 | 70.36 ± 5.50 | 67.14 ± 4.96 | 68.06 ± 3.03 |
| cornell | 56.84 ± 5.83 | 42.66 ± 9.51 | 37.59 ± 11.37 | 47.34 ± 5.16 | 42.03 ± 7.64 | 58.99 ± 6.81 | 41.65 ± 12.04 | 50.13 ± 9.69 | 28.61 ± 4.34 |
| texas | 69.26 ± 5.86 | 55.93 ± 5.13 | 51.48 ± 6.68 | 59.38 ± 5.49 | 36.17 ± 10.77 | 67.41 ± 7.51 | 42.35 ± 7.66 | 62.35 ± 6.84 | 21.11 ± 11.02 |
| wisconsin | 62.39 ± 4.79 | 39.73 ± 4.16 | 33.81 ± 3.43 | 45.58 ± 5.68 | 33.81 ± 3.16 | 62.48 ± 5.88 | 34.78 ± 4.29 | 59.12 ± 7.71 | 20.27 ± 2.30 |
| reed98 | 50.90 ± 1.79 | 50.29 ± 2.81 | 50.67 ± 1.51 | 52.42 ± 1.20 | 50.92 ± 2.04 | 52.00 ± 3.95 | 52.65 ± 1.53 | 51.30 ± 1.52 | 51.86 ± 4.26 |

## Table B8. Clean reference on the five core graphs (the fixed-protocol run, seeds 42/0/1), accuracy % / ECE

| Dataset | Ephris | GILT | GCN | SAGE | APPNP | LP | MLP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cora | 88.81 / 0.028 | 77.93 / 0.304 | 87.43 / 0.160 | 88.12 / 0.055 | 88.00 / 0.175 | 84.82 / 0.158 | 75.62 / 0.161 |
| cornell | 82.25 / 0.100 | 34.78 / 0.137 | 52.17 / 0.121 | 69.93 / 0.149 | 48.55 / 0.173 | 37.68 / 0.129 | 75.72 / 0.114 |
| texas | 89.49 / 0.088 | 48.19 / 0.132 | 62.68 / 0.147 | 75.36 / 0.084 | 58.70 / 0.170 | 50.00 / 0.168 | 77.17 / 0.104 |
| wisconsin | 90.74 / 0.086 | 42.06 / 0.104 | 58.47 / 0.117 | 80.16 / 0.110 | 60.58 / 0.173 | 40.48 / 0.169 | 83.60 / 0.131 |
| reed98 | 65.43 / 0.050 | — | 59.12 / 0.045 | 61.66 / 0.094 | 60.97 / 0.066 | 57.97 / 0.042 | 60.89 / 0.083 |

## Table B9. Accuracy by shift family over four graphs (hardened baselines, 3 seeds)

| Shift | Ephris | Best hardened baseline | Gap (pp) | Ephris ECE | Best baseline ECE |
| --- | --- | --- | --- | --- | --- |
| homophily | 85.93 | 83.12 | +2.80 | 0.0761 | 0.1103 |
| feature_noise | 85.63 | 79.57 | +6.06 | 0.0759 | 0.1320 |
| query_prior | 89.74 | 87.09 | +2.64 | 0.0777 | 0.0958 |
| context_imbalance | 81.79 | 75.36 | +6.42 | 0.0759 | 0.0941 |
| degree | 89.41 | 85.03 | +4.38 | 0.1347 | 0.1646 |
| budget | 59.18 | 63.13 | -3.95 | 0.1301 | 0.1773 |

## Table B10. Per-method mean accuracy over the 64 shifted cells (%)

| Method | Acc (%) | ECE | Source |
| --- | --- | --- | --- |
| Ephris | 79.58 | 0.0970 | fixed protocol |
| GCN | 58.30 | 0.1653 | fixed protocol |
| SAGE | 71.36 | 0.1338 | hardened |
| APPNP | 55.97 | 0.1872 | hardened |
| MLP | 68.64 | 0.1533 | hardened |
| GPRGNN | 68.28 | 0.1486 | hardened |
| H2GCN | 73.40 | 0.1303 | hardened |
| LP | 47.34 | 0.1774 | fixed protocol |

## Table B11. Normalization control on Cora: accuracy (%) by input normalization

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

## Table B12. L2-normalized hardened baselines on the 64 shifted cells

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

Note: the L2 rerun the seven feature-based baselines with row-L2-normalized inputs, hyperparameters re-selected by three-fold cross-validation on the clean graph under L2 inputs (84 tuning records), 200 full-batch epochs; 1,428 shifted records, no errors. LP uses labels and edges only and Ephris uses raw features, so neither changes. *GCN L1 is the fixed-protocol row (no hardened L1 run under shift); its L2 row uses the same CV protocol as the other baselines. Top: paired L2 - L1 per method over 192 (cell, seed) records. Bottom: paired over the same 192 records, Ephris - best baseline is +1.79 pp under L1 (95% CI [+0.60, +2.94], 124 wins, 55 losses, p = 3 x 10^-6) and -0.78 pp under L2 (95% CI [-1.89, +0.25], 95 wins, 80 losses, p = 0.27); cell means are +2.34 against +0.11 pp, best or tied in 48 against 41 of 64 cells, and the non-noise mean is +1.10 against -0.55 pp. Under L2 the overall ECE gap vanishes (-0.0001, p = 0.96) and the best L2 baseline has lower ECE than Ephris in the homophily, query-prior and degree families.

## Table B13. Robustness summary over the 64 shifted cells (hardened comparison)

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

Note: GCN uses the fixed-protocol baseline run; SAGE, APPNP, MLP, GPRGNN, H2GCN use the hardened run; Ephris and LP are shared.

## Table B14. Plug-in Brier-optimal fusion vs the grid rule: accuracy (%), decisions, and weight agreement

| group | n cells | Ephris | grid (trigger-free) | plug-in | plug-in + guard | mixture NLL | decisions plug / guard / grid | Spearman(lambda_cv, lambda_hat*) |
|---|---|---|---|---|---|---|---|---|
| citation, design seeds 42/0/1 | 18 | 49.90 | 59.70 | 58.60 | 57.46 | 49.09 | 16 / 11 / 15 | 0.859 |
| citation, held-out seeds 2/3 | 12 | 48.88 | 55.27 | 56.69 | 55.39 | 46.41 | 12 / 8 / 10 | 0.864 |
| WebKB (trigger never fires) | 18 | 56.50 | 54.53 | 56.10 | 56.42 | 35.84 | 6 / 1 / 6 | 0.565 |
| all six graphs, all seeds | 48 | 52.12 | 56.65 | 57.19 | 56.55 | 43.45 | 34 / 20 / 31 | 0.865 |

Note: grid = F2R-CV weight selection applied to every cell without the hand-set trigger; plug-in = lambda_hat* > 0 with lambda = clip(lambda_hat*, 0, 1); guard = plug-in with the out-of-fold accuracy guard described in Section 8.2; mixture NLL = convex log-loss minimiser. Paired differences against Ephris on the citation design seeds: plug-in +8.70 pp (95% CI [+5.23, +12.72], 16/0, p = 4.4 x 10^-4), grid +9.80 pp ([+6.29, +13.68], 15/0, p = 6.6 x 10^-4), plug-in - grid -1.10 pp (p = 0.036); on the held-out seeds: plug-in +7.82 pp ([+4.83, +10.94], 12/0, p = 4.9 x 10^-4), grid +6.39 pp ([+3.00, +9.64], 9/1, p = 0.0059), plug-in - grid +1.43 pp (p = 0.37); on WebKB: grid -1.97 pp ([−5.76, +0.06], p = 0.17), plug-in -0.40 pp ([−1.19, +0.07], p = 0.29). Mean ECE on the citation cells (design / held-out): Ephris 0.0961 / 0.0961, grid 0.0878 / 0.0832, plug-in 0.0825 / 0.0735.

## Table B15. Plug-in rule on Reed98, the seventh graph (C = 2, k in {3, 5}, seeds 42/0/1)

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

Note: Reed98 is binary (h = 0.45, alpha = -0.10) and was not used in any design step; its out-of-fold context has 6 or 10 nodes, the smallest in the study. lambda_hat* exceeds 1 in 4 of 6 cells and is clipped to 1, so the plug-in rule reduces to label propagation there; the rule fires in all 6 cells. Plug-in - Ephris: -0.37 pp (95% CI [-5.14, +4.24], 4 wins / 2 losses, p = 1.0); grid - Ephris: -0.21 pp ([-5.01, +4.47], 4 / 2, p = 1.0).

## Table B16. Per-query adaptive fusion weight vs the global plug-in rule (48 cells)

| group | n | Ephris | global plug-in | per-query ridge | per-query bin | per-query oracle | ridge - plug (pp) | bin - plug (pp) |
|---|---|---|---|---|---|---|---|---|
| citation, design seeds | 18 | 49.88 | 58.61 | 59.19 | 59.92 | 72.75 | +0.58 | +1.31 |
| citation, held-out seeds | 12 | 48.89 | 56.69 | 56.08 | 56.99 | 68.77 | -0.62 | +0.30 |
| WebKB | 18 | 56.64 | 56.21 | 51.02 | 53.61 | 65.74 | -5.19 | -2.60 |
| all | 48 | 52.17 | 57.23 | 55.35 | 56.82 | 69.13 | -1.88 | -0.41 |

Note: per-query ridge regresses the per-node optimal weight lambda_i on seven label-free observables of a node (LP confidence, LP entropy, backbone confidence, backbone entropy, ||p_L - p_E||, argmax agreement, LP top-two margin), fitted on the pooled out-of-fold nodes of the cell and clipped to [0, 1]; per-query bin uses three quantile bins of the LP margin with per-bin mean lambda_i shrunk to the global mean by n/(n + 5); per-query oracle uses the query labels and is a diagnostic upper bound only. Paired differences against the global plug-in rule: design +0.58 (95% CI [-0.83, +1.74], 13/5, p = 0.17) and +1.31 ([+0.38, +2.15], 15/3, p = 0.0056); held-out -0.62 ([-2.31, +0.94], 5/7, p = 0.52) and +0.30 ([-1.17, +1.84], 6/6, p = 0.96); WebKB -5.19 ([-10.09, -1.94], 1/14, p = 0.001) and -2.60 ([-4.82, -1.03], 2/16, p = 0.001); all 48 cells -1.88 ([-4.04, -0.30], 19/26, p = 0.08) and -0.41 ([-1.51, +0.52], 23/25, p = 0.87). Mean ECE over 48 cells: Ephris 0.1184, global 0.1072, ridge 0.1153, bin 0.1095, oracle 0.1477.

## Table B17. Plug-in fusion on the large graph (Coauthor-CS; 18,333 nodes, 6,805 features, 15 classes)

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

Note: six cells (k in {3, 5}, seeds 42/0/1) on Coauthor-CS. The graph has 15 classes, above the 10-way head of the checkpoint, so Ephris decodes with an eight-column ECOC codebook; each cell is therefore run once (3-fold out-of-fold context, n_oof = 45 at k = 3 and 75 at k = 5; n_query = 18,288 and 18,258). The feature homophily is h_feat = 6.647 and the old trigger fires in all six cells. Paired differences: plug-in - Ephris +0.20 pp (95% CI [0.00, +0.57], 3 wins, 0 losses, p = 0.25), grid - Ephris +0.15 pp ([-0.45, +0.74], 2 wins, 1 loss, p = 1.0), plug-in - grid +0.05 pp ([-0.54, +0.66], 3 wins, 1 loss, p = 0.63). lambda_hat* is positive in three cells (0.216, 0.038, 0.014) and negative in three (-0.070, -0.152, -0.188), where clipping to 0 makes the plug-in rule abstain from fusion and coincide with Ephris; it exceeds 1 in none of the six cells, and Spearman(lambda_cv, lambda_hat*) = 0.679. Out-of-fold accuracy is 74.7-88.9% for Ephris against 57.8-66.7% for label propagation. The NLL arm drops to 68.91% because lambda_nll = 1.5 in five cells and -0.5 in one, so clipping to [0, 1] sends it to pure label propagation (five cells) or pure Ephris (one). On this graph the plug-in rule does not lower ECE (0.2077 against 0.1941 for Ephris and 0.2408 for the grid rule).

## Table B18. Second backbone: GILT on the budget grid with the plug-in and grid rules

| dataset | level | GILT | GILT+LPplug | GILT+F2R-CV | LP | lambda_hat* | lambda_cv | decisions |
|---|---|---|---|---|---|---|---|---|
| cora | k3 | 65.7 | 64.4 | 68.0 | 59.4 | 0.70 | 0.40 | 5/5 |
| cora | k5 | 69.2 | 67.2 | 69.5 | 63.1 | 0.81 | 0.30 | 5/5 |
| citeseer | k3 | 49.2 | 49.2 | 47.4 | 35.8 | 0.08 | 0.25 | 3/5 |
| citeseer | k5 | 50.6 | 51.1 | 50.4 | 37.9 | 0.18 | 0.05 | 4/5 |
| pubmed | k3 | 56.6 | 61.0 | 61.4 | 61.6 | 0.46 | 0.50 | 4/5 |
| pubmed | k5 | 63.8 | 66.9 | 65.7 | 68.1 | 0.25 | 0.20 | 4/5 |

Note: mean over five seeds (seeds 42, 0, 1, 2, 3); lambda_hat* is the mean closed-form Brier weight and lambda_cv the mean grid weight selected by F2R-CV; decisions = seeds with lambda_hat* > 0.

## Table B19. Training-free fixes over 104 shifted cells (13 shifted configs x 4 graphs x 2 seeds)

| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris | dAcc vs Ephris-75 (pp) | dECE vs Ephris-75 |
| --- | --- | --- | --- | --- | --- | --- |
| Ephris | 79.94 | 0.0981 | +0.00 | +0.0000 | +1.78 | -0.0150 |
| Ephris-75 | 78.17 | 0.1131 | -1.78 | +0.0150 | +0.00 | +0.0000 |
| Ephris+F2 | 77.72 | 0.1382 | -2.23 | +0.0401 | -0.45 | +0.0251 |
| Ephris+F3 | 78.17 | 0.1026 | -1.78 | +0.0045 | +0.00 | -0.0105 |
| Ephris+F3a | 78.24 | 0.1052 | -1.71 | +0.0071 | +0.07 | -0.0079 |
| Ephris+F2+F3 | 77.72 | 0.1060 | -2.23 | +0.0079 | -0.45 | -0.0071 |

## Table B20. Regime-aware fusion on the budget grid (7 graphs, k in {3, 5}, 3 seeds)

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

## Table B21. Paired statistics on seven graphs (the hardened suite): Ephris - baseline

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

## Table B22. Paired statistics under shift (the hardened run, 64 cells x 3 seeds): Ephris - baseline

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

## Table B23. Paired statistics for F2R and F2R-CV (method - Ephris)

| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ephris-75 | 42 | -3.05 | [-4.88, -1.30] | 15/26 | 0.005664 | +0.0107 | 0.326788 |
| Ephris+F2 | 42 | -1.19 | [-4.52, +2.04] | 22/19 | 0.741069 | -0.0040 | 0.568881 |
| Ephris+F2R | 42 | +1.42 | [-0.57, +3.53] | 11/7 | 0.231059 | +0.0095 | 0.445982 |
| Ephris+F2R+T | 42 | +1.42 | [-0.61, +3.58] | 11/7 | 0.231059 | +0.0168 | 0.031104 |

## Table B24. Triggered budget cells only (Cora/Citeseer/PubMed, k3/k5, 3 seeds; n = 18)

| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ephris-75 | 18 | -4.84 | [-7.71, -1.95] | 4/14 | 0.006577 | +0.0247 | 0.129738 |
| Ephris+F2 | 18 | +3.32 | [-1.36, +7.94] | 11/7 | 0.246208 | +0.0222 | 0.468292 |
| Ephris+F2R | 18 | +3.32 | [-1.45, +7.92] | 11/7 | 0.246208 | +0.0222 | 0.468292 |
| Ephris+F2R+T | 18 | +3.32 | [-1.26, +7.77] | 11/7 | 0.246208 | +0.0392 | 0.030365 |
| Ephris+F2R-CV | 18 | +10.06 | [+6.72, +13.82] | 17/1 | 2.3e-05 | -0.0045 | 0.898575 |
| Ephris+F2R-CV+T | 18 | +10.06 | [+6.76, +13.89] | 17/1 | 2.3e-05 | +0.0256 | 0.089767 |

## Appendix C. Additional figures

![](outputs/figures/fig2_v2_csbm.png)

**Figure B1.** CSBM structure gain. Left: accuracy of Ephris, its no-edge control, the MLP, and GraphSAGE against homophily h at s = 0.5 (C = 3, high budget). Right: structure gain against the discriminant |C h - 1|/(C - 1) for C in {2, 3, 5}.

![](outputs/figures/fig7_v3_phase.png)

**Figure B2.** Finite-context phase diagram at C = 7, s = 0.5. Left: observed structure gain of Ephris over its no-edge control (pp) on the (h, k) grid. Right: reference prediction Delta_ref(alpha, k) of Proposition 3 with no free parameter.

![](outputs/figures/fig8_v3_efficiency.png)

**Figure B3.** Left: reference prediction against observed structure gain for the 200 cells of the CSBM grid, with marker size increasing in k and one marker shape per C. Right: in-context efficiency gap A_C(m_feat(k)) - acc(no-edge) against k for each C.

![](outputs/figures/fig1_v2_baselines.png)

**Figure B4.** Clean accuracy on seven public graphs under high and low label budgets (mean over five seeds; hardened baseline protocol) for Ephris and the strongest hardened baselines (MLP, H2GCN, GPRGNN, GraphSAGE, APPNP); the full set of eight baselines is in Table 6.

![](outputs/figures/fig3_v2_homophily.png)

**Figure B5.** Homophily sweeps on the five core graphs (common target grid h in {0.7, 0.5, 0.3, 0.2}): accuracy of Ephris, GraphSAGE, GCN, and the MLP control.

![](outputs/figures/fig4_v2_shift_families.png)

**Figure B6.** Mean OOD gap by shift family for Ephris and the baselines (four core graphs, hardened baselines for GraphSAGE, APPNP, GPRGNN, H2GCN, and MLP).

![](outputs/figures/fig5_v2_noise_control.png)

**Figure B7.** Normalization control for feature noise on Cora: GCN, GraphSAGE, and MLP under L1, L2, z-score, and PCA-128 input normalization, with Ephris and GILT for reference.

![](outputs/figures/fig6_v2_fixes.png)

**Figure B8.** Training-free correction. Left: Cora low-budget accuracy at k = 3 and k = 5 for Ephris, the matched control Ephris-75, F2, F2R, and F2R-CV (three seeds). Right: distribution of F3's relative ECE change against the matched control across shifted cells.

