### 4.1 The neighbor-mean discriminant

Let G = (V, E, X) be an undirected graph with C classes, edge homophily h (the probability that an edge joins same-class nodes), and node features drawn from class-conditional Gaussians with class means mu_c and isotropic noise. Let x̄_i be the mean feature of the neighbors of node i (self-loop excluded), and let x_i be its own feature.

**Proposition 1 (neighbor-mean signal).** E[x̄_i | c_i = c] = alpha mu_c with alpha = (C h - 1)/(C - 1). Hence the neighbor mean carries class information in proportion to alpha, is uninformative at h = 1/C, and is anti-aligned when h < 1/C.

**Proposition 2 (Bayes gain).** A sign-adaptive classifier that uses the neighbor mean with the optimal sign has a Bayes structure gain that is monotone in |alpha| and vanishes at h = 1/C. The discriminant alpha, not the homophily h alone, is the quantity that governs whether structure helps.

### 4.2 Finite-context reference

In context, a plug-in prototype classifier estimates each class mean from k labeled nodes and applies it to the neighbor-averaged representation z = x + d_bar x̄. Its pairwise score difference has mean gamma^2 mu^2 and variance

V(k) = L^2 + 2 mu^2/k + 2 d/k + d/k^2,

where L^2 is the high-budget variance, d the feature dimension, and gamma = 1 + d_bar alpha the amplification of the class mean by the propagated representation.

**Proposition 3 (finite-context reference).** The accuracy of the plug-in classifier is A_C(m(k); 1/2) with standardized margin m(k) = gamma^2 mu^2 / sqrt(V(k)), where A_C is the Gaussian accuracy function. The structure gain is therefore predicted, with no free parameter, by Delta_ref(alpha, k) = A_C(m_graph(k); 1/2) - A_C(m_feat(k); 1/2), which is non-negative for every alpha and k because the classifier is free to choose the sign of the neighbor term.

### 4.3 The prior-locked propagator and the semi-empirical signed boundary

A pretrained graph ICL model is not free to choose that sign: its propagation is learned on homophilous pretraining graphs, and a short context cannot tell it whether neighbors are informative or anti-informative. Consider the one-parameter family z_b = x + b x̄ with b in R. Given the class, z_b has mean gamma_b mu_c with gamma_b = 1 + b alpha and covariance sigma_b^2 I_d with sigma_b^2 = 1 + b^2 tau^2 + 2 b c, where c = 1/(1 + d_bar) and tau^2 are covariance parameters. A plug-in classifier built from k context nodes on z_b has standardized margin m_b(k) = gamma_b^2 mu^2 / sqrt(V_b(k)) with V_b(k) = 2 gamma_b^2 sigma_b^2 mu^2 (1 + 1/k) + 2 d sigma_b^4/k + d sigma_b^4/k^2, and accuracy A_C(m_b(k); 1/2). Maximizing the limiting signal-to-noise ratio gamma_b^2/sigma_b^2 gives the sign-adaptive optimum b* = (alpha - c)/(tau^2 - alpha c).

**Proposition 4 (sign of a prior-locked propagator).** Let G(b, k) = A_C(m_b(k); 1/2) - A_C(m_0(k); 1/2). Then (1) sign G(b, k) = sign(m_b(k) - m_0(k)); (2) as k tends to infinity, G(b, infinity) > 0 if and only if b (alpha - c + (b/2)(alpha^2 - tau^2)) > 0; (3) for b > 0: (a) if alpha < 0 and alpha^2 <= tau^2, then G(b, infinity) < 0 for every b > 0; (b) if alpha < 0 and alpha^2 > tau^2, then G(b, infinity) < 0 for 0 < b < b_H = 2(c - alpha)/(alpha^2 - tau^2) and G(b, infinity) > 0 for b > b_H; (c) if alpha > c, then G(b, infinity) > 0 for every b > 0. In words, a predictor that always propagates with a positive weight cannot benefit from a graph whose neighbor signal is anti-aligned, because the propagated representation dilutes the class mean; only the cells with alpha^2 > tau^2 and a large enough positive weight escape.

**Proposition 5 (finite-context adaptation).** At finite k the predictor does not know b*. Model its effective weight by b_k = b* + (b_0 - b*) exp(-k/k_0) with a positive prior b_0 and a rate k_0 > 0, and let G_k = A_C(m_{b_k}(k); 1/2) - A_C(m_0(k); 1/2). If alpha < 0 and alpha^2 <= tau^2, the boundary k* at which G_k changes sign solves b_{k*} = 0, that is k* = k_0 ln(1 + b_0/|b*|). If alpha > c, the interpolation produces no sign change; the gain can be negative only through the finite-k variance term, which is largest at k = 1.

**Remark 4.1 (semi-empirical boundary).** Proposition 5 fixes the functional form of the boundary but not its constants. Because b* is approximately proportional to alpha for small |alpha|, the boundary is slowly varying in alpha, and on the CSBM grid it is well approximated by the line k* = 3.75 - 3.25 alpha, with two constants fitted on that grid. We therefore call it a semi-empirical signed boundary and separate fitting from validation: in sample the line reproduces the observed sign in 173 of 200 cells; split-half transfer gives 81 to 84%; with the constants fixed it predicts 312 of 360 signs on an independent grid (86.7%, against 83.1% for always predicting a gain; on the 61 harmful cells recall 54.1%, MCC 0.509) and 19 of 24 signs on six real graphs (79.2%, against 75.0%). The condition alpha^2 <= tau^2 of Proposition 5 does not hold everywhere: at C = 2, h = 0.1 (alpha = -0.8) the bracket of Proposition 4(2) turns positive for b > b_H and the observed gain is +13.8 and +14.8 pp at k = 10 and 20, so that cell is outside the proposition and covered only by the fitted line. A numerical check of Propositions 4 and 5 on 480 simulated cells agrees with the predicted sign in 114/120, 116/120 and 117/120 cells at k = 3, 5 and 10 (Appendix A).

### 4.4 Brier-optimal fusion and the plug-in rule

Suppose two posteriors are available for each query: the backbone p_E and label propagation p_L. Consider the mixture p_lambda = (1 - lambda) p_E + lambda p_L and the Brier score E ||e - p_lambda||^2, where e is the one-hot label.

**Proposition 6 (Brier-optimal fusion).** The Brier score is minimized by lambda* = <e - p_E, p_L - p_E> / ||p_L - p_E||^2, clipped to [0, 1]. The condition lambda* > 0 is a test of whether fusing beats not fusing: when the two posteriors disagree in the direction of the label, lambda* is positive; when label propagation is weaker and anti-correlated with the residual, lambda* is negative and the rule abstains.

The weight is not available at deployment because query labels are hidden, but both posteriors are computable on the labeled context. We split the context into three stratified folds, compute p_E and p_L out of fold, and form the plug-in estimate lambda_hat* as the ratio of the averaged inner products to the averaged squared norm. The deployed weight is clip(lambda_hat*, 0, 1) when lambda_hat* > 0 and zero otherwise, and the deployed prediction uses the full-context posteriors. A conservative variant (the out-of-fold guard) fuses only when lambda_hat* > 0 and the out-of-fold accuracy of the fused prediction exceeds that of the backbone. Neither variant uses query labels, and neither has a hand-set threshold: the sign of lambda_hat* is the fusion test.
