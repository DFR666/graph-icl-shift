# A Signed Finite-Context Law for Graph In-Context Learning

Companion to `THEORY.md` (Propositions 1-2) and `THEORY_V3.md` (Propositions 3-4).
This note adds the signed part of the theory (Propositions 4-5; the Brier-optimal
fusion proposition of `THEORY_V3.md` is Proposition 6 in the manuscript) and records the
empirical validation on the 3000-run E11 grid (`outputs/e16_signed_law.json`), the
independent E17/E18 grid (`outputs/e17_boundary_validation.json`), the Monte Carlo check
of Propositions 4-5 (`outputs/e19_props45_check.json`), the comparison against the
unsigned reference (`outputs/e20_law_comparison.json`) and the two scope results of the
plug-in fusion rule (E21 Reed98, `outputs/e21_reed98_stats.json`; E22 per-query
weights, `outputs/e22_stats.json`).

## 0. Why a signed boundary

Proposition 3 compares a plug-in prototype classifier that uses the graph
channel *optimally* (including the sign of the discriminant) with a feature-only
classifier. Its predicted gain Delta_ref(alpha, k) is therefore non-negative for
every alpha and every k, and it cannot explain the 48 of 120 low-context cells
(k <= 5) in which the pretrained model is *worse* than its no-edge control.
Propositions 4-5 model the actual limitation: the in-context predictor is a
*prior-locked* propagator whose effective neighbour weight is not sign-adaptive
at small context.

## 1. Setting

Same CSBM as in Proposition 3: C classes, orthogonal simplex means with
||mu_c||^2 = mu^2 = s^2 d, features x_i = mu_{y_i} + eps_i, eps_i ~ N(0, I_d),
mean degree d_bar, homophily h, discriminant

    alpha = (C h - 1) / (C - 1).

For a node of class c let x_bar_i be the mean feature of its neighbours. With
c_0 = 1/(1 + d_bar),

    Cov(x_i, x_bar_i) = c_0 I_d,
    Cov(x_bar_i)      = tau^2 I_d,
    tau^2 = (1 + d_bar (mu^2 (1 - alpha^2) + 1)) / (1 + d_bar)^2.

Consider the one-parameter family of propagated representations

    z_b = x + b x_bar,        b in R,

with class-conditional mean gamma_b mu_c, gamma_b = 1 + b alpha, and isotropic
covariance sigma_b^2 I_d, sigma_b^2 = 1 + b^2 tau^2 + 2 b c_0.  The self-loop
representation of Proposition 3 is the special case b = d_bar; b = 0 is the
no-edge representation.

A plug-in prototype classifier built from k context nodes per class on the
representation z_b has pairwise score difference D with mean gamma_b^2 mu^2 and
variance

    V_b(k) = 2 gamma_b^2 sigma_b^2 mu^2 (1 + 1/k) + 2 d sigma_b^4 / k + d sigma_b^4 / k^2,

so its standardized margin is m_b(k) = gamma_b^2 mu^2 / sqrt(V_b(k)) and its
accuracy is A_C(m_b(k); 1/2).  (For b = 0, sigma_0 = 1 and V_0(k) reduces to the
V(k) of Proposition 3.)  The sign-adaptive optimum is the maximizer of
gamma_b^2 / sigma_b^2, which is

    b* = (alpha - c_0) / (tau^2 - alpha c_0).

## 2. Proposition 4 (sign of a prior-locked propagator)

**Proposition 4.** Let G(b, k) = A_C(m_b(k); 1/2) - A_C(m_0(k); 1/2). Then:
(1) sign G(b, k) = sign(m_b(k) - m_0(k));
(2) as k -> infinity,

    G(b, infinity) > 0  iff  b (alpha - c_0 + (b/2)(alpha^2 - tau^2)) > 0;

(3) consequently, for b > 0:
  (a) if alpha < 0 and alpha^2 <= tau^2, then G(b, infinity) < 0 for every b > 0;
  (b) if alpha < 0 and alpha^2 > tau^2, then G(b, infinity) < 0 for
      0 < b < b_H := 2 (c_0 - alpha)/(alpha^2 - tau^2) and G(b, infinity) > 0 for b > b_H;
  (c) if alpha > c_0, then G(b, infinity) > 0 for every b > 0.

*Proof.* (1) A_C is strictly increasing in m.  (2) At k -> infinity
V_b -> 2 gamma_b^2 sigma_b^2 mu^2, hence m_b^2 -> gamma_b^2 mu^2 / (2 sigma_b^2)
and m_0^2 -> mu^2/2.  Therefore m_b^2 - m_0^2 has the sign of
gamma_b^2 / sigma_b^2 - 1 = [(1 + b alpha)^2 - (1 + b^2 tau^2 + 2 b c_0)] / sigma_b^2,
whose numerator is b [2(alpha - c_0) + b(alpha^2 - tau^2)].  (3) For b > 0 the
bracket is affine in b; if alpha < 0 and alpha^2 <= tau^2 it is at most
2(alpha - c_0) < 0; if alpha < 0 and alpha^2 > tau^2 it vanishes at
b_H = 2(c_0 - alpha)/(alpha^2 - tau^2); if alpha > c_0 it is positive at b = 0
and increasing.  QED.

**Interpretation.** A predictor that always propagates with a positive weight
cannot benefit from a graph whose neighbour signal is anti-aligned (alpha < 0):
the propagated representation dilutes the class mean.  Proposition 2 describes
the opposite regime, in which the predictor may choose the sign of the weight
and the gain is proportional to |alpha|.  The two propositions bracket the
observed gain: Proposition 2 is the sign-adaptive upper reference, Proposition 4
is the prior-locked lower reference.

## 3. Proposition 5 (finite-context adaptation and the sign boundary)

At finite k the predictor does not know b*.  We model its effective weight as
shrinking from a positive prior b_0 towards b*:

    b_k = b* + (b_0 - b*) exp(-k / k_0),        b_0 > 0,  k_0 > 0.   (1)

**Proposition 5.** Under (1), let G_k = A_C(m_{b_k}(k); 1/2) - A_C(m_0(k); 1/2).
For alpha < 0 and alpha^2 <= tau^2, the boundary k* at which G_k changes sign
solves b_{k*} = 0, i.e.

    k* = k_0 ln(1 + b_0 / |b*|).                                      (2)

For alpha > c_0 no sign change is produced by (1); the gain is negative only
through the finite-k variance term, which is largest at k = 1.

*Proof.* By Proposition 4(3a), for alpha < 0 and alpha^2 <= tau^2 the gain is
negative for every b > 0 and positive for every b < 0 (the bracket in
Proposition 4(2) is negative for 0 < b < b_H and the product b(...) is positive
for b < 0).  Under (1), b_k decreases monotonically from b_0 > 0 to b* < 0, so
G_k changes sign exactly when b_k crosses zero; solving (1) for k gives (2).  QED.

**Empirical form on the grid.** Because b* is approximately proportional to
alpha for small |alpha|, (2) is slowly varying in alpha; on the E11 grid it is
well approximated by the linear boundary

    k* = k_0^emp - s^emp alpha,   k_0^emp = 3.75, s^emp = 3.25,        (3)

fitted by maximizing sign agreement with the observed gain (`e16_signed_law.py`).
Equation (3) predicts gain > 0 iff k > k*.

## 4. Validation on the E11 grid (200 cells, 3000 runs)

**Harm table.** The observed sign separates by sign(alpha) and context regime:

| region | n | mean gain (pp) | negative | Proposition 3 predicts negative | sign agree (Prop. 3) |
|---|---|---|---|---|---|
| alpha < 0, k <= 5 | 36 | -2.95 | 61.1% | 0 | 14 |
| alpha < 0, k >= 10 | 24 | +3.97 | 4.2% | 0 | 23 |
| alpha > 0, k <= 5 | 78 | +9.84 | 30.8% | 0 | 54 |
| alpha > 0, k >= 10 | 52 | +17.24 | 0.0% | 0 | 52 |
| alpha = 0 (C = 2, h = 0.5) | 10 | +0.26 | 20.0% | 0 | 8 |

Proposition 3 predicts a non-negative gain in all 200 cells and is therefore
right about the sign only when the gain is positive; its sign agreement is
151/200 (75.5%).  The harm is concentrated where Proposition 5 places it:
alpha < 0 with small k (61% negative), while the same cells at k >= 10 are
positive in 96% of cases.

**Boundary accuracy.** Equation (3) agrees with the observed sign in 173/200
cells (86.5%), and in 125/132 cells with |gain| >= 2 pp (94.7%).  By signal
scale the accuracy is 81/100 at s = 0.5 and 92/100 at s = 1.0; by class count it
is 42, 44, 40 and 47 of 50 for C = 2, 3, 5 and 7.  Fitting (3) on one half of
the design and testing on the other gives: fit s = 0.5 -> test s = 1.0, 84/100;
fit s = 1.0 -> test s = 0.5, 81/100; fit C in {2, 3} -> test C in {5, 7},
83/100; fit C in {5, 7} -> test C in {2, 3}, 82/100.  The boundary is not a
single-corner artifact.

**Effective-weight diagnostic.** For each cell we invert the observed Ephris
accuracy through A_C(m_b(k); 1/2) to obtain the weight b_hat that reproduces it
under the plug-in reference (roots chosen closest to b*; cells at the accuracy
ceiling 100% have no root).  The inferred weight has the *wrong sign* relative
to b* at small k for both signs of alpha and moves towards the correct sign as k
grows:

| region | k = 1 | k = 3 | k = 5 | k = 10 | k = 20 | optimum b* |
|---|---|---|---|---|---|---|
| alpha < 0: mean b_hat | +0.71 | +1.00 | +0.79 | +0.08 | -0.17 | -1.68 |
| alpha < 0: sign agree with b* | 1/12 | 0/12 | 0/12 | 3/12 | 8/12 | - |
| alpha > 0: mean b_hat | -0.28 | -0.36 | +0.39 | +0.42 | +0.19 | +6.1 (k <= 5) |
| alpha > 0: sign agree with b* | 7/25 | 6/21 | 7/16 | 5/7 | 2/3 | - |

The diagnostic is model-based (the plug-in reference is an approximation and
the inversion absorbs any other error source into b_hat), so we read it as
evidence for the sign-identification mechanism, not as a measurement of an
internal parameter.  The ceiling cells (Ephris at 100%) are excluded from the
alpha > 0 means and reduce their sample size at k >= 10.

## 4b. Numerical check of Propositions 4-5

A direct Monte Carlo of the plug-in classifier on z_b (orthogonal simplex, d = 10,
400 queries per class, 480 cells: C in {2, 3, 5}, s in {0.5, 1.0}, h in
{0.1, ..., 0.9}, k in {1, 3, 5, 10}, b in {0.5, 1, 2, 5}) gives:

| k | MAE vs A_C(m_b(k)) (pp) | sign agree |
|---|---|---|
| 1 | 5.16 | 104/120 |
| 3 | 2.56 | 114/120 |
| 5 | 1.94 | 116/120 |
| 10 | 1.42 | 117/120 |

For alpha < 0 and b > 0 the simulated gain is negative in 90.6% of the 160 cells.
The k = 1 row is the same regime in which the Gaussian approximation of Remark
3.3 is weakest.  Source: `outputs/e19_props45_check.json`.

## 4c. Independent validation (E17)

A second CSBM grid uses new seeds (7 and 8), new budgets k in {2, 4, 6, 8, 12, 15}
and new class counts C in {2, ..., 7}, with Ephris and its no-edge control only
(1440 runs, 360 cells; `outputs/e17_boundary_validation.json`,
`outputs/e18_boundary_validation.json`).  The fixed boundary k* = 3.75 - 3.25 alpha
(no refit) agrees with the observed sign in 312/360 cells (86.7%) and in 237/247
cells with |gain| >= 2 pp (96.0%).  By C = 2..7: 48, 53, 51, 52, 56, 52 of 60; by
s = 0.5/1.0: 156/180 each; by k = 2/4/6/8/12/15: 42, 52, 49, 54, 58, 57 of 60.
The harm region reproduces: alpha < 0 and k <= 4 has mean gain -2.67 pp and 75.0%
negative cells (n = 32), k in {6, 8} has +1.21 pp and 28.1%, and k >= 12 has
+3.44 pp and 6.2%; for alpha > 0 the negative fraction falls from 17.9% at k <= 4
to 1.2% at k >= 12.  A refit on E17 gives k0 = 2.75, slope 6.25, 314/360: the level
of the boundary generalizes, its slope is less tightly identified.

## 4d. Harmful-cell detection: signed boundary against the unsigned reference (E20)

Sign accuracy over all cells is dominated by the positive majority (299 of the 360
E17 cells have gain > 0), so a non-negative reference is right by default.  The
discriminating test is the 61 harmful cells (gain < 0).  On the same 360 E17 cells
(`e20_oldlaw_vs_signed.py`, `outputs/e20_law_comparison.json`):

| predictor | sign accuracy | predicted negative | harmful detected | balanced accuracy | MCC |
|---|---|---|---|---|---|
| unsigned reference (Prop. 3, non-negative) | 298/360 (82.8%) | 12 | 6/61 (recall 9.8%) | 53.9% | 0.163 |
| signed boundary (Eq. 3, fixed) | 312/360 (86.7%) | 52 | 33/61 (recall 54.1%) | 73.9% | 0.509 |

Wilson 95% intervals for the E17 sign accuracy are [82.8, 89.8] for the signed
boundary and [78.5, 86.3] for the unsigned reference; for |gain| >= 2 pp they are
[92.7, 97.8] (237/247).  The semi-empirical boundary is not merely more accurate on average; it
is the only one of the two that locates the harm region at all (precision 33/52 =
63.5% against 6/12 = 50.0% for the reference).

## 4e. Context-size floor of the plug-in fusion rule (E21)

Proposition 6 estimates the Brier-optimal mixture weight lambda* from pooled
out-of-fold (OOF) predictions of a 3-fold split of the context.  Its error is
O(1/n_oof), where n_oof is the number of context nodes held out across the folds.
On the six design graphs of E12 the smallest n_oof is 9 (PubMed, k = 3) and
lambda* > 1 in 3 of 48 cells (maximum 1.17); on Reed98, a binary graph with k = 3
or 5 per class, n_oof is only 6 or 10 and lambda* exceeds the convex range in 4 of
6 cells (1.17, 1.80, 2.36, 2.99), so the deployed weight is clipped to 1.  The
mean accuracy on the 6 Reed98 cells is 50.78 (Ephris), 50.56 (grid, F2R-CV), 50.41
(plug-in, clip to [0, 1]) and 52.43 (NLL weight); the paired difference plug-in
minus Ephris is -0.37 pp (bootstrap 95% CI [-5.14, +4.24], 4 wins / 2 losses,
p = 1.0), and the grid variant is -0.21 pp ([-5.01, +4.47], 4/2).  Calibration
still improves (ECE 0.1563 -> 0.1234) and the plug-in weight tracks the grid
weight (Spearman 0.845).  In E12 the worst single cell loses 6.47 pp (Texas, k = 3,
seed 0: 64.12 -> 57.65, lambda* = 0.42) and an OOF abstention guard recovers the
Ephris accuracy there (acc_pluglam 0.231 < acc_ephris 0.308 on OOF).  The rule
therefore has a context-size floor: below roughly ten OOF nodes its estimate is
noise, and the safe deployment is the global plug-in with an abstention guard.

## 4f. Per-query weights: oracle headroom versus estimation error (E22)

Proposition 6 is stated for a single scalar weight per cell.  A per-query weight
lambda_i = clip(<e_i - p_E,i, p_L,i - p_E,i> / ||p_L,i - p_E,i||^2, 0, 1) is
available in closed form only with the query label; for deployment one needs a
label-free mapping from query features (seven: max p_L, entropy(p_L), max p_E,
entropy(p_E), ||p_L - p_E||, argmax agreement, LP top-two margin) to lambda.
On 48 cells (citation graphs, 5 seeds, k = 3, 5; WebKB, 3 seeds, k = 3, 5) the
oracle weight gains +11.9 pp over the global plug-in (CI [10.37, 13.65], 48/0;
design +14.14, held-out +12.07, WebKB +9.53), but a ridge mapping fitted on the
OOF nodes of the same cell loses 1.88 pp (CI [-4.04, -0.30], p = 0.082) and a
binned mapping loses 0.41 pp (p = 0.866) pooled; on WebKB both lose more than
2.6 pp.  OOF lambda_i is 0 in 47.2% of nodes and 1 in 35.5%.  The oracle gap is
thus an estimation problem (9 to 35 OOF nodes against 7 features), not a
functional-form problem, and the scalar rule of Proposition 6 is kept.

## 4g. Real-graph test (E24)

The boundary is about the sign of the structure gain, so it can be tested on public graphs by
measuring the gain directly as accuracy(Ephris with edges) - accuracy(Ephris without edges).
Six graphs are evaluated at k in {1, 3, 5, 10, 20} per class (24 cells): the three citation
graphs (alpha = 0.68 to 0.78) at k = 1, 3 and 5, and the three WebKB graphs (alpha = -0.17 to
-0.03) at all five budgets.  With alpha = (C h - 1)/(C - 1) from the graph's class count and
edge homophily and the E11 constants left untouched, Eq. (3) predicts the sign in 19/24 cells
(79.2%, Wilson 95% CI [59.5, 90.8]); recall on the 6 negative cells is 5/6 (83.3%),
specificity 14/18 (77.8%), balanced accuracy 80.6%, MCC 0.547.  On the heterophilous graphs
the contrast is present: below the boundary (k <= k*, n = 6) the mean gain is +0.01 pp with
67% negative cells, above it (k > k*, n = 9) +3.73 pp with no negative cell (one-sided
Mann-Whitney p = 0.0088).  The predicted harm region of the citation graphs is the cell at
k = 1: the gain there is +0.46 (Cora), -0.69 (Citeseer) and +0.51 (PubMed) pp, mean +0.09 pp
with 1 of 3 negative, so the boundary locates the weakest citation cell but misses its sign on
two of the three graphs; above the boundary the citation cells are positive in 5 of 6 cases
(mean +6.00 pp; PubMed at k = 5 is -1.25 pp).  The harm is shallow on real graphs (at most
1.9 pp), unlike the CSBM grid (-2.95 pp in the alpha < 0, k <= 5 region), and a
boundary-gated predictor that switches to the no-edge variant wherever k <= k* changes 9 of
24 cells and is neutral (net -0.35 pp, 5 wins / 4 losses).  The label-free feature homophily
h_feat ranks the 24 cells as alpha does (Spearman 0.903; 0.771 over the six graphs).
Caveats: the citation graphs were not run at k = 10 and 20, and alpha itself needs labels.
Source: `outputs/e14_abstain.json`, `outputs/e24_realgraph_boundary.json`,
`outputs/e24_realgraph_boundary_cite_k1.json`, `outputs/e24_realgraph_boundary_stats.json`;
script `e24_realgraph_analyze.py`.

## 4h. Large-graph test (E23)

Coauthor-CS (18,333 nodes, 6,805 features, 15 classes, homophily 0.808) is the largest graph in
the study.  Because 15 classes exceed the 10-way head of the checkpoint, Ephris decodes with an
eight-column ECOC codebook, so each cell is run once
(3-fold out-of-fold context, n_oof = 45 at k = 3 and 75 at k = 5).  Six cells (k in {3, 5},
seeds 42/0/1): Ephris 84.31%, grid 84.47%, plug-in 84.51%, NLL 68.91% mean accuracy.  plug-in -
Ephris = +0.20 pp (95% CI [0.00, +0.57], 3 wins / 0 losses, p = 0.25); grid - Ephris +0.15 pp
(2 wins / 1 loss); plug-in - grid +0.05 pp.  lambda* = 0.216, 0.038, 0.014 in the three cells
where it is positive, and -0.070, -0.152, -0.188 in the three where it is negative (clipped to 0,
so the rule abstains and coincides with Ephris); no cell exceeds 1.  Out-of-fold accuracy of label
propagation is 57.8-66.7% against 74.7-88.9% for Ephris.  ECE: Ephris 0.1941, plug-in 0.2077,
grid 0.2408, NLL 0.2172, so on this graph the rule does not improve calibration.  With n_oof = 45
and 75 the weight stays inside [0, 1], the counterpart of the Reed98 overshoot at n_oof = 6 and
10.  Source: `outputs/e23_coauthor.json`, `outputs/e23_coauthor_stats.json`; script
`e23_coauthor_analyze.py`.

## 5. What the semi-empirical boundary adds

1. It explains why Proposition 3 fails at low context: the model's effective
   weight is anti-aligned with the optimum until the context is large enough,
   which is exactly the regime in which the reference over-predicts the gain.
2. It replaces the post-hoc two-regime split (k <= 5 versus k >= 10) by a
   falsifiable boundary in (k, alpha) that transfers across signal scale and
   class count at 81-84% sign accuracy.
3. It makes a signed prediction rather than a non-negative one: structure hurts
   when k < k*(alpha), and the harm is largest for negative alpha.

## 6. Caveats

(i) The boundary (3) is semi-empirical: it is calibrated on the grid, and
k_0^emp and s^emp are not derived from first principles.  Proposition 5 fixes
the functional form (2), not the constants, and only under alpha < 0 and
alpha^2 <= tau^2; cells with alpha^2 > tau^2 (C = 2, h = 0.1, observed gain
+13.8 and +14.8 pp at k = 10 and 20) are covered only by the fitted line.  The fixed-boundary test on E17 gives 86.7% sign accuracy, so the
level generalizes, but a refit changes the slope (6.25), so the slope is not
tightly identified.  (ii) The Gaussian reference A_C(m; 1/2) is an approximation
(Remark 3.3), and at k = 1 it over-predicts the gain even for positive alpha.
(iii) The effective-weight diagnostic is model-based.  (iv) The constants were
fitted on the same grid used for evaluation; the transfer numbers in Section 4
are the honest out-of-sample estimates.  (v) The plug-in fusion rule of
Proposition 6 has a context-size floor (Section 4e): below about ten OOF nodes
the lambda* estimate is noise (Reed98: 6 or 10 OOF nodes, lambda* > 1 in 4 of 6
cells, mean gain -0.37 pp).  (vi) Per-query weights have a large oracle headroom
(+11.9 pp) that a label-free mapping fitted on 9 to 35 OOF nodes does not
realise (Section 4f), so the theory does not claim per-query adaptivity.  (vii) The real-graph test (Section 4g) covers 24 cells on six graphs; the citation graphs were not run at k = 10 and 20, alpha needs labels, and the harm on real graphs is shallow (at most 1.9 pp), so the test supports the sign of the boundary rather than its magnitude.  (viii) The large-graph test (Section 4h) covers six cells on one graph with one run per cell; the plug-in rule is safe and abstains in half of them but does not lower ECE there, so the calibration gain of the rule is a six-graph result rather than a scale-invariant property.
