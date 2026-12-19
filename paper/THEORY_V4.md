# A Signed Finite-Context Law for Graph In-Context Learning

Companion to `THEORY.md` (Propositions 1-2) and `THEORY_V3.md` (Propositions 3-4).
This note adds the signed part of the theory (Propositions 4-5; the Brier-optimal
fusion proposition of `THEORY_V3.md` is Proposition 6 in the manuscript) and records the
empirical validation on the 3000-run E11 grid (`outputs/e16_signed_law.json`).

## 0. Why a signed law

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
| alpha = 0 (C = 2, h = 0.5) | 10 | +0.26 | 20.0% | 0 | 6 |

Proposition 3 predicts a non-negative gain in all 200 cells and is therefore
right about the sign only when the gain is positive; its sign agreement is
143/200 (71.5%).  The harm is concentrated where Proposition 5 places it:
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

## 5. What the signed law adds

1. It explains why Proposition 3 fails at low context: the model's effective
   weight is anti-aligned with the optimum until the context is large enough,
   which is exactly the regime in which the reference over-predicts the gain.
2. It replaces the post-hoc two-regime split (k <= 5 versus k >= 10) by a
   falsifiable boundary in (k, alpha) that transfers across signal scale and
   class count at 81-84% sign accuracy.
3. It makes a signed prediction rather than a non-negative one: structure hurts
   when k < k*(alpha), and the harm is largest for negative alpha.

## 6. Caveats

(i) The boundary (3) is calibrated on the grid; k_0^emp and s^emp are not
derived from first principles.  Proposition 5 fixes the functional form (2), not
the constants.  The fixed-boundary test on E17 gives 86.7% sign accuracy, so the
level generalizes, but a refit changes the slope (6.25), so the slope is not
tightly identified.  (ii) The Gaussian reference A_C(m; 1/2) is an approximation
(Remark 3.3), and at k = 1 it over-predicts the gain even for positive alpha.
(iii) The effective-weight diagnostic is model-based.  (iv) The constants were
fitted on the same grid used for evaluation; the transfer numbers in Section 4
are the honest out-of-sample estimates.
