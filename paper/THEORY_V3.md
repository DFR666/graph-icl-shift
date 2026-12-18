# Theoretical results v3 (E11, E12)

This note contains the statements and proofs behind Section 4 of the v3
manuscript. Numerical verification is in `scripts/e9_theory_check.py` (v2
propositions), `scripts/e11_theory.py` (Prop 3 on the CSBM grid) and
`scripts/e12_plugin_fusion.py` (Prop 4 on real graphs). Outputs:
`outputs/e9_theory_check.json`, `outputs/e11_theory_v3.json`,
`outputs/e12_plugin_fusion.json`.

## Setup

Contextual stochastic block model (CSBM) as implemented in `e2_synthetic.py`:
$C \ge 2$ classes of equal size, class means $\mu_1, \dots, \mu_C \in \mathbb{R}^d$
with $\|\mu_c\|^2 = \mu^2 = s^2 d$ and $\langle \mu_c, \mu_{c'} \rangle = 0$ for
$c \neq c'$ (orthogonal means; the simplex case of THEORY.md is recovered with
$L^2 = 2\mu^2 C/(C-1)$ and $m_0 = \mu^2 C/(C-1)$). Node features
$x_i = \mu_{c_i} + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0, \sigma^2 I_d)$,
$\sigma^2 = 1$. Each node has $\bar d$ neighbours on average and the propagation
operator includes a self-loop, $\bar x_i = (x_i + \sum_{j \in N(i)} x_j)/(1 + \bar d)$.
The context contains $k$ labelled nodes per class. Let
$L^2 = \|\mu_c - \mu_{c'}\|^2$ and $m_0 = \langle \mu_c, \mu_c - \mu_{c'}\rangle$
($m_0 = \mu^2$, $L^2 = 2\mu^2$ for orthogonal means).

For $C$ classes with equal pairwise margins $m$ and equicorrelation $\rho$ of
the $C-1$ pairwise score differences, define

$$A_C(m;\rho) = \int \phi(z)\, \Phi\!\left(\frac{m - \sqrt{\rho}\, z}{\sqrt{1-\rho}}\right)^{C-1} dz .$$

For orthogonal means $\rho = 1/2$; for a regular simplex $\rho = (C+2)/(2C)$.
$A_C$ is the accuracy of the maximum-score rule and is strictly increasing in $m$.

## Proposition 3 (finite-context reference)

Let $\hat\mu_c$ be the bias-corrected Gaussian prototype built from $k$
exemplars of class $c$, $\hat\mu_c = \mu_c + \bar\varepsilon_c$ with
$\bar\varepsilon_c \sim \mathcal{N}(0, \sigma^2 I_d/k)$, and let the plug-in
score be $g_c(x, \bar x) = \langle (x, \bar x), (\hat\mu_c, \alpha_{\mathrm{eff}} \hat\mu_c)\rangle - \tfrac{1+\alpha_{\mathrm{eff}}^2}{2}\|\hat\mu_c\|^2$.
Write $\alpha = (Ch-1)/(C-1)$, $\alpha_{\mathrm{eff}} = (1 + \bar d\,\alpha)/(1+\bar d)$.

1. **Feature-only.** The pairwise score difference $D_{c'} = g_c(x) - g_{c'}(x)$
   has mean $m_0$ and variance
   $$V(k) = L^2 + \frac{2\mu^2}{k} + \frac{2d\sigma^2}{k} + \frac{d\sigma^4}{k^2},$$
   so the standardized margin is $m(k) = m_0 / \sqrt{V(k)}$ and the accuracy is
   $A_C(m(k); \rho)$. As $k \to \infty$, $m(k) \to m_0/L$, the known-mean value
   of Proposition 2.
2. **With the self-loop graph.** The pair $(x, \bar x)$ has mean difference
   $(\Delta, \alpha_{\mathrm{eff}}\Delta)$ and covariance
   $M \otimes I_d$ with
   $$M = \begin{pmatrix} 1 & c \\ c & \tau^2 \end{pmatrix},\quad
   c = \frac{1}{1+\bar d},\quad
   \tau^2 = \frac{1 + \bar d\,(\mu^2(1-\alpha^2) + 1)}{(1+\bar d)^2},$$
   and the margin is
   $$m_{\mathrm{graph}}^2(k) = \frac{\mu^2}{2}\, v^\top M^{-1} v \cdot \varphi(k),\quad
   v = \begin{pmatrix} 1 \\ \alpha_{\mathrm{eff}}\end{pmatrix},\quad
   \varphi(k) = \frac{2\mu^2}{2\mu^2 + 2\mu^2/k + 2d/k + d/k^2}.$$
   The reference structure gain is
   $\Delta_{\mathrm{ref}}(\alpha, k) = A_C(m_{\mathrm{graph}}(k)) - A_C(m_{\mathrm{feat}}(k))$.

**Proof.** (1) With $x = \mu_c + \varepsilon$ and $\hat\mu_c = \mu_c + \bar\varepsilon_c$,
the bias-corrected score difference expands into five zero-mean terms:
$\langle \mu_c, \bar\varepsilon_c - \bar\varepsilon_{c'}\rangle$ (variance
$2\mu^2/k$), $\langle \varepsilon, \mu_c - \mu_{c'}\rangle$ (variance $L^2$),
$\langle \varepsilon, \bar\varepsilon_c - \bar\varepsilon_{c'}\rangle$
(variance $2d\sigma^2/k$), $-\langle \mu_c, \bar\varepsilon_c\rangle + \langle \mu_{c'}, \bar\varepsilon_{c'}\rangle$
(variance $2\mu^2/k$) and
$-\tfrac12\|\bar\varepsilon_c\|^2 + \tfrac12\|\bar\varepsilon_{c'}\|^2$
(variance $d\sigma^4/k^2$). The only non-zero covariance is between the first
and fourth terms, $-\mu^2/k$. Summing gives $V(k)$. The mean is
$\langle \mu_c, \mu_c - \mu_{c'}\rangle = m_0$ because the quadratic bias terms
have zero mean. (2) The mean of $\bar x_i$ given $c_i = c$ is
$\alpha_{\mathrm{eff}}\mu_c$ up to a class-independent constant (Proposition 1
with self-loops), and its variance follows from the independent neighbour
draws; the optimal linear score in $(x, \bar x)$ is $M^{-1}(\Delta, \alpha_{\mathrm{eff}}\Delta)$,
whose standardized mean is the Mahalanobis distance divided by two. The
finite-context attenuation $\varphi(k)$ is the ratio of the known-mean to the
finite-context feature variance, applied to both blocks. $\square$

**Remark 3.1 (multi-class penalty).** For a regular simplex,
$V(k) = L^2\,[1 + \frac{C-1}{kC} + \frac{d(C-1)}{kC\mu^2} + \frac{d}{k^2L^2}]$,
so the finite-context attenuation is governed by $(C-1)/k$: the same $k$ is
much less sufficient when there are many classes. This is the quantity behind
the empirical trigger region $C \ge 3$, $2 \le k \le 5$ of F2R/F2R-CV.

**Remark 3.2 (non-monotone gain in $k$).** $\Delta_{\mathrm{ref}}$ is not
monotone in $k$: when the feature signal is weak ($s$ small), the feature-only
accuracy falls faster with $k$ than the graph accuracy, so the reference gain
grows as $k$ decreases (structure substitutes for labels); the gain is bounded
above by the accuracy ceiling.

**Remark 3.3 (accuracy of the reference).** $A_C(m)$ is exact for known means.
For plug-in prototypes the $C-1$ margins share the estimation noise of the
prototypes, so their joint law is not exactly equicorrelated Gaussian; the
closed form is an accurate approximation (Monte Carlo deviation $\le 2$ pp in
the regime of E11).

## Proposition 4 (Brier-optimal mixture and the fusion rule)

Let $p_E, p_L \in \Delta^{C-1}$ be the posterior vectors of two predictors for
a query with one-hot label $e$, and $p_\lambda = (1-\lambda)p_E + \lambda p_L$.
The Brier risk $R(\lambda) = \mathbb{E}\|p_\lambda - e\|^2$ is a convex
quadratic in $\lambda$ and is minimized at

$$\lambda^\star = \frac{\langle e - p_E,\; p_L - p_E\rangle}{\|p_L - p_E\|^2},$$

with $R(\lambda^\star) < R(0)$ if and only if $\langle e - p_E, p_L - p_E\rangle > 0$.
The plug-in estimator that replaces the expectation by the average over
out-of-fold predictions of a stratified split of the context is consistent, and
the rule

> fuse with $\lambda = \mathrm{clip}(\hat\lambda^\star, 0, 1)$ if and only if
> $\hat\lambda^\star > 0$; otherwise keep $p_E$

requires neither a hand-set trigger nor a grid of $\lambda$ values.

**Proof.** $\|p_\lambda - e\|^2 = \|p_E - e\|^2 + 2\lambda\langle p_E - e, p_L - p_E\rangle + \lambda^2\|p_L - p_E\|^2$;
setting the derivative to zero gives $\lambda^\star$; $R(\lambda^\star) - R(0) = -\langle e - p_E, p_L - p_E\rangle^2/\|p_L - p_E\|^2 \le 0$,
with equality iff the inner product vanishes. $\square$

**Interpretation.** $\lambda^\star > 0$ iff the LP correction $p_L - p_E$ is
positively aligned with the Ephris residual $e - p_E$: LP is informative
exactly where the in-context predictor errs. In the CSBM, the residual is large
when the prototype estimate is poor (small $k$, large $C$, Remark 3.1) and
small when the features are strong; $p_L$ is informative when $h_{\mathrm{feat}}$
is large. The sign condition therefore reproduces the qualitative content of
the E8 trigger, but with an estimable scalar instead of three thresholds, and
the magnitude $\lambda^\star$ replaces the grid $\{0, 0.25, 0.5, 0.75, 1\}$.

## Numerical verification

- **Variance formula (Prop 3.1).** Monte Carlo with $C=3$, $d=10$, $s=1$,
  $k \in \{1,3,5,10,20\}$, $2\times 10^5$ draws: empirical variance of $D_{c'}$
  divided by $V(k)$ is 0.994, 0.996, 0.998, 0.997, 1.004.
- **CSBM grid (E11).** See `outputs/e11_theory_v3.md` for the gain-prediction
  statistics by $k$, the efficiency gap by $(C, k)$ and the equivalent sample
  size $k_{\mathrm{eff}}/k$.
- **Fusion rule (E12).** See `outputs/e12_plugin_fusion.json` and the v3
  manuscript Section 8.
