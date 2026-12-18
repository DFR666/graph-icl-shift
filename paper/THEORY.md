# Theoretical results (E9)

This note contains the formal statements and proofs behind the structural
discriminant used in Section 4 of the manuscript. Numerical verification is in
`scripts/e9_theory_check.py` (output `outputs/e9_theory_check.json`).

## Setup

Consider a contextual stochastic block model (CSBM) with $C \ge 2$ classes of
equal size. Class means $\mu_1, \dots, \mu_C \in \mathbb{R}^d$ form a regular
simplex with scale $\mu > 0$:

$$\|\mu_c\| = \mu, \qquad \langle \mu_c, \mu_{c'} \rangle = -\frac{\mu^2}{C-1} \quad (c \neq c'),$$

so that $\sum_{c=1}^C \mu_c = 0$. Each node $i$ of class $c_i$ has features
$x_i = \mu_{c_i} + \varepsilon_i$ with $\varepsilon_i \sim \mathcal{N}(0, \sigma^2 I_d)$,
and its neighbors' classes are drawn independently from
$P(c' \mid c_i = c) = h$ if $c' = c$ and $(1-h)/(C-1)$ otherwise, where
$h \in [0,1]$ is the edge homophily. Write $\bar x_i$ for the mean feature of
the neighbors of $i$.

## Proposition 1 (neighbor-mean discriminant)

$$\mathbb{E}[\bar x_i \mid c_i = c] = \alpha \, \mu_c, \qquad \alpha = \frac{C h - 1}{C - 1}.$$

In particular, the neighbor mean carries a class-discriminative component if
and only if $h \neq 1/C$; the component vanishes at $h = 1/C$, changes sign
there, and equals $2h - 1$ for $C = 2$.

**Proof.** By linearity and the neighbor-class distribution,
$\mathbb{E}[\bar x_i \mid c_i = c] = h \mu_c + \frac{1-h}{C-1}\sum_{c' \neq c}\mu_{c'}$.
Using $\sum_{c' \neq c}\mu_{c'} = -\mu_c$ from $\sum_{c'}\mu_{c'} = 0$ gives
$\big(h - \frac{1-h}{C-1}\big)\mu_c = \frac{Ch-1}{C-1}\mu_c$. $\square$

## Proposition 2 (structure gain is monotone in $|\alpha|$)

Assume in addition that, given the class, $x_i \mid c \sim \mathcal{N}(\mu_c, \sigma^2 I_d)$
and $\bar x_i \mid c \sim \mathcal{N}(\alpha \mu_c, \tau^2 I_d)$ are independent.
For $r > 0$ let $A_C(r)$ be the Bayes accuracy of classifying a single
observation $T \sim \mathcal{N}(\mu_c, r^{-2} I_d)$ into $C$ classes with
simplex means, and define the effective signal-to-noise ratio

$$r(\alpha) = \mu \sqrt{\frac{1}{\sigma^2} + \frac{\alpha^2}{\tau^2}}.$$

Then:

1. the Bayes classifier that uses $(x_i, \bar x_i)$ has accuracy $A_C(r(\alpha))$;
2. $A_C$ is strictly increasing in $r$;
3. the structure gain $\Delta(\alpha) = A_C(r(\alpha)) - A_C(\mu/\sigma)$ satisfies
   $\Delta(\alpha) \ge 0$, with $\Delta(\alpha) = 0$ if and only if $\alpha = 0$,
   and $\Delta$ is strictly increasing in $|\alpha|$.

**Proof.** (1) The log-likelihood of class $c$ given $(x, \bar x)$ is, up to a
constant independent of $c$,
$\frac{1}{\sigma^2}\langle x, \mu_c\rangle + \frac{\alpha}{\tau^2}\langle \bar x, \mu_c\rangle - \frac{1+\alpha^2}{2\sigma^2}\|\mu_c\|^2$,
so $(x, \bar x)$ enters the likelihood only through the sufficient statistic
$T = x/\sigma^2 + \alpha \bar x/\tau^2$. Given $c$, $T \sim \mathcal{N}(s \mu_c, s I_d)$
with $s = 1/\sigma^2 + \alpha^2/\tau^2$. Dividing by $s$ yields an observation
with mean $\mu_c$ and noise variance $1/s$, i.e. SNR $\mu \sqrt{s} = r(\alpha)$,
hence Bayes accuracy $A_C(r(\alpha))$.

(2) Let $r_1 < r_2$. An observation $T_1 \sim \mathcal{N}(\mu_c, r_1^{-2} I)$ can be
written as $T_1 = (r_1/r_2) T_2 + \xi$ with $T_2 \sim \mathcal{N}(\mu_c, r_2^{-2}I)$ and
$\xi \sim \mathcal{N}(0, (r_1^{-2} - r_2^{-2}) I)$ independent of $T_2$. Hence any
decision rule applied to $T_1$ can be applied to the same function of $T_2$,
so $A_C(r_2) \ge A_C(r_1)$. For strictness, write $T = \mu_c + r^{-1} Z$ with
$Z \sim \mathcal{N}(0, I)$ and let
$W_{c'} = \langle Z, \mu_c - \mu_{c'}\rangle / (\mu \sqrt{2C/(C-1)})$ for $c' \neq c$.
The Bayes rule is correct if and only if
$\langle T, \mu_c - \mu_{c'}\rangle > 0$ for all $c' \neq c$, i.e.
$W_{c'} > -r\sqrt{C/(2(C-1))}$ for all $c' \neq c$. Since $(W_{c'})$ is a centred
Gaussian vector with full support on $\mathbb{R}^{C-1}$ and the events
$\{W_{c'} > -t \ \forall c' \neq c\}$ are strictly nested as $t$ grows, their
probability is strictly increasing in $r$.

(3) $r(\alpha)^2 = \mu^2/\sigma^2 + \alpha^2 \mu^2/\tau^2$ is strictly increasing in
$|\alpha|$, so by (2) $A_C(r(\alpha))$ is strictly increasing in $|\alpha|$; at
$\alpha = 0$ we have $r = \mu/\sigma$ and $\Delta(0) = 0$; for $\alpha \neq 0$,
$r(\alpha) > \mu/\sigma$ and $\Delta(\alpha) > 0$. $\square$

**Corollary.** Since $\alpha = (Ch-1)/(C-1)$: (i) for $C = 2$, $\alpha = 2h-1$ and
the structure gain depends on $h$ only through $|2h-1|$, so it is symmetric
about $h = 1/2$; (ii) for $C \ge 3$, the gain is non-monotone in $h$ with a
minimum at $h = 1/C$; (iii) across $(C, h)$ settings the gain is ordered by
$|\alpha| = |Ch-1|/(C-1)$, which is the discriminant used in the empirical
analysis. Proposition 2 concerns the population Bayes gain; the empirical
accuracy of a finite-capacity model on a finite context is a noisy, monotone
transform of it, which is why the correlation in E2/E3 is strong within
graphs but not one across graphs with different $C$ and feature geometry.

## Numerical verification

`scripts/e9_theory_check.py` simulates the two propositions with
$C \in \{2, 3, 5\}$, $\mu = 1$, $d = 16$:

- Proposition 1: the Monte Carlo mean neighbor feature has cosine $\pm 1$ with
  $\mu_c$ and norm ratio equal to $|\alpha|$ (e.g. $C = 3$, $h = 0.7$:
  $\alpha = 0.55$, observed ratio 0.549).
- Proposition 2 ($\sigma = 1$, $\tau = 0.5$, $n = 10^6$ samples per point):
  accuracy is monotone in $|\alpha|$ for all three $C$; for $C = 2$ the values at
  $h$ and $1-h$ coincide (e.g. 0.860/0.859 at $h = 0.4/0.6$, 0.941/0.941 at
  $h = 0.2/0.8$); the gain at $\alpha = 0$ is within Monte Carlo noise
  ($|\Delta| \le 0.0011$).
