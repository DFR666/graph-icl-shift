### 7.1 Design and the L1 result

The shift suite applies sixteen perturbations in six families to four graphs (Cora, Cornell, Texas, Wisconsin) with three seeds: 64 shifted cells. Ephris and LP come from the original shift run; the supervised baselines are the hardened ones of Section 3.2, with hyperparameters selected by cross-validation on the clean graph and not re-tuned per shift. The full per-family tables are in Appendix Tables B8 and B9.

Under the official L1 inputs Ephris attains the best or tied accuracy in 48 of 64 shifted cells (46 strictly best, 2 ties), with a paired margin of +1.79 pp over the best hardened baseline (n = 192 pairs, 95% CI [+0.60, +2.94], 124 wins, 55 losses, p = 3 x 10^-6; Table 4 reports the per-baseline margins). Its mean accuracy over the 64 cells is 79.58%, against 73.40% for H2GCN, 71.36% for GraphSAGE, 68.64% for the MLP, 68.28% for GPRGNN, 55.97% for APPNP and 47.34% for LP, and its ECE is lower by 0.0351 (p < 10^-4). Under the earlier fixed-protocol baselines the count was 53 of 64 with a margin of +5.35 pp, so hardening the baselines removes more than half of the apparent advantage. The family decomposition (Table 6, columns "L1") shows where the remaining margin sits: +2.80 pp on homophily cells, +6.06 pp under feature noise, +2.64 pp under the query prior, +6.42 pp under context imbalance, +4.38 pp on degree strata, and -3.95 pp on the budget family, which is the main failure mode.

**Table 4.** Paired statistics under shift (64 cells x 3 seeds): Ephris minus baseline.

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

Note: paired over the 192 (cell, seed) records of the 64-cell shift suite; positive values favour Ephris. The last row compares Ephris with the strongest baseline of each cell. The per-family breakdown of the last row is in Table 6.

### 7.2 The L1 artifact: an L2 rerun of the full suite

The feature-noise gap has an uncomfortable explanation. The official protocol row-normalizes features to unit L1 norm; when isotropic Gaussian noise is added, the row norm grows with the noise variance, so dividing by the L1 norm shrinks the signal along with the noise and amplifies the relative noise level. Ephris, which receives raw features, is unaffected. A first control on the noise family showed that under L2 normalization GCN loses only 2.14 pp at 2 dB instead of 18.88 pp, GraphSAGE 4.87 pp instead of 13.63 pp, and the MLP 6.78 pp instead of 26.11 pp (Fig. 3; Appendix Table B10).

![](outputs/figures/fig5_v2_noise_control.png)

**Fig. 3.** Normalization control for feature noise on Cora: GCN, GraphSAGE, and MLP under L1, L2, z-score, and PCA-128 input normalization, with Ephris and GILT for reference.

The natural question is whether the artifact is confined to the noise family. We therefore reran the whole 64-cell suite for the seven feature-based baselines (GCN, GAT, GraphSAGE, APPNP, GPRGNN, H2GCN, MLP) with row-L2-normalized inputs, re-selecting hyperparameters by three-fold cross-validation on the clean graph under L2 inputs with the same protocol (84 tuning records, 1,428 shifted records, no errors). Every baseline gains (Table 5): GraphSAGE +3.08 pp (95% CI [+2.32, +3.85]), APPNP +2.75 ([+1.30, +4.26]), GPRGNN +3.41 ([+2.50, +4.33]), H2GCN +2.20 ([+1.26, +3.12]) and the MLP +4.78 ([+3.57, +6.12]); GCN reaches 59.61% against 58.30% for its fixed-protocol L1 row (no hardened L1 run of GCN exists under shift, so this pair is not symmetric; every other baseline is compared under the same hardened protocol on both sides). The gap to the best baseline therefore collapses: from +2.34 pp to +0.11 pp by cell mean (median +1.07 pp), from 48 to 41 of 64 cells where Ephris is best or tied, and from +1.79 pp to -0.78 pp paired (95% CI [-1.89, +0.25], 95 wins, 80 losses, p = 0.27). The family decomposition (Table 6, Fig. 4) is informative. The noise-family gap falls from +6.06 to +2.10 pp, but the mean over the 48 non-noise cells falls from +1.10 to -0.55 pp, the homophily gap from +2.80 to +1.64 pp, the query-prior gap from +2.64 to +1.73 pp, and the budget gap widens from -3.95 to -6.57 pp; only context imbalance (+4.90 pp) and degree (+3.25 pp) remain clearly in Ephris's favour. In other words, the L1 protocol accounts not only for the apparent noise robustness of graph ICL but for most of its overall margin over tuned GNNs on this suite.

![](outputs/figures/fig12_v5_l1l2.png)

**Fig. 4.** The L1 artifact. Left: Ephris minus the best baseline by shift family under L1 and L2 inputs (64 shifted cells). Right: L2 minus L1 accuracy of each baseline on the same cells, with 95% CI.

**Table 5.** Per-method accuracy and ECE under L1 and L2 inputs (64 shifted cells, 3 seeds).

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

Note: the L2 rerun uses row-L2-normalized inputs for the seven feature-based baselines, with hyperparameters re-selected by three-fold cross-validation on the clean graph under L2 inputs (84 tuning records), 200 full-batch epochs and 1,428 shifted records. LP uses labels and edges only and Ephris uses raw features, so neither changes. *GCN L1 is the fixed-protocol row (no hardened L1 run under shift); its L2 row uses the same cross-validation protocol as the other baselines. The L2 - L1 column is paired over 192 (cell, seed) records. The per-family decomposition and the Ephris - best-baseline gaps are in Table 6.

### 7.3 Calibration

Under L1 inputs Ephris has lower ECE than every hardened baseline over the 64 cells (0.0970 against 0.1303 for H2GCN, 0.1338 for GraphSAGE, 0.1486 for GPRGNN, 0.1533 for the MLP, 0.1774 for LP and 0.1872 for APPNP), and the paired ECE reduction is 0.033 to 0.090 (all p < 10^-4). The per-family gaps show where calibration fails: degree top-25 (+0.076), budget k = 1 (+0.099) and budget k = 3 (+0.073); feature noise and homophily change ECE by at most 0.012 for Ephris. Under L2 inputs the mean ECE over the 64 cells is 0.0970 for Ephris against 0.1054 for the MLP, 0.1133 for GraphSAGE, 0.1389 for H2GCN, 0.1538 for GPRGNN, 0.2014 for APPNP and 0.2232 for GCN, but the ECE gap vanishes in the paired comparison (-0.0001, p = 0.96), and the best L2 baseline has lower ECE than Ephris in the homophily (0.0731 against 0.0761), query-prior (0.0729 against 0.0777) and degree (0.1076 against 0.1347) families. Graph ICL is therefore well calibrated on average, but its confidence is not reliable when the query set is degree-biased or the context is minimal, and the calibration advantage over tuned baselines is partly an L1 effect as well.

### 7.4 What the stress test establishes

Graph ICL is not fragile under structural shift in general, but its advantage over tuned GNNs is smaller than the L1 protocol suggests. Under L1 inputs it is best or tied in 48 of 64 shifted cells; under L2 inputs the margin is +0.11 pp by cell mean (41 of 64; paired -0.78 pp), with a clear edge only on context imbalance and degree shift and a clear deficit on small budgets. Its degradation under shift is predictable from the discriminant and the context size: it fails when the context is too small to estimate class-conditional structure on a multi-class graph (the budget family), when the context class ratio reverses the query prior on a binary graph (Reed98 with a 20:1 ratio), and for calibration when queries are high-degree or the context is minimal. That boundary is the target for the training-free corrections studied next.

**Table 6.** Ephris against the best baseline by shift family under L1 and L2 inputs (64 shifted cells, 3 seeds).

| family | n | Ephris | best L1 | gap L1 (pp) | best L2 | gap L2 (pp) | Ephris ECE | best L1 ECE | best L2 ECE |
|---|---|---|---|---|---|---|---|---|---|
| homophily | 16 | 85.93 | 83.12 | +2.80 | 84.29 | +1.64 | 0.0761 | 0.1103 | 0.0731 |
| feature noise | 16 | 85.63 | 79.57 | +6.06 | 83.53 | +2.10 | 0.0759 | 0.1320 | 0.0939 |
| query prior | 4 | 89.74 | 87.09 | +2.64 | 88.01 | +1.73 | 0.0777 | 0.0958 | 0.0729 |
| context imbalance | 4 | 81.79 | 75.36 | +6.42 | 76.89 | +4.90 | 0.0759 | 0.0941 | 0.1449 |
| degree | 8 | 89.41 | 85.03 | +4.38 | 86.15 | +3.25 | 0.1347 | 0.1646 | 0.1076 |
| budget | 16 | 59.18 | 63.13 | -3.95 | 65.75 | -6.57 | 0.1301 | 0.1773 | 0.1209 |
| all 64 (cell mean) | 64 | 79.58 | 77.24 | +2.34 | 79.47 | +0.11 | 0.0970 | 0.1303 | 0.1054 |

Note: best L1 is the best hardened baseline per cell under the official L1 inputs (Ephris and LP unchanged); best L2 is the best baseline under row-L2-normalized inputs (seven feature-based baselines with hyperparameters re-selected under L2, 1,428 records). Paired over 192 (cell, seed) records, Ephris - best baseline is +1.79 pp under L1 and -0.78 pp under L2 (Table 4). Per-method averages are in Table 5; the per-family shift breakdown is Appendix Table B8.
