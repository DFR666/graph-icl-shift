"""Assemble paper/DRAFT_V4.md from DRAFT_V3.md and the v4 insertions.

Edits: new title and abstract, signed-law paragraph and contributions in the
introduction, new Section 4.3 (Propositions 4-5), the Brier proposition is
renumbered to Proposition 6, new Section 5.4 (signed harm region), a paragraph
in Section 8.4 connecting the trigger to the signed law, a discussion
paragraph, a limitation item, a revised conclusion, and the Fig. 10 caption.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
PARTS = os.path.join(PAPER, "v4_parts")


def load(name):
    return open(os.path.join(PARTS, name), encoding="utf-8").read().strip()


def main():
    s = open(os.path.join(PAPER, "DRAFT_V3.md"), encoding="utf-8").read()

    # 0. section headings
    s = s.replace("## 4. A Finite-Context Theory of Graph Structure in In-Context Learning",
                  "## 4. A Signed Finite-Context Theory of Graph Structure in In-Context Learning", 1)
    s = s.replace("## 5. Synthetic Evidence: The Discriminant and the Finite-Context Law",
                  "## 5. Synthetic Evidence: The Discriminant, the Signed Boundary, and the Efficiency Factor", 1)

    # 1. title
    old_title = "# When Does Graph Structure Help Graph In-Context Learning? A Finite-Context Law and a Principled Fusion Rule"
    new_title = "# When Does Graph Structure Hurt Graph In-Context Learning? A Semi-Empirical Signed Boundary and a Principled Fusion Rule"
    assert old_title in s
    s = s.replace(old_title, new_title, 1)

    # 2. abstract
    a0 = s.find("## Abstract")
    a1 = s.find("**Keywords:**", a0)
    assert a0 > 0 and a1 > a0
    s = s[:a0] + "## Abstract\n\n" + load("abstract.md") + "\n\n" + s[a1:]

    # 3. signed-law paragraph in the introduction
    key = "Structure substitutes for labels when the context is small, and that is where a training-free correction has something to correct."
    assert key in s
    signed_par = (
        "\n\n**A signed boundary: structure can hurt.** The reference of Proposition 3 is sign-adaptive and "
        "therefore non-negative, but the pretrained model is not: its propagation is learned on "
        "homophilous pretraining graphs. Propositions 4 and 5 model this prior-locked propagator: the graph "
        "hurts when the neighbor signal is anti-aligned (alpha < 0) and the context is too small to "
        "identify the sign, and with finite context the effective weight stays anti-aligned until the "
        "context exceeds k* = k_0 ln(1 + b_0/|b*|). The 3000-run grid confirms the prediction: structure "
        "loses to its own no-edge control in 61% of the cells with alpha < 0 and k <= 5 (mean -2.95 pp), "
        "against 4% of the same cells at k >= 10 (+3.97 pp). On that grid the boundary is well "
        "approximated by the semi-empirical line k* = 3.75 - 3.25 alpha, fitted with two constants, which "
        "reproduces the observed sign in 173 of 200 cells in sample (125 of 132 with |gain| >= 2 pp) and "
        "transfers to held-out signal scale and class count at 81-84%. An inversion of the observed "
        "accuracy locates the mechanism: at small k the effective neighbor weight has the wrong sign "
        "relative to the sign-adaptive optimum, and it is corrected later when alpha < 0. Out of sample, "
        "on an independent grid with new seeds, budgets and class counts, the fixed boundary predicts "
        "312 of 360 signs (86.7%, against 83.1% for always predicting a gain; 237 of 247 with "
        "|gain| >= 2 pp; on the 61 harmful cells recall 54.1%, MCC 0.509)."
    )
    s = s.replace(key, key + signed_par, 1)

    # 4. contributions
    c0 = s.find("**Contributions.**")
    c1 = s.find("\n\n", c0)
    assert c0 > 0 and c1 > c0
    contributions = (
        "**Contributions.** First, we give a finite-context theory of graph ICL: two first-moment "
        "propositions for the discriminant alpha (Propositions 1 and 2), a finite-context proposition that "
        "adds the prototype-estimation variance V(k) and the (C - 1)/k penalty (Proposition 3), two "
        "propositions that model a prior-locked propagator and give the sign boundary "
        "k* = k_0 ln(1 + b_0/|b*|) (Propositions 4 and 5), and a Brier-optimal fusion proposition with a "
        "closed-form weight and an automatic fusion test (Proposition 6) (Section 4). Second, we test the "
        "theory on a 3000-run CSBM grid: the sign-adaptive reference is quantitative for k >= 10 and fails "
        "for k <= 5, the semi-empirical line k* = 3.75 - 3.25 alpha (two constants fitted on the grid) "
        "reproduces the observed sign in 173 of 200 cells in sample (125 of 132 with |gain| >= 2 pp), and "
        "the harm region alpha < 0 with small k is where the feature-channel headroom that edges can fill "
        "is largest; out of sample, with the constants fixed, the boundary predicts 312 of 360 signs on an "
        "independent grid with new seeds, budgets and class counts (Section 5.4). Third, we provide a hardened stress test "
        "over seven graphs, eight baselines, and six shift families, with paired statistics and a "
        "normalization control (Sections 6 and 7). Fourth, we derive and evaluate a training-free fusion "
        "rule from Proposition 6, compare it with the cross-validated grid rule on six graphs with held-out "
        "seeds, and test its transfer to a second backbone (Section 8)."
    )
    s = s[:c0] + contributions + s[c1:]

    # 5. renumber the Brier proposition before inserting the new Propositions 4-5
    n4 = s.count("Proposition 4")
    s = s.replace("Proposition 4", "Proposition 6")
    print("renumbered Brier proposition occurrences:", n4)

    # 6. section 4 intro
    old4 = ("This section develops the theory in three steps. Section 4.1 states the first-moment discriminant "
            "of a known-mean CSBM. Section 4.2 adds the finite context and derives the variance of a plug-in "
            "prototype classifier, which yields a closed-form reference for the structure gain as a function "
            "of the homophily h, the number of classes C, and the budget k. Section 4.3 derives the fusion "
            "weight that a training-free correction should use, given two posteriors and a context from "
            "which to estimate it.")
    new4 = ("This section develops the theory in four steps. Section 4.1 states the first-moment discriminant "
            "of a known-mean CSBM. Section 4.2 adds the finite context and derives the variance of a plug-in "
            "prototype classifier, which yields a closed-form sign-adaptive reference for the structure gain "
            "as a function of the homophily h, the number of classes C, and the budget k. Section 4.3 models "
            "the pretrained predictor as a prior-locked propagator and derives the boundary at which its gain "
            "changes sign. Section 4.4 derives the fusion weight that a training-free correction should use, "
            "given two posteriors and a context from which to estimate it.")
    assert old4 in s
    s = s.replace(old4, new4, 1)

    # 7. insert Section 4.3 and rename the fusion subsection to 4.4
    h43 = "### 4.3 Brier-optimal fusion and the plug-in rule"
    assert h43 in s
    s = s.replace(h43, load("s4_3.md") + "\n\n### 4.4 Brier-optimal fusion and the plug-in rule", 1)

    # 8. section 5 intro
    old5 = ("We test the propositions in the order in which they were stated: first the discriminant on CSBM "
            "grids with a fixed budget, then the finite-context law on a full (C, k, h, s) grid, and finally "
            "the efficiency factor that connects the law to the correction studied in Section 8.")
    new5 = ("We test the propositions in the order in which they were stated: first the discriminant on CSBM "
            "grids with a fixed budget, then the finite-context law on a full (C, k, h, s) grid, then the "
            "signed harm region and its boundary, and finally the efficiency factor that connects the law to "
            "the correction studied in Section 8.")
    assert old5 in s
    s = s.replace(old5, new5, 1)

    # 9. insert Section 5.4 and renumber the old 5.4 to 5.5
    h54 = "### 5.4 What the synthetic evidence establishes"
    assert h54 in s
    s = s.replace(h54, load("s5_4.md") + "\n\n### 5.5 What the synthetic evidence establishes", 1)

    old_s = ("Three statements are established by Sections 5.1 to 5.3. First, the first-moment discriminant of "
             "Propositions 1 and 2 is confirmed: the structure gain is non-monotone in h, vanishes at the grid "
             "point closest to 1/C, and is monotone in |alpha| within each C. Second, the finite-context term "
             "of Proposition 3 is confirmed quantitatively for k >= 10 (Spearman 0.966, MAE 3.64 pp) and "
             "fails for k <= 5 (Spearman 0.251, MAE 8.84 pp), so the law has a boundary that is itself "
             "predicted by the (C - 1)/k penalty. Third, the in-context efficiency gap is largest in the "
             "failing regime, which identifies low context as the place where the graph can substitute for "
             "labels and where a training-free correction has something to correct.")
    new_s = ("Four statements are established by Sections 5.1 to 5.4. First, the first-moment discriminant of "
             "Propositions 1 and 2 is confirmed: the structure gain is non-monotone in h, vanishes at the grid "
             "point closest to 1/C, and is monotone in |alpha| within each C. Second, the finite-context term "
             "of Proposition 3 is confirmed quantitatively for k >= 10 (Spearman 0.966, MAE 3.64 pp) and "
             "fails for k <= 5 (Spearman 0.251, MAE 8.84 pp), so the reference has a boundary that is itself "
             "predicted by the (C - 1)/k penalty. Third, the sign of the gain follows the semi-empirical "
             "boundary: with two constants fitted on the grid, the line k* = 3.75 - 3.25 alpha reproduces "
             "the observed sign in 173 of 200 cells in sample (125 of 132 with |gain| >= 2 pp), and the "
             "harm region alpha < 0 with k <= 5 is where structure loses to its own no-edge control (61% of "
             "cells, mean -2.95 pp, against 4% at k >= 10). Fourth, the in-context "
             "efficiency gap is largest in the failing regime, which identifies low context as the place "
             "where the graph can substitute for labels and where a training-free correction has something "
             "to correct.")
    assert old_s in s
    s = s.replace(old_s, new_s, 1)

    # 10. paragraph linking the trigger region to the signed law
    h85 = "### 8.5 From a grid to a rule: the Brier-optimal plug-in fusion"
    assert h85 in s
    s8 = (
        "**The trigger region through the signed boundary.** The trigger of F2R and F2R-CV was fixed a priori from "
        "observable quantities: a small context (2 <= k_hat <= 5), at least three classes, and a feature "
        "homophily ratio h_feat >= 1.5. Proposition 4 explains why these conditions select a useful region. A "
        "high feature homophily is a label-free proxy for alpha > 0, and a small k places the predictor below "
        "or near the signed boundary of Proposition 5, where the graph channel is weak or anti-aligned and the "
        "backbone under-uses the structure; label propagation, which is not prior-locked, can then add what "
        "the context cannot estimate. When h_feat is low, as on the three WebKB graphs (1.04 to 1.13), alpha "
        "is small or negative, the graph channel is in its harm region, and fusing a weak propagation "
        "posterior cannot help. The E12 cells are consistent with this reading: across the 48 budget cells "
        "the accuracy gain of the plug-in rule over Ephris correlates with the observed graph homophily "
        "(Spearman 0.718), and it averages +13.2 pp in the 30 cells where the trigger fires against -0.58 pp "
        "in the 18 cells where it does not. Removing the graph instead of fusing does not help either: in a "
        "separate control on the WebKB graphs the no-edge variant of Ephris averages -2.13 pp against Ephris "
        "and wins in 6 of 18 cells, and on Cora and Citeseer it is far worse than Ephris (-11.9 pp and "
        "-6.7 pp, no wins in 20 cells). PubMed is the one exception: at the same low budgets the no-edge "
        "control is +0.62 pp over Ephris (7 of 10 cells), which is the graph with the highest feature "
        "homophily (h_feat = 3.80), where the harm region is thin; even there the no-edge control remains "
        "9.0 pp below label propagation (55.9 against 64.8; `outputs/e14_abstain.json`). Abstention "
        "from the graph is therefore not a free lunch; what the signed boundary supports is abstention from "
        "fusion, which the sign condition of Proposition 6 already provides."
    )
    s = s.replace(h85, s8 + "\n\n" + h85, 1)

    # 10b. context-size limit of the plug-in rule (E21, Reed98)
    anchor_85 = ("while it removes three hand-set thresholds and the five-point grid and improves calibration "
                 "on both splits.")
    assert anchor_85 in s
    s = s.replace(anchor_85, anchor_85 + "\n\n" + (
        "**Context-size limit of the rule (E21: Reed98).** Reed98 is the seventh graph of the benchmark "
        "and was not used in any design step. It is binary (C = 2, h = 0.45, alpha = -0.10), so its "
        "budget cells have only 6 or 10 out-of-fold context nodes, the smallest in the study. On the six "
        "cells (k in {3, 5}, seeds 42/0/1; Table 14b; `outputs/e21_reed98.json`) the rule fires in all six, but the "
        "closed-form weight leaves the convex range in four (lambda_hat* = 1.17, 1.80, 2.36 and 2.99) and "
        "is clipped to 1, so the plug-in rule reduces to label propagation. The plug-in rule averages "
        "50.41% against 50.78% for Ephris (-0.37 pp, 95% CI [-5.14, +4.24], 4 wins and 2 losses, p = 1.0) "
        "and 50.56% for the grid rule, while calibration improves (ECE 0.1563 to 0.1234). The two large "
        "losses (-8.85 and -7.25 pp) are cells where label propagation alone reaches 47.6% and 44.9% and "
        "an estimate from 6 or 10 nodes cannot detect it. The failure boundary of the rule is therefore "
        "the size of the out-of-fold context rather than the graph: lambda_hat* is a ratio of two sample "
        "covariances with O(1/n_oof) noise. Even at n_oof >= 9 the rule is not risk-free: on the six graphs "
        "of Table 14 the smallest out-of-fold context is 9 (PubMed, C = 3, k = 3), lambda_hat* exceeds 1 in "
        "3 of 48 cells (maximum 1.17), and single-cell losses of up to 6.47 pp occur (Texas, k = 3, seed 0: "
        "64.12% against 57.65% at lambda_hat* = 0.42); the out-of-fold guard of Section 8.5 abstains on "
        "that cell and restores the Ephris accuracy."
    ), 1)

    # 10c. per-query adaptive weight (E22, R2)
    anchor_22 = "that cell and restores the Ephris accuracy."
    assert anchor_22 in s
    s = s.replace(anchor_22, anchor_22 + "\n\n" + (
        "**Per-query weights (E22: R2).** Proposition 6 estimates one weight per cell. The Brier-optimal "
        "weight of a single query i is lambda_i = clip(<e_i - p_E,i, p_L,i - p_E,i>/||p_L,i - p_E,i||^2, 0, 1), "
        "which varies across queries: on the 48 cells, 47% of the out-of-fold nodes have lambda_i = 0 and "
        "36% have lambda_i = 1. With query labels this oracle weight gains +11.9 pp over the global plug-in "
        "rule (95% CI [+10.37, +13.65], 48 wins, 0 losses), and the headroom is present in every group "
        "(design +14.1, held-out +12.1, WebKB +9.5 pp; Table 14c), so the single scalar leaves per-query "
        "structure unused. A label-free mapping from query-time observables (LP confidence, entropies, "
        "||p_L - p_E||, argmax agreement, LP margin) to lambda_i, fitted on the 9 to 35 out-of-fold nodes "
        "of a cell, does not realise this headroom out of sample. A ridge regression gives +0.58 pp over "
        "the plug-in rule on the design seeds (p = 0.17), -0.62 pp on the held-out seeds and -5.19 pp on "
        "WebKB (p = 0.001); a three-bin rule on the LP margin gives +1.31 pp (p = 0.006), +0.30 pp and "
        "-2.60 pp (p = 0.001). Pooled over the 48 cells the bin rule is -0.41 pp (p = 0.87) and the ridge "
        "rule -1.88 pp (p = 0.08), and neither improves ECE (0.1072 for the global rule, 0.1153 and 0.1095 "
        "for ridge and bin). The oracle gap is therefore a limit of estimation rather than of the functional "
        "form: the mapping is fitted on fewer calibration nodes than it has parameters and does not transfer "
        "from the context to the queries. We keep the global plug-in rule as the deployed rule and read E22 "
        "as the per-query counterpart of the context-size limit in E21: the Brier weight is closed-form at "
        "the cell level and needs labels to be closed-form at the query level."
    ), 1)

    # 10d. large graph (E23, Coauthor-CS)
    anchor_23 = "the cell level and needs labels to be closed-form at the query level."
    assert anchor_23 in s
    s = s.replace(anchor_23, anchor_23 + "\n\n" + (
        "**Large graph (E23: Coauthor-CS).** Coauthor-CS (18,333 nodes, 6,805 features, 15 classes, "
        "homophily 0.808) is the only graph in the study large enough to test the rule at scale. Because "
        "15 classes exceed the 10-way head of the checkpoint, Ephris decodes with an eight-column ECOC "
        "codebook, so the six cells (k in {3, 5}, seeds 42/0/1; "
        "Table 14d; `outputs/e23_coauthor.json`) are run once each, with out-of-fold contexts of 45 and 75 "
        "nodes. The plug-in rule averages 84.51% against 84.31% for Ephris (+0.20 pp, 95% CI [0.00, +0.57], "
        "3 wins, 0 losses, p = 0.25), the grid rule 84.47% (+0.15 pp, 2 wins, 1 loss) and the NLL arm "
        "68.91%: lambda_nll leaves [0, 1] in all six cells and clipping sends it to pure label propagation "
        "in five and pure Ephris in one. The scalar is small and mostly abstains: lambda_hat* is 0.216, "
        "0.038 and 0.014 in the three cells where it is positive, and -0.070, -0.152 and -0.188 where it is "
        "negative and clipped to 0, so the rule never fuses more than 22% label propagation, never exceeds "
        "1, and never falls below Ephris. The abstentions are earned: out-of-fold accuracy is 57.8-66.7% "
        "for label propagation against 74.7-88.9% for Ephris, and the Brier weight reads that gap "
        "correctly. Calibration does not improve on this graph (ECE 0.1941 for Ephris, 0.2077 for the "
        "plug-in rule, 0.2408 for the grid rule), which fits the six-graph result that the calibration "
        "gain of the rule travels with a large fusion weight. With n_oof = 45 and 75 the weight also stays "
        "inside the convex range in all six cells, the counterpart of the Reed98 overshoot at n_oof = 6 "
        "and 10. Coauthor-CS therefore behaves like the citation graphs rather than like Reed98: the rule "
        "is safe, gains 0.2 pp on average, and its value at scale is that it decides not to fuse when "
        "label propagation is weaker than the backbone."
    ), 1)

    # 11. discussion paragraph after "A law with a boundary."
    key_d = "points to a second mechanism, denoising by aggregation, that a first-moment analysis does not capture."
    assert key_d in s
    disc = (
        "\n\n**A semi-empirical signed boundary.** The two regimes of Section 5.2 are a projection of a "
        "single boundary. Proposition 4 shows that a prior-locked propagator loses when the neighbor "
        "signal is anti-aligned (alpha < 0 and alpha^2 <= tau^2), and Proposition 5 gives the crossover "
        "k* = k_0 ln(1 + b_0/|b*|), which on the grid is well approximated by the empirical line "
        "k* = 3.75 - 3.25 alpha, fitted with two constants. The harm is not a small effect: structure loses "
        "to its own no-edge control in 61% of the cells with alpha < 0 and k <= 5, while the same cells at "
        "k >= 10 are positive in 96% of cases. The effective-weight inversion locates the mechanism: at "
        "small k the inferred weight has the wrong sign relative to the sign-adaptive optimum, and it is "
        "corrected later for alpha < 0 than for alpha > 0. Two consequences follow. For evaluation, graph "
        "ICL should be characterized by the sign of the discriminant and not only by its magnitude: "
        "alpha < 0 with a small context is a different regime from small |alpha|. For pretraining, the "
        "prior that helps on homophilous graphs is a liability on heterophilous graphs when the context is "
        "short, which suggests augmenting synthetic pretraining with anti-aligned graphs and short "
        "contexts. The boundary is not an artifact of the grid on which it was fitted: out of sample, on "
        "an independent 1440-run grid with new seeds, new budgets and new class counts, the fixed line "
        "predicts 312 of 360 signs (86.7%, against 83.1% for always predicting a gain; 237 of 247 with "
        "|gain| >= 2 pp; on the 61 harmful cells recall 54.1%, MCC 0.509)."
    )
    s = s.replace(key_d, key_d + disc, 1)

    # 12. limitation (vi) and (vii)
    key_l = "which would require pooling contexts from several graphs or a hierarchical prior over lambda."
    assert key_l in s
    lim = (
        " (viii) The signed boundary is semi-empirical: Proposition 5 fixes the functional form "
        "k* = k_0 ln(1 + b_0/|b*|) only under alpha < 0 and alpha^2 <= tau^2, and the line "
        "k* = 3.75 - 3.25 alpha is fitted on the E11 grid with two constants (in-sample sign agreement "
        "173/200). The cells with alpha^2 > tau^2 (for example C = 2, h = 0.1, alpha = -0.8, observed gain "
        "+13.8 and +14.8 pp at k = 10 and 20) lie outside the condition of Proposition 5 and are covered "
        "only by the empirical line. Out of sample, the transfer within E11 is 81-84% sign accuracy, and a "
        "fixed-boundary test on the independent E17 grid (new seeds, budgets and class counts) gives "
        "312/360 = 86.7% against 83.1% for always predicting a gain (237/247 with |gain| >= 2 pp; on the "
        "61 harmful cells recall 54.1%, MCC 0.509). A refit on E17 gives the same accuracy with a different "
        "slope (k_0 = 2.75, slope 6.25), so the level of the boundary is better identified than its slope, "
        "and the effective-weight inversion is model-based. The harm region has been tested on the CSBM "
        "grid (E11, E17) and, with the fixed constants, on six real graphs at k in {1, 3, 5, 10, 20} (E24: "
        "19/24 signs, 79.2%, against 75.0% for always predicting a gain; below the boundary on the "
        "heterophilous graphs the mean gain is +0.01 pp with 67% negative cells against +3.73 pp and none "
        "negative above it, p = 0.0088), where the harm is shallow (at most 1.9 pp against seed SD of 1.8 "
        "to 8.8 pp on the six negative cells) and the citation graphs were not run at k = 10, 20; alpha "
        "itself needs labels, and the label-free feature homophily ranks the six graphs in the same order "
        "(Spearman 0.903 over the 24 cells, 0.771 per graph) but is only a proxy for its sign (Section 8.4)."
    )
    lim7 = (
        " (ix) The plug-in rule of Proposition 6 is a small-sample estimate: lambda_hat* is a ratio of two "
        "out-of-fold sample covariances, and when the out-of-fold context is tiny the weight overshoots the "
        "convex range (on Reed98, C = 2, k in {3, 5}, n_oof in {6, 10}, lambda_hat* exceeds 1 in 4 of 6 "
        "cells and the mean gain is -0.37 pp; E21). On the six graphs of Table 14 the smallest out-of-fold "
        "context is 9 and single-cell losses of up to 6.47 pp occur, which the out-of-fold guard removes."
    )
    lim8 = (
        " (x) The per-query extension of Proposition 6 is closed-form only with query labels: label-free "
        "mappings fitted on the 9 to 35 out-of-fold nodes of a cell do not improve on the global weight "
        "(ridge -1.88 pp, bin -0.41 pp pooled over 48 cells; E22), so the oracle headroom of +11.9 pp "
        "remains unrealised."
    )
    lim9 = (
        " (xi) The large-graph test (E23: Coauthor-CS, 15 classes) covers six cells at k in {3, 5} with "
        "three seeds and one run per cell, because the eight-column ECOC decoder makes each cell expensive; "
        "there the plug-in rule is safe (never below Ephris, +0.20 pp, 3 wins and 0 losses) and abstains "
        "in three cells, but it does not lower ECE (0.2077 against 0.1941 for Ephris)."
    )
    lim10 = (
        " (xii) The evidence base is narrow in several respects: the only backbone that is competitive "
        "throughout is Ephris (GILT is weaker, reproduces the published numbers only partly, and collapses "
        "on WebKB); the baselines are trained from scratch on the 9 to 21 context nodes; the shift suite "
        "covers four graphs, two of which (Cornell, Texas) have 183 nodes and an accuracy granularity of "
        "0.55 pp; the F2R-CV gain of +10.06 pp rests on six triggered cells (18 records) whose trigger "
        "region was identified in the same budget cells; and the paired tests are reported without "
        "family-wise correction."
    )
    s = s.replace(key_l, key_l + lim + lim7 + lim8 + lim9 + lim10, 1)

    # 13. conclusion
    old_c1 = ("Proposition 3 adds the prototype-estimation variance V(k) = L^2 + 2 mu^2/k + 2 d/k + d/k^2 and "
              "predicts the gain of the graph over features with no free parameter; Proposition 6 gives the "
              "Brier-optimal fusion weight lambda* and the condition lambda* > 0 under which fusing beats not "
              "fusing.")
    new_c1 = ("Proposition 3 adds the prototype-estimation variance V(k) = L^2 + 2 mu^2/k + 2 d/k + d/k^2 and "
              "predicts the gain of the graph over features with no free parameter; Proposition 4 shows that a "
              "prior-locked positive propagator loses whenever alpha < 0 and alpha^2 <= tau^2 (and, when "
              "alpha^2 > tau^2, below a threshold weight), Proposition 5 gives the functional form of the "
              "sign boundary, which on the CSBM grid is well approximated by the empirical line "
              "k* = 3.75 - 3.25 alpha (two fitted constants), and Proposition 6 gives the Brier-optimal fusion weight "
              "lambda* and the condition lambda* > 0 under which fusing beats not fusing.")
    assert old_c1 in s
    s = s.replace(old_c1, new_c1, 1)

    old_c2 = ("A 3000-run CSBM grid confirms the law for k >= 10 (Spearman 0.966, MAE 3.64 pp), locates its "
              "boundary at k <= 5 (Spearman 0.251, MAE 8.84 pp), and shows that the headroom that edges can "
              "fill is largest in the failing regime.")
    new_c2 = ("A 3000-run CSBM grid confirms the reference for k >= 10 (Spearman 0.966, MAE 3.64 pp), locates "
              "its failure at k <= 5 (Spearman 0.251, MAE 8.84 pp), shows that the semi-empirical boundary "
              "k* = 3.75 - 3.25 alpha reproduces the sign of the gain in 173 of 200 cells in sample "
              "(125 of 132 with |gain| >= 2 pp), with "
              "structure losing to its own no-edge control in 61% of the cells with alpha < 0 and k <= 5 "
              "against 4% at k >= 10, shows that the headroom that edges can fill is largest in the "
              "failing regime, and, on an independent 1440-run grid with new seeds, budgets and class "
              "counts, predicts 312 of 360 signs (86.7%, against 83.1% for always predicting a gain; "
              "237 of 247 with |gain| >= 2 pp), and, with the fixed constants on "
              "six real graphs at k in {1, 3, 5, 10, 20}, predicts 19 of 24 signs (79.2%, against 75.0%), with the "
              "harm region below the boundary on the heterophilous graphs (+0.01 pp, 67% negative) "
              "separated from the region above it (+3.73 pp, none negative, p = 0.0088).")
    assert old_c2 in s
    s = s.replace(old_c2, new_c2, 1)

    old_c3 = "Proposition 6 converts the fusion into a single cross-fitted scalar:"
    assert old_c3 in s
    # already Proposition 6 from the global replace; nothing to do

    # 15. E23 large-graph test: dataset sentence, limitation (iii), conclusion
    old_ds = ("An eighth graph, Coauthor-CS (18333 nodes, 6805 features, 15 classes, 0.808), was downloaded "
              "and preprocessed but not included in the main experiments because a single Ephris inference "
              "takes more than 11 minutes on our hardware; we note this in the limitations.")
    assert old_ds in s
    new_ds = ("An eighth graph, Coauthor-CS (18333 nodes, 6805 features, 15 classes, homophily 0.808), is "
              "used only for the large-graph test of the plug-in fusion rule (Section 8.5, E23): 15 classes "
              "exceed the 10-way head of the checkpoint and trigger an eight-column ECOC decoder, so the "
              "graph is run at k in {3, 5} with three seeds (six cells).")
    s = s.replace(old_ds, new_ds, 1)

    old_l3 = ("(iii) The shift comparison with hardened baselines covers four graphs and three seeds; "
              "Reed98 is evaluated with the original protocol only, and Coauthor-CS could not be included "
              "because a single inference takes more than 11 minutes on our hardware.")
    assert old_l3 in s
    new_l3 = ("(iii) The shift comparison with hardened baselines covers four graphs and three seeds; "
              "Reed98 and Coauthor-CS are evaluated with the original protocol only (Coauthor-CS in the "
              "large-graph test of Section 8.5).")
    s = s.replace(old_l3, new_l3, 1)

    old_c3b = "depends on the strength of the backbone."
    assert old_c3b in s
    new_c3b = (old_c3b + " On the large graph Coauthor-CS (18,333 nodes, 15 classes, eight-column ECOC) the "
               "rule is safe and mostly abstains: lambda_hat* stays in [-0.19, 0.22], it never falls below "
               "Ephris, and it gains +0.20 pp with three wins and no losses.")
    s = s.replace(old_c3b, new_c3b, 1)

    # 16. reviewer fixes: consistency, references, protocol paragraphs
    fixes = [
        ("(-0.19 pp)", "(-0.20 pp)"),
        ("(-9.21 pp)", "(-9.20 pp)"),
        ("(-13.10 pp", "(-13.09 pp"),
        ("and its clean ECE is the lowest of all methods on four of five graphs (0.028 on Cora, 0.050 on Reed98, 0.086 on Wisconsin, 0.088 on Texas, 0.100 on Cornell).",
         "and its clean ECE is the lowest of all methods on three of the five graphs (0.028 on Cora, 0.086 on Wisconsin, 0.100 on Cornell; on Texas GraphSAGE reaches 0.084 against 0.088, and on Reed98 GCN and LP reach 0.045 and 0.042 against 0.050)."),
        ("(F3a) loses only 0.07 pp relative to Ephris-75", "(F3a) gains 0.07 pp relative to Ephris-75"),
        ("and five seeds: design seeds 42, 0, 1 and held-out seeds 2 and 3, which were not used to fix any part of the protocol.",
         "with five seeds on the three citation graphs and three seeds on the WebKB graphs: design seeds 42, 0, 1 and held-out seeds 2 and 3, which were not used to fix the fusion rule (they were used for baseline hyper-parameter selection in Sections 6 and 7)."),
        ("We implement the rule as stated in Section 3.5:", "We implement the rule as stated in the fusion protocol at the end of this subsection:"),
        ("meets the G4 criterion", "meets a practical criterion"),
        ("untuned protocol used in our earlier version:", "untuned protocol:"),
        ("the out-of-fold guard of Section 3.5 reduces the false positives further", "the out-of-fold guard described at the end of this subsection reduces the false positives further"),
    ]
    for a, b in fixes:
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b, 1)

    # move the two misplaced protocol paragraphs from Section 3.6 to their sections
    ph_i = s.find("**Phase-diagram grid (Section 5.2).**")
    fu_i = s.find("**Fusion protocol (Section 8.5).**")
    assert 0 < ph_i < fu_i
    ph = s[ph_i:s.find("\n\n", ph_i)]
    fu = s[fu_i:s.find("\n\n", fu_i)]
    block = "\n\n---\n\n" + ph + "\n\n" + fu + "\n\n---\n\n"
    assert s.count(block) == 1
    s = s.replace(block, "\n\n---\n\n", 1)
    h53 = "### 5.3 The in-context efficiency factor"
    h86 = "### 8.6 A second backbone: GILT"
    assert s.count(h53) == 1 and s.count(h86) == 1
    s = s.replace(h53, ph + "\n\n" + h53, 1)
    s = s.replace(h86, fu + "\n\n" + h86, 1)

    # references [1]-[7] and [56]
    old_refs = (
        "[1] Lee, et al. Ephris: Message Passing Does More with Less for In-Context Learning on Graphs. arXiv:2609.37057, 2026.\n\n"
        "[2] GILT: An LLM-Free, Tuning-Free Graph Foundational Model for In-Context Learning. arXiv:2510.04567, 2025.\n\n"
        "[3] Node4All: A Universal Graph Model for Node-Level Tasks. arXiv:2607.17272, KDD 2026.\n\n"
        "[4] NodePFN: A Prior-Data Fitted Network for Graph Node-Level Tasks. arXiv:2604.19028, 2026.\n\n"
        "[5] Acacia: A Graph Foundation Model Trained from Scratch on Web Graphs. arXiv:2609.30894, 2026.\n\n"
        "[6] GTAlign: Surprisingly Simple and Effective Multi-Domain Graph Foundation Model through Graph-to-Table Alignment. arXiv:2607.11374, 2026.\n\n"
        "[7] NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era. arXiv:2609.39673, 2026."
    )
    new_refs = (
        "[1] Lee, D., Lee, J., Jeong, M., Shin, K., Yoo, J. Message Passing Does More with Less for In-Context Learning on Graphs (Ephris). arXiv:2609.37057, 2026.\n\n"
        "[2] Ma, W., Wang, Y., Wang, X., Zou, L., Zhang, M. GILT: An LLM-Free, Tuning-Free Graph Foundational Model for In-Context Learning. arXiv:2510.04567, 2025.\n\n"
        "[3] Lee, D., Yoo, J. Node4All: Learning Node Representation Beyond Datasets. arXiv:2607.17272, KDD 2026.\n\n"
        "[4] Choi, J., Kim, J., Kang, W., Park, N. Learning Posterior Predictive Distributions for Node Classification from Synthetic Graph Priors (NodePFN). arXiv:2604.19028, ICLR 2026.\n\n"
        "[5] Sato, R. Training Graph Foundation Models on The Web Graph (Acacia). arXiv:2609.30894, 2026.\n\n"
        "[6] Hu, C., Liao, T., Lan, G., Zhang, X., Li, J., Cui, P., Zhang, Z. Surprisingly Simple and Effective Multi-Domain Graph Foundation Model through Graph-to-Table Alignment (GTAlign). arXiv:2607.11374, 2026.\n\n"
        "[7] Lee, J., Lee, D., Jeong, M., Yoo, J. NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era. arXiv:2609.39673, 2026."
    )
    assert s.count(old_refs) == 1
    s = s.replace(old_refs, new_refs, 1)
    assert s.count("DiPasquio") == 1
    s = s.replace("DiPasquio", "DiPasquale", 1)

    # 17. E25: L2 rerun of the 64-cell shift suite
    l2_fixes = [
        ("The normalization control adds 360 records.",
         "The normalization control adds 360 records, and the L2 rerun of the full shift suite adds 84 tuning records and 1,428 shifted records (E25)."),
        ("accuracy, macro-F1, ECE, and runtime.",
         "accuracy, macro-F1, and ECE."),
        ("Table 8 summarizes accuracy by shift family over the four core graphs for the hardened comparison (Ephris vs the best hardened baseline in each cell), and Table 9 gives the per-method averages.",
         "Table 8 summarizes accuracy by shift family over the four core graphs for the hardened comparison (Ephris vs the best hardened baseline in each cell), and Table 9 gives the per-method averages. Unless stated otherwise, gaps in this subsection use L1 inputs; Table 9b gives the corresponding gaps when the baselines are trained on L2-normalized inputs (E25)."),
        ("Over the 16 homophily cells, Ephris exceeds the best hardened baseline by +2.80 pp on average.",
         "Over the 16 homophily cells, Ephris exceeds the best hardened baseline by +2.80 pp on average (+1.64 pp under L2 inputs)."),
        ("Under the hardened protocol the noise family is still where Ephris has its largest advantage (+6.06 pp over the best baseline), precisely because the baselines see noisy L1-normalized inputs while Ephris uses raw features.",
         "Under the hardened protocol the noise family is still where Ephris has its largest L1 advantage (+6.06 pp over the best baseline, +2.10 pp under L2 inputs; Table 9b), because the baselines see noisy L1-normalized inputs while Ephris uses raw features."),
        ("the family gap is +2.64 pp.", "the family gap is +2.64 pp (+1.73 pp under L2 inputs)."),
        ("The family gap is +6.42 pp.", "The family gap is +6.42 pp (+4.90 pp under L2 inputs)."),
        ("The family gap is +4.38 pp.", "The family gap is +4.38 pp (+3.25 pp under L2 inputs)."),
        ("Ephris is 3.95 pp below the best hardened baseline.",
         "Ephris is 3.95 pp below the best hardened baseline (6.57 pp below under L2 inputs)."),
        ("Its paired margin over the best hardened baseline is +1.79 pp (n = 192 pairs, 95% CI [+0.60, +2.94], 124 wins, 55 losses, 13 ties, p = 3 x 10^-6), and its ECE is lower by 0.0351 (p < 10^-4).",
         "Its paired margin over the best hardened baseline is +1.79 pp (n = 192 pairs, 95% CI [+0.60, +2.94], 124 wins, 55 losses, 13 ties, p = 3 x 10^-6), and its ECE is lower by 0.0351 (p < 10^-4). With the baselines retrained on L2-normalized inputs the margin disappears: the paired difference over the same 192 records is -0.78 pp (95% CI [-1.89, +0.25], 95 wins, 80 losses, p = 0.27), the cell-mean gap is +0.11 pp (41 of 64 cells best or tied), the mean over the 48 non-noise cells is -0.55 pp, and the ECE gap vanishes (-0.0001, p = 0.96; Table 9b)."),
        ("Ephris has lower ECE than every hardened baseline over the 64 cells (0.0970 versus 0.1303 for H2GCN, 0.1338 for GraphSAGE, 0.1486 for GPRGNN, 0.1533 for MLP, 0.1774 for LP, and 0.1872 for APPNP), and in the paired comparison the ECE reduction is 0.033 to 0.090 (all p < 10^-4).",
         "Under L1 inputs Ephris has lower ECE than every hardened baseline over the 64 cells (0.0970 versus 0.1303 for H2GCN, 0.1338 for GraphSAGE, 0.1486 for GPRGNN, 0.1533 for MLP, 0.1774 for LP, and 0.1872 for APPNP), and in the paired comparison the ECE reduction is 0.033 to 0.090 (all p < 10^-4). Under L2 inputs the mean ECE over the 64 cells is 0.0970 for Ephris against 0.1054 for the MLP, 0.1133 for GraphSAGE, 0.1389 for H2GCN, 0.1538 for GPRGNN, 0.2014 for APPNP and 0.2232 for GCN, but the best L2 baseline has lower ECE than Ephris in the homophily (0.0731 against 0.0761), query-prior (0.0729 against 0.0777) and degree (0.1076 against 0.1347) families (Table 9b)."),
        ("The correct conclusion is therefore not that graph ICL is intrinsically noise-robust, but that the L1 protocol makes GNN baselines look fragile under feature noise.",
         "The correct conclusion is therefore not that graph ICL is intrinsically noise-robust, but that the L1 protocol makes GNN baselines look fragile under feature noise.\n\n**L2 rerun of the full shift suite (E25).** To test whether the artifact is confined to the noise family, we reran the whole 64-cell suite for the seven feature-based baselines with row-L2-normalized inputs, re-selecting hyperparameters by three-fold cross-validation on the clean graph under L2 inputs with the same protocol as E6 (84 tuning records, 1,428 shifted records, no errors). Every baseline gains from L2 inputs on the 64 shifted cells: GraphSAGE +3.08 pp (95% CI [+2.32, +3.85]), APPNP +2.75 ([+1.30, +4.26]), GPRGNN +3.41 ([+2.50, +4.33]), H2GCN +2.20 ([+1.26, +3.12]) and the MLP +4.78 ([+3.57, +6.12]); GCN reaches 59.61% against 58.30% for its fixed-protocol L1 row. The gap to the best baseline therefore shrinks from +2.34 pp to +0.11 pp by cell mean (median +1.07 pp), the number of cells where Ephris is best or tied falls from 48 to 41 of 64, and the paired margin from +1.79 pp to -0.78 pp. The decomposition is informative: the noise-family gap falls from +6.06 to +2.10 pp, but the mean over the 48 non-noise cells falls from +1.10 to -0.55 pp, the homophily gap from +2.80 to +1.64 pp, the query-prior gap from +2.64 to +1.73 pp, and the budget gap widens from -3.95 to -6.57 pp; only context imbalance (+4.90 pp) and degree (+3.25 pp) remain clearly in Ephris's favour. In other words, the L1 protocol accounts not only for the apparent noise robustness of graph ICL but for most of its overall margin over tuned GNNs on this suite."),
        ("Graph ICL is not fragile under structural shift in general; with hardened baselines it is still the most accurate and best-calibrated method in 48 of 64 shifted cells, and its degradation under homophily, noise, query prior, and degree shift is smaller than that of tuned GNNs.",
         "Graph ICL is not fragile under structural shift in general, but its advantage over tuned GNNs is smaller than the L1 protocol suggests: under L1 inputs it is best or tied in 48 of 64 shifted cells, and under L2 inputs the margin is +0.11 pp by cell mean (41 of 64; paired -0.78 pp), with a clear edge only on context imbalance and degree shift and a clear deficit on small budgets."),
        ("First, feature normalization must be controlled when comparing graph ICL with GNNs under feature noise; the L1 protocol can make GNNs look far more fragile than they are.",
         "First, feature normalization must be controlled when comparing graph ICL with GNNs, not only under feature noise: the L1 protocol makes GNNs look far more fragile than they are, and on the full 64-cell suite it accounts for most of the margin (E25: the paired advantage falls from +1.79 pp under L1 to -0.78 pp when the baselines receive L2 inputs)."),
        ("cut the mean shift margin from +5.35 pp to +1.79 pp and the number of best cells from 53/64 to 48/64, without changing the qualitative conclusion.",
         "cut the mean shift margin from +5.35 pp to +1.79 pp and the number of best cells from 53/64 to 48/64; retraining the same baselines with L2-normalized inputs then removes the remaining margin (-0.78 pp paired), so the qualitative conclusion survives only as parity on this suite, with clear edges on context imbalance and degree shift and a deficit on small budgets."),
        ("On seven public graphs with hardened baselines, Ephris is best or tied in 48 of 64 shifted cells (+1.79 pp, 95% CI [+0.60, +2.94]) with lower ECE than every baseline, and a normalization control shows that part of the apparent noise robustness of graph ICL in prior protocols is an artifact of L1 input normalization.",
         "On seven public graphs with hardened baselines, under the official L1 inputs Ephris is best or tied in 48 of 64 shifted cells (+1.79 pp, 95% CI [+0.60, +2.94]) with lower ECE than every baseline; when the baselines are retrained with L2-normalized inputs the margin falls to +0.11 pp by cell mean (41 of 64, paired -0.78 pp) and the ECE gap vanishes, so most of the apparent robustness of graph ICL in prior protocols is an artifact of L1 input normalization."),
        ("Third, we provide a hardened stress test over seven graphs, eight baselines, and six shift families, with paired statistics and a normalization control (Sections 6 and 7).",
         "Third, we provide a hardened stress test over seven graphs, eight baselines, and six shift families, with paired statistics and a normalization control, including an L2 rerun of the full 64-cell shift suite (Sections 6 and 7)."),
        ("A controlled normalization experiment shows that this is an artifact of L1 normalization; with L2, z-score, or PCA inputs, the GNNs are as noise-robust as graph ICL.",
         "A controlled normalization experiment shows that this is an artifact of L1 normalization; with L2, z-score, or PCA inputs, the GNNs are as noise-robust as graph ICL, and the L2 rerun of the full 64-cell suite shows that the artifact extends beyond noise: the paired margin falls from +1.79 pp to -0.78 pp (Section 7.4, E25)."),
    ]
    for a, b in l2_fixes:
        assert s.count(a) == 1, a[:70]
        s = s.replace(a, b, 1)

    # 14. Fig. 10 caption
    fig10 = (
        "\n\n**Fig. 10.** The signed boundary. Left: sign of the observed structure gain for the 200 cells of "
        "the CSBM grid (circles: gain > 0; squares: gain < 0; k on a log scale) against the discriminant "
        "alpha = (C h - 1)/(C - 1), with the fitted boundary k = 3.75 - 3.25 alpha (dashed). Right: effective "
        "neighbor weight b_hat inferred from the observed Ephris accuracy through the plug-in reference "
        "(solid) against the sign-adaptive optimum b* (dashed), by sign of alpha and context k. Source: "
        "`outputs/e16_signed_law.json`; `outputs/figures/fig10_v4_boundary.pdf`."
    )
    s = s.rstrip() + fig10 + "\n"

    out = os.path.join(PAPER, "DRAFT_V4.md")
    open(out, "w", encoding="utf-8").write(s)
    print("wrote", out, "chars", len(s))


if __name__ == "__main__":
    main()
