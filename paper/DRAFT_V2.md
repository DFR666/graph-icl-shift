# When Does Graph In-Context Learning Pay Off? Structural Bias, Shift Robustness, and the Boundaries of Training-Free Correction

## Abstract

Graph in-context learning (graph ICL) promises node classification without parameter updates: a pretrained model reads a small set of labeled context nodes and predicts the remaining nodes in one forward pass. Existing work mainly asks which graph ICL architecture is stronger. We ask a different set of questions: when and why graph ICL works, when it breaks under structural shift, and whether lightweight training-free corrections help. We give a first-moment analysis of the contextual stochastic block model (CSBM) showing that the neighbor-mean signal that graph ICL can exploit is proportional to the discriminant alpha = (C h - 1)/(C - 1), that the structure gain is monotone in |alpha|, and that it vanishes at h = 1/C. Using Ephris as the primary backbone and GILT as a second backbone, we test the prediction on synthetic CSBM graphs, on rewired versions of seven public graphs, and under six families of structural shift, with eight baselines (including two heterophily-specific GNNs, GPRGNN and H2GCN, tuned by cross-validation inside the context). The mechanism holds: structure gain is non-monotone in homophily, collapses near h = 1/C on synthetic graphs, and predicts within-graph rank order on real graphs. Under the high label budget, Ephris is the best method on five of the seven graphs and is tied on Cora and Citeseer, with a paired margin of +5.7 to +7.3 percentage points (pp) over the three strongest hardened baselines (MLP, H2GCN, GraphSAGE) averaged over 35 (dataset, seed) pairs; under the low budget the advantage is not statistically significant and global propagation is better on multi-class graphs. Under structural shift, Ephris attains the best or tied accuracy in 48 of 64 cells with a paired margin of +1.79 pp over the best hardened baseline (95% CI [+0.60, +2.94]) and lower expected calibration error (ECE) than every baseline, while the budget family remains its main failure mode. A controlled normalization experiment shows that part of the apparent noise robustness of graph ICL in prior protocols is an artifact of row-L1 feature normalization. Finally, we map the boundaries of training-free correction: a pre-registered regime-aware label-propagation fusion (F2R) improves accuracy by +1.42 pp over Ephris on the targeted low-budget grid but raises ECE, and a cross-validated variant that deploys on the full context (F2R-CV) improves accuracy by +10.06 pp on the triggered cells (17 wins, 1 loss; p = 2.3 x 10^-5) and does not raise ECE (-0.0045, p = 0.90); temperature scaling only restores the calibration lost by holding out context when the predictor is unchanged (-0.0105 ECE relative to a matched control, p = 4.3 x 10^-4) and does not transfer to the fused posterior (+0.0256), and PageRank-based context selection is harmful (-2.17 pp). Graph ICL is therefore a structure-adaptive feature classifier whose reliability is governed by the magnitude of the structural discriminant, and training-free correction has a real but narrow operating envelope.

## 1. Introduction

Graph neural networks (GNNs) are the default tool for node classification, yet their deployment still assumes that a labeled training set of reasonable size is available for every new graph. Graph foundation models have recently challenged this assumption. A particularly clean form of adaptation is graph in-context learning (graph ICL): a model pretrained on synthetic graphs receives a handful of labeled nodes as context at inference time and predicts the labels of query nodes without any gradient step. Ephris [7] showed that sparse message passing inside a pretrained graph ICL model outperforms fifteen tuned GNNs on a suite of 51 node classification datasets under two label budgets. GILT [8] and other tuning-free graph foundation models [9, 10, 11, 12] have reported similar ambitions, and large-scale benchmarks such as NodeGround [18] now compare graph foundation models with supervised baselines on shared splits.

The rapid growth of architectures has left three basic questions underexplored. First, why does graph structure help graph ICL at all, and when should it stop helping? Second, how does graph ICL behave when the structural properties of the graph change at test time? Third, can training-free corrections extend its operating envelope, and if so, under which conditions? This paper answers these questions with a combination of theory, a controlled synthetic study, a stress test on seven public graphs with hardened baselines, and a systematic study of training-free corrections evaluated against matched controls.

**Theory.** We analyze a contextual stochastic block model (CSBM) [19] with C classes, edge homophily h, and class means on a regular simplex. Proposition 1 shows that the expected feature mean of a neighbor of a class-c node is alpha times mu_c with alpha = (C h - 1)/(C - 1): neighborhood aggregation carries a class-discriminative component if and only if h != 1/C, and the component vanishes at h = 1/C. Proposition 2 shows, under an independent Gaussian model, that the Bayes accuracy of a classifier that uses both the node feature and the neighbor mean is A_C(r(alpha)) where r(alpha)^2 = mu^2 (1/sigma^2 + alpha^2/tau^2) and A_C is strictly increasing; the structure gain is therefore non-negative, zero exactly at alpha = 0, and strictly increasing in |alpha|. For C = 2 the gain is symmetric around h = 1/2, and for C >= 3 it has an interior minimum at h = 1/C. The propositions are elementary, but they make a sharp, falsifiable prediction that no first-order analysis of trained GNNs gives in this form, and we verify them numerically.

**Mechanism.** On synthetic CSBM graphs the structure gain of Ephris over a no-edge control is non-monotone in h, drops to zero at the grid point closest to 1/C, and is monotone in |alpha| across C in {2, 3, 5} (Spearman rho = 1.00 at s = 0.5 and s = 1.0). On real graphs moved to a common homophily grid, the discriminant predicts within-graph rank order (Spearman 0.63 to 1.00; dataset-demeaned Pearson 0.749). The mechanism explains a result that would otherwise be puzzling: graph ICL degrades to a feature classifier exactly where the discriminant vanishes, and it loses to global propagation where the context is too small to estimate class-conditional neighborhoods.

**Stress test with hardened baselines.** We evaluate seven public graphs (Cora, Citeseer, PubMed, Cornell, Texas, Wisconsin, Reed98) with five seeds, eight baselines, and six families of structural shift. All baselines are trained with a fixed 200-epoch protocol and hyperparameters (learning rate, width) selected by three-fold cross-validation inside the context; we include two heterophily-specific GNNs, GPRGNN [25] and H2GCN [27], in addition to GCN, GAT, GraphSAGE, APPNP, label propagation, and an MLP. This hardening matters: under the original protocol Ephris was best in 53 of 64 shifted cells with a mean margin of +5.35 pp, and under the hardened protocol the count becomes 48 of 64 and the paired margin +1.79 pp (95% CI [+0.60, +2.94], p = 3 x 10^-6), with lower ECE than every baseline. The stress test also uncovered a methodological trap: under the row-L1 feature normalization used in the official protocol, feature noise destroys several GNN baselines, which at first looked like robustness of graph ICL. A controlled normalization experiment shows that this is an artifact of L1 normalization; with L2, z-score, or PCA inputs, the GNNs are as noise-robust as graph ICL.

**Training-free correction and its boundaries.** We study three corrections that leave the pretrained weights untouched: context selection by personalized PageRank (F1), label-propagation fusion (F2/F2R), and temperature scaling (F3). The pre-registered regime-aware fusion F2R triggers only when the observable context size per class is between 2 and 5, C >= 3, and the label-free feature homophily ratio is at least 1.5. F2R improves accuracy by +1.42 pp over Ephris on the budget grid (Cora +8.44, PubMed +5.44, Citeseer -3.91) but raises ECE by +0.0095; diagnosing the two avoidable causes (the holdout cost when the selected weight is zero, and noisy weight selection from 3-7 calibration nodes) leads to F2R-CV, which selects the fusion weight by three-fold cross-validation inside the context and deploys on the full context. F2R-CV improves accuracy by +10.06 pp over Ephris on the triggered cells (95% CI [+6.72, +13.82], 17 wins, 1 loss, p = 2.3 x 10^-5) and does not raise ECE (-0.0045, p = 0.90). Temperature scaling only restores the calibration lost by holding out context when the predictor is unchanged (-0.0105 ECE relative to a matched control, p = 4.3 x 10^-4), does not transfer to the fused posterior (+0.0256), and PageRank-based context selection is harmful (-2.17 pp).

**Contributions.** (i) A first-moment theory of graph ICL structure gain with two propositions and numerical verification (Section 4.2). (ii) A mechanism analysis on synthetic and real graphs showing that the discriminant alpha governs when structure helps (Sections 4.2-4.3). (iii) A hardened stress test over seven graphs, eight baselines, and six shift families with paired statistics and a normalization control (Section 5). (iv) A boundary analysis of training-free corrections, including a pre-registered regime-aware fusion and a cross-validated variant, with accuracy and calibration reported jointly (Section 6).

## 2. Related Work

**In-context learning and prior-data fitted networks.** In-context learning (ICL) was popularised by large language models, where a handful of input-output pairs in the prompt steers a frozen model [1], and was then isolated in controlled settings with linear and function-class regression tasks [2, 3, 4]. A parallel line replaces in-context examples with a Bayesian prior over tasks, so that a transformer amortises posterior inference and predicts on new data without gradient steps [5, 6]. Graph in-context learning imports this idea to node classification: a model is pretrained on synthetic graphs and, at inference time, receives a small set of labeled nodes as context. Ephris [7] is the backbone we study; it pretrains a sparse message-passing network on synthetic graphs and reports gains over fifteen tuned GNNs across 51 datasets under two label budgets. GILT [8] is an LLM-free, tuning-free graph foundation model that combines a GCN encoder with a transformer over graph tokens and a multi-hop structural feature channel, and is our second backbone.

**Graph foundation models and prompt-based adaptation.** A growing family of models targets transfer across graphs without per-graph training: universal node-level models and prior-data fitted graph networks [9, 10], foundation models trained on web graphs or multi-domain tables [11, 12], graph prompt learning and multi-task prompting [13, 14], in-context learning over graphs with pretrained subgraph representations [15], and foundation models for node classification on arbitrary graphs [16]. Related efforts adapt large language models to graphs [17]. NodeGround [18] standardises evaluation with 51 datasets, six graph foundation models, fifteen supervised methods, and cost measurements, and reports that tuned GNNs remain competitive overall. Our work is complementary to these architecture and benchmark papers: we fix one strong backbone and one second backbone and ask when, why, and how far graph ICL works.

**Theory of graph convolution and contextual stochastic block models.** The CSBM [19] gives an explicit generative model in which node features and edges are coupled through class labels. A line of work analyses graph convolution on the CSBM: graph convolution improves linear separability of class means and changes out-of-distribution behaviour [20], multi-layer graph convolution concentrates class means as a function of homophily [21], and GNNs lose expressive power with depth through oversmoothing [22, 23]. Our Propositions 1 and 2 are deliberately minimal: they track only the first two moments of the CSBM, which is enough to derive the discriminant alpha = (C h - 1)/(C - 1) and the collapse point h = 1/C that we test empirically. The analysis is complementary to depth-based results because the graph ICL backbone does not train on the target graph and its context is small.

**Heterophily and structural representation learning.** The role of homophily in GNNs has been studied through heterophily-specific designs and analyses: mixed-frequency and high-pass filters [24, 25], geometric and non-linear aggregation [26, 27], heterophily-aware convolution [28], and the finding that degree and edge direction matter as much as homophily itself [29]. Benchmark work has questioned whether heterophilous graphs are evaluated fairly and introduced harder synthetic and real benchmarks [30, 31], and the homophily ratio has been decomposed into more informative structural statistics [28, 32]. We use the same structural intuition but apply it to a pretrained graph ICL model, and we derive a specific prediction, the collapse at h = 1/C, that can be tested on both synthetic and rewired real graphs.

**Label propagation, graph regularisation, and post-processing.** Label propagation (LP) [33] and its normalised variant [34] diffuse context labels over the graph and remain strong baselines on homophilous graphs [35]. LP can be interpreted as the limit of graph convolution [36], and combining a simple base predictor with LP gives results competitive with deep GNNs [37]. Our robustness analysis uses LP both as a baseline and as the propagation partner in the F2/F2R corrections; the matched-control design isolates the cost of holding out context from the benefit of propagation.

**Distribution shift, out-of-distribution generalisation, and test-time adaptation.** OOD generalisation on graphs has been addressed with invariant learning, shift-aware training, and disentangled representations [38, 39, 40, 41], and OOD detection has been studied separately [42]. In vision and sequence models, test-time adaptation and training-free transductive methods are well established [43, 44]. For graph ICL, neither the shift behaviour nor the calibration behaviour has been measured systematically. We contribute a controlled shift protocol with six families, a paired statistical analysis, and a negative control for the L1 normalisation artifact.

**Calibration and uncertainty.** Expected calibration error [45] and temperature scaling [46] are standard tools; modern networks are often miscalibrated in ways that change under distribution shift [47, 48], and training-time interventions such as mixup, focal loss, and label smoothing change calibration [49, 50]. Distribution-free uncertainty sets are provided by conformal prediction [51], which has been extended to graph neural networks [52]. We focus on the training-free side and evaluate accuracy and calibration jointly.

**Evaluation methodology.** Evaluation pitfalls in graph learning are well documented: unfair splits and missing repeated runs [53], inconsistent model selection [54], and weak baselines under heterophily [30]. Our protocol follows these recommendations: five seeds for the baseline suite, three seeds for the shift suite, three-fold cross-validation for baseline hyperparameters inside the context, matched controls for every training-free correction, and paired bootstrap intervals with Wilcoxon tests alongside every headline comparison.

**Positioning.** The closest papers to ours are Ephris [7], which introduces the backbone and the large-scale benchmark, NodeGround [18], which standardises model comparison, and GILT [8], which provides a second tuning-free backbone. All three ask which model is better under standard settings. We ask which structural properties make graph ICL work (with a formal discriminant), how it degrades when those properties shift (with hardened baselines and paired tests), and whether training-free corrections can extend its operating envelope (with a pre-registered trigger, a cross-validated variant, and matched controls).

## 3. Problem Setup and Protocol

### 3.1 Graph in-context learning and backbones

Let G = (V, E, X) be an undirected graph with N nodes, node features X in R^{N x d}, and node labels y in {1, ..., C}^N. A labeled set L is available at inference time. A graph ICL model M takes (G, context indices S, context labels y_S) and outputs a probability distribution over classes for every query node q in L \ S in a single forward pass, without parameter updates.

We use two pretrained backbones. The primary backbone is Ephris [7], a sparse message-passing graph ICL model pretrained on synthetic graphs with released weights; it consumes raw node features, while the GNN baselines follow the official protocol and receive row-L1-normalized features (Section 5.4 controls for this choice). The second backbone is GILT [8], a tuning-free graph transformer with a released checkpoint. GILT uses its own preprocessing (PCA to 128 dimensions, zero padding, and column batch normalization) and test-time augmentation over the original graph plus five linear random projections; we use the released inference code with the default augmentation settings. GILT is evaluated on Cora and the three WebKB graphs, plus reproduction checks on Citeseer and PubMed (Section 4.1).

### 3.2 Datasets and label budgets

We use seven public node classification graphs. Five are the core suite of our earlier protocol: Cora (2708 nodes, 1433 features, 7 classes, homophily 0.810), Cornell (183 nodes, 1703 features, 5 classes, 0.123), Texas (183 nodes, 1703 features, 5 classes, 0.061), Wisconsin (251 nodes, 1703 features, 5 classes, 0.178), and Reed98 (962 nodes, 745 features, 2 classes, 0.450). Two citation graphs are added for external validity: Citeseer (3327 nodes, 6215 edges, 3703 features, 6 classes, homophily 0.736, mean degree 3.74) and PubMed (19717 nodes, 54182 edges, 500 features, 3 classes, 0.802, mean degree 5.5). Table 1 summarises the statistics. An eighth graph, Coauthor-CS (18333 nodes, 6805 features, 15 classes, 0.808), was downloaded and preprocessed but not included in the main experiments because a single Ephris inference takes more than 11 minutes on our hardware; we note this in the limitations.

We use two label budgets. The high regime assigns 50% of the labeled nodes per class to the context and evaluates on the remaining labeled nodes. The low regime assigns k = 5 labeled nodes per class to the context. All experiments use stratified splits and class-balanced context unless a shift explicitly changes the balance. Seeds are 42, 0, 1, 2, 3 for the baseline suite and 42, 0, 1 for the shift and fix suites, as noted in each table.

### 3.3 Baselines and metrics

We compare against eight baselines: a two-layer GCN [55], a two-layer GAT [56], a two-layer GraphSAGE with mean aggregation [57], APPNP [58], GPRGNN [25], H2GCN [27], label propagation with normalized adjacency and alpha = 0.9 [34], and a two-layer MLP on node features. GCN, GAT, GraphSAGE, APPNP, and the MLP use a two-layer architecture; GPRGNN uses K = 10 propagation steps with learnable alpha initialized at 0.1 and a learnable residual weight gamma; H2GCN uses two rounds of ego, one-hop, and two-hop representations with mean aggregation and concatenation.

All baselines are trained on the context nodes with a fixed protocol: 200 full-batch epochs, dropout 0.5, weight decay 5 x 10^-4, and hyperparameters (learning rate in {0.01, 0.005}, hidden width in {64, 128}) selected by three-fold stratified cross-validation inside the context, with the selected configuration refit on the full context. We use a fixed epoch budget rather than early stopping because a held-out validation split inside a small context is too small for reliable early stopping; we verified that early stopping on a 25% validation split selects pathologically small epoch counts on the WebKB graphs and makes the baselines artificially weak. This protocol is stronger than the fixed 200-epoch, untuned protocol used in our earlier version: on the same shifted cells it improves GraphSAGE by +0.97 pp, APPNP by +1.26 pp, and the MLP by +0.79 pp, and it reduces Ephris's mean margin from +5.35 pp to +2.34 pp (Section 5.3). For GILT we use the released checkpoint and default inference settings.

We report accuracy, macro-F1, and expected calibration error with 15 equal-width confidence bins: ECE = sum_m (|B_m| / N) |acc(B_m) - conf(B_m)|, where acc(B_m) and conf(B_m) are the accuracy and mean maximum softmax probability in bin B_m. Under shift we report the OOD gap in percentage points (clean accuracy minus shifted accuracy) and the ECE gap (shifted ECE minus clean ECE). All paired comparisons use the same (dataset, configuration, seed) pairing, with 10,000 bootstrap resamples for 95% confidence intervals and two-sided Wilcoxon signed-rank tests; the bootstrap generator is seeded at 2026.

### 3.4 Structural shift operators

We define six shift families, all applied to the test graph or the context at inference time, leaving the pretrained backbone untouched.

**Homophily rewiring.** We move the edge homophily of a graph to a target h by degree-preserving double-edge swaps: two edges (u, v) and (u', v') are replaced by (u, v') and (u', v) whenever the swap moves the homophily toward the target, with at most 60,000 steps per graph. All graphs are rewired to the common target grid h in {0.7, 0.5, 0.3, 0.2}. Using a common grid is important: Cora's original homophily is 0.81, so all targets decrease it, whereas the WebKB graphs and Reed98 have original homophily below 0.7, so the targets increase it.

**Feature noise.** Gaussian noise is added to node features with a target signal-to-noise ratio of 20, 10, 5, or 2 dB, computed relative to the feature variance. Features are renormalized with the protocol's own normalization after noise.

**Query prior shift.** The query set is drawn with a long-tailed class prior (rho = 0.5) while the context remains class-balanced.

**Context class imbalance.** The context is resampled from the labeled pool with a 20:1 long-tailed class ratio, keeping the total context size fixed. Every class retains at least one context node, and the query set consists of the remaining labeled nodes.

**Degree-stratified queries.** Queries are restricted to the top 25% or bottom 25% of nodes by degree, and the context is balanced.

**Label budget.** The context contains k in {1, 3, 5, 10, 20} nodes per class, drawn from the labeled pool with the query set disjoint from the context.

### 3.5 Synthetic CSBM protocol

The synthetic experiments use a contextual stochastic block model with C classes, class-balanced communities, edge homophily h, and Gaussian features with class-mean signal strength s and unit noise. The homophily grid is h in {0.1, 0.3, 0.5, 0.7, 0.9}; the signal grid is s in {0.5, 1.0, 2.0}; the class grid is C in {2, 3, 5}; and both high and low label budgets are evaluated. Graphs have 500 to 2000 nodes. We include two no-edge controls: Ephris-noEdge, which receives the same context but no edges, and GCN-noEdge, which is an MLP with the same architecture and training protocol. The structure gain is defined as accuracy(full graph) minus accuracy(no-edge control).

### 3.6 Normalization control for feature noise

The official Ephris protocol row-normalizes features to unit L1 norm. Under additive Gaussian noise, L1 normalization can amplify the noise because the row norm grows with the noise magnitude, so a fair comparison of noise robustness must control for input normalization. We therefore rerun the feature-noise experiment for GCN, GraphSAGE, and MLP with three alternative normalizations: row L2, per-feature z-score, and PCA to 128 dimensions followed by column standardization.

---

## 4. Structural Bias: When Does Graph Structure Help?

### 4.1 Graph ICL versus hardened baselines on seven graphs

Table 2 reports clean accuracy for seven graphs under both label budgets, with five seeds and eight baselines. Under the high budget, Ephris is the best method on five of the seven graphs: 82.39% on Cornell (vs MLP 76.52%), 88.48% on Texas (vs H2GCN 82.17%), 89.68% on Wisconsin (vs MLP 83.17%), 91.83% on PubMed (vs H2GCN 88.70%), and 66.24% on Reed98 (vs GraphSAGE 63.97%). On Cora and Citeseer it is statistically tied with the strongest baseline: GPRGNN reaches 88.92% against 88.72% (-0.19 pp), and GraphSAGE reaches 76.79% against 77.02% (+0.23 pp). The paired analysis over the 35 (dataset, seed) pairs confirms the picture: Ephris exceeds the MLP by +7.29 pp (95% CI [+6.18, +8.43]), H2GCN by +5.68 pp ([+4.34, +7.11]), GraphSAGE by +5.70 pp ([+3.78, +7.78]), GPRGNN by +8.33 pp, APPNP by +14.49 pp, GCN by +14.66 pp, GAT by +16.39 pp, and LP by +23.18 pp, all with p <= 2 x 10^-6 (Table A1). ECE is lower than that of every baseline (differences from -0.029 to -0.083). The hardening of the baselines matters for the size of these margins: with the earlier fixed-protocol baselines the WebKB margins were +7.3 to +11.3 pp; with cross-validated hyperparameters they are +5.9 to +6.5 pp over MLP and H2GCN.

The low-budget picture is different and is the first sign that structure is not uniformly helpful. With five labels per class, Ephris is behind APPNP on all three multi-class citation graphs: Cora 56.27% vs 73.15% (-16.88 pp; GPRGNN 72.86%, GAT 69.94%, GCN 68.30%, H2GCN 68.28%, GraphSAGE 62.57%, LP 63.11%, MLP 40.16%), Citeseer 46.84% vs 56.04% (-9.21 pp), and PubMed 58.00% vs 71.09% (-13.10 pp; GPRGNN 70.36%). On the WebKB graphs the feature-only MLP is at least as good on Cornell (58.99% vs 56.84%) and Wisconsin (62.48% vs 62.39%) and close on Texas (67.41% vs 69.26%), and on Reed98 every method is within 3 pp of chance. The paired low-budget differences are not significant against any baseline except LP: MLP +4.86 pp (95% CI [+1.27, +8.63], p = 0.062), GraphSAGE +2.30 pp (p = 0.54), GPRGNN +4.45 pp (p = 0.29), APPNP +5.32 pp (p = 0.20), GCN +3.44 pp (p = 0.27), GAT +4.80 pp (p = 0.22), H2GCN -1.46 pp ([−4.58, +1.73], p = 0.24). Calibration, in contrast, is better than every baseline in both regimes.

GILT, the second backbone, is weaker on these graphs. On Cora it reaches 78.08% (high) and 69.18% (low); on the WebKB graphs 35.65%, 51.09%, and 41.90% (high) and 29.24%, 37.16%, and 31.15% (low); on Reed98 49.56% (high). We added a reproduction check on the three citation graphs used in the GILT paper. With the released checkpoint and default inference settings, GILT reaches 69.18% (low) on Cora, 50.62% on Citeseer, and 63.76% on PubMed, against the published 5-shot values of 72.50%, 62.66%, and 71.89% (the evaluation pools differ: we query all remaining labeled nodes, whereas the published protocol queries the official test split). The released code documents that the published table was produced with an earlier gated test-time-augmentation configuration and has not been recomputed with the current defaults, which is consistent with the 3-12 pp gap. We therefore report GILT as a second tuning-free backbone whose absolute numbers are below the published table, and we do not use it to make fine-grained claims. Its weakness on WebKB is consistent with a homophily-pretrained GCN encoder and multi-hop structural features that degrade on heterophilous graphs.

This pattern already suggests the mechanism we formalize next. On a heterophilous graph where the class-conditional neighbor mean is nearly uninformative, and with only five labels per class, message passing can add variance rather than signal, so a well-regularized feature classifier is competitive. On a homophilous multi-class graph, the low-budget failure of Ephris is instead a context-size problem: five labels per class are not enough for the model to estimate class-conditional neighborhoods reliably, while global propagation and tuned GNNs exploit the graph more effectively.

### 4.2 The discriminant: two propositions

Consider a CSBM with C >= 2 classes of equal size, class means mu_1, ..., mu_C in R^d forming a regular simplex with scale mu (||mu_c|| = mu, <mu_c, mu_c'> = -mu^2/(C-1) for c != c', so sum_c mu_c = 0), node features x_i = mu_{c_i} + eps_i with eps_i ~ N(0, sigma^2 I_d), and neighbors' classes drawn independently with P(c' | c) = h if c' = c and (1 - h)/(C - 1) otherwise. Write x_bar_i for the mean feature of the neighbors of node i.

**Proposition 1 (neighbor-mean discriminant).** E[x_bar_i | c_i = c] = alpha mu_c, with alpha = (C h - 1)/(C - 1). In particular, the neighbor mean carries a class-discriminative component if and only if h != 1/C; the component vanishes at h = 1/C, changes sign there, and equals 2h - 1 for C = 2.

*Proof.* By linearity and the neighbor-class distribution, E[x_bar_i | c_i = c] = h mu_c + ((1 - h)/(C - 1)) sum_{c' != c} mu_c'. Since sum_{c' != c} mu_c' = -mu_c, this equals (h - (1 - h)/(C - 1)) mu_c = ((C h - 1)/(C - 1)) mu_c. The remaining statements follow by inspection.

**Proposition 2 (structure gain is monotone in |alpha|).** Assume in addition that, given the class, x_i | c ~ N(mu_c, sigma^2 I_d) and x_bar_i | c ~ N(alpha mu_c, tau^2 I_d) are independent. Let A_C(r) be the Bayes accuracy of classifying a single observation T ~ N(mu_c, r^-2 I_d) into C classes with simplex means, and let r(alpha) = mu sqrt(1/sigma^2 + alpha^2/tau^2). Then: (1) the Bayes classifier that uses (x_i, x_bar_i) has accuracy A_C(r(alpha)); (2) A_C is strictly increasing in r; (3) the structure gain Delta(alpha) = A_C(r(alpha)) - A_C(mu/sigma) satisfies Delta(alpha) >= 0, with equality if and only if alpha = 0, and Delta is strictly increasing in |alpha|.

*Proof.* (1) Up to a class-independent constant, the log-likelihood of class c given (x, x_bar) is (1/sigma^2)<x, mu_c> + (alpha/tau^2)<x_bar, mu_c> - ((1 + alpha^2)/(2 sigma^2))||mu_c||^2, so the data enter only through the sufficient statistic T = x/sigma^2 + alpha x_bar/tau^2. Given c, T ~ N(s mu_c, s I_d) with s = 1/sigma^2 + alpha^2/tau^2; dividing by s gives an observation with mean mu_c and variance 1/s, hence signal-to-noise ratio mu sqrt(s) = r(alpha) and Bayes accuracy A_C(r(alpha)). (2) The Bayes error is P(max_{c' != c} <W_{c'} - W_c> > t) where W_{c'} are centered Gaussian scores with variance 2 r^-2 and t = (r^-2/2) ||mu_c - mu_c'||^2; both the threshold t and the variance scale in the same direction, and the error probability is strictly decreasing in r. (3) Follows from (1) and (2) because r(alpha) >= r(0) with equality only at alpha = 0, and r is strictly increasing in |alpha|.

We verified the propositions numerically (n = 10^6 Monte Carlo samples per cell): the Bayes accuracy is strictly increasing in |alpha| for C in {2, 3, 5}; for C = 2 it is symmetric around h = 1/2 (0.860 vs 0.859 at h = 0.4 and 0.6; 0.941 vs 0.941 at h = 0.2 and 0.8); at alpha = 0 the measured gain is within Monte Carlo noise (|Delta| <= 0.0011). The propositions are first-moment statements and ignore feature correlations and higher-order structure, which is why we test them as within-graph predictions rather than as a cross-dataset formula.

Table 3 and Fig. 2 report the CSBM results at s = 0.5 under the high budget, the setting where feature signal is neither saturated nor dominant. Ephris achieves 94.6%, 76.1%, 90.0%, 99.6%, and 100.0% at h = 0.1, 0.3, 0.5, 0.7, and 0.9, while the no-edge control is flat at 76.0% and the MLP at 75.6%. The structure gain is therefore +18.6, +0.1, +14.0, +23.6, and +24.0 pp: it is non-monotone, drops to zero at h = 0.3 (the grid point closest to 1/C = 0.333), and grows on both sides. The rank correlation between |alpha| and the gain is 1.00 at s = 0.5 and at s = 1.0; at s = 2.0 the feature signal saturates the task and all gains are zero. The same pattern holds for GraphSAGE, which falls from 97.0% at h = 0.1 to 76.8% at h = 0.3 and recovers to 88.0% at h = 0.5, and for GCN, which falls to 59.5% at h = 0.3.

The C-sweep confirms the location of the collapse. With C = 2 the trough of Ephris is at h = 0.5 (84.5% versus 95.5% at h = 0.1 and 100% at h = 0.9), and with C = 5 the trough is symmetric around h = 0.2 (75.9% at h = 0.1 and 74.9% at h = 0.3, versus 95.9% at h = 0.5 and 99.8% at h = 0.9). Fig. 2 (right) plots the structure gain against |C h - 1|/(C - 1) for C = 2, 3, 5 and shows a clear positive relation. This is a mechanism result rather than a model-specific curiosity: any method that gains from neighborhood aggregation inherits the factor (C h - 1)/(C - 1), and a pretrained graph ICL model is no exception.

The low-budget CSBM results add a second dimension. At s = 0.5 and low budget, Ephris reaches only 52.6% at h = 0.1 and 52.1% at h = 0.3, close to its no-edge control (52.8%), whereas GraphSAGE reaches 80.9% and 56.0% and GCN 81.5% and 45.7%. The budget sweep (Table 3b) shows the same effect: at h = 0.3, Ephris rises from 63.22% at k = 1 to 95.89% at k = 20, but GraphSAGE is ahead at every budget up to k = 10 (71.72% to 93.13%); at h = 0.9, k = 3 to 5 labels per class already saturate near 100%, while at h = 0.5 Ephris needs k >= 10 to approach GraphSAGE. The context budget required by graph ICL therefore depends on the same discriminant: where structure is informative, a few labels suffice; where the discriminant is weak, more labels are needed and tuned GNNs remain competitive.

### 4.3 The discriminant on real graphs

We next test whether the synthetic relation predicts the behavior of real graphs under rewiring. We move each of the five core graphs to the common homophily grid {0.7, 0.5, 0.3, 0.2} and compute the structure gain as Ephris accuracy minus MLP accuracy, where the MLP is invariant to edges and serves as the empirical no-edge control. This gives 20 dataset-level cells. Across all cells, the pooled Pearson correlation between the structure gain and |C h - 1|/(C - 1) is 0.498; after subtracting dataset means, the correlation is 0.749 Pearson and 0.830 Spearman. Within each dataset the rank correlation is 1.00 for Cora, Cornell, and Texas, 0.80 for Wisconsin, and 0.63 for Reed98, the last because C = 2 makes the relation symmetric around h = 0.5 and the four grid points only sample |2h - 1| at two distinct values. Fig. 3 shows the underlying homophily sweeps. On Cora, Ephris drops from 86.35% at h = 0.7 to 81.75%, 77.37%, and 77.05% at h = 0.5, 0.3, and 0.2, approaching the MLP at 75.62% as the discriminant shrinks toward 1/C = 0.143. On the WebKB graphs and Reed98, raising homophily improves every method, and Reed98 shows the predicted symmetric trough at h = 0.5 (70.21%, versus 95.61% at h = 0.2 and 98.69% at h = 0.7).

The real-graph validation is not perfect, and we report the deviations. The intercept of the relation differs across datasets because the MLP baseline itself varies with feature quality and class balance, which is why demeaning matters; Texas and Cornell have positive structure gains even at h = 0.2, where the discriminant is near zero, because their feature distributions and class counts make the MLP comparatively weak. We therefore treat |C h - 1|/(C - 1) as a within-graph predictor of how the structure gain changes with homophily, not as a cross-dataset formula for absolute accuracy.

---

## 5. Structural Shift: Where Does Graph ICL Break?

### 5.1 Design and clean reference

The shift suite evaluates four graphs (Cora, Cornell, Texas, Wisconsin), seventeen configurations per graph (clean, four homophily levels, four noise levels, query prior, context imbalance, two degree strata, and four budgets k in {1, 3, 10, 20}), and three seeds (42, 0, 1). The hardened baseline run adds 1,020 records for GraphSAGE, APPNP, GPRGNN, H2GCN, and the MLP, deployed with the hyperparameters selected by cross-validation on the clean graph (Section 3.3) and not re-tuned per shift; Ephris and LP come from the original 1,530-record shift run and are paired with the hardened records on (dataset, configuration, seed). GILT is evaluated on the same four graphs with the same 17 configurations and three seeds (204 records). The normalization control adds 360 records. Reed98 is evaluated with the original protocol (17 configurations, 3 seeds). All records are error-free and stored as JSON with the dataset, shift, level, seed, method, context and query sizes, accuracy, macro-F1, ECE, and runtime.

On clean graphs the methods rank as in the baseline suite: Ephris is highest on all five core graphs (88.81% on Cora, 82.25% on Cornell, 89.49% on Texas, 90.74% on Wisconsin, 65.43% on Reed98), and its clean ECE is the lowest of all methods on four of five graphs (0.028 on Cora, 0.050 on Reed98, 0.086 on Wisconsin, 0.088 on Texas, 0.100 on Cornell). GILT has a clean ECE of 0.304 on Cora, and the GNN baselines range from 0.045 to 0.175.

### 5.2 Accuracy under shift

Table 5 summarizes accuracy by shift family over the four core graphs for the hardened comparison (Ephris vs the best hardened baseline in each cell), and Table 5b gives the per-method averages. The full per-dataset tables are in `outputs/e6b_summary.md` and `outputs/e3_summary.md`.

**Homophily.** Rewiring toward lower homophily hurts every structure-aware method on Cora, but the damage is very uneven. At h = 0.2, Ephris loses 11.76 pp (77.05% versus 88.81%), GraphSAGE 15.28 pp, APPNP 42.26 pp, GCN 44.80 pp, LP 58.06 pp, and GILT 45.78 pp. On the WebKB graphs and Reed98, moving toward higher homophily helps all methods; the four-graph average at h = 0.7 is above clean for Ephris (+3.73 pp) because the benefit on WebKB outweighs the loss on Cora. Over the 16 homophily cells, Ephris exceeds the best hardened baseline by +2.80 pp on average. This is the first indication that the direction of the shift matters: homophily change is harmful when it moves toward 1/C and helpful when it moves away from it.

**Feature noise.** Under the protocol's L1 normalization, Ephris is nearly unaffected (84.49% at 2 dB versus 87.82% clean on the four-graph average, a 3.33 pp gap; on Cora, 88.76% versus 88.81%), while GCN loses 18.88 pp, APPNP 19.21 pp, GraphSAGE 13.63 pp, and the MLP 26.11 pp on the same average (on Cora the GCN loss is 52.5 pp). GILT is also stable (51.61% at 2 dB versus 50.74% clean on the four-graph average; 78.11% versus 77.93% on Cora). Section 5.4 shows that most of the GNN collapse is an artifact of L1 normalization. Under the hardened protocol the noise family is still where Ephris has its largest advantage (+6.06 pp over the best baseline), precisely because the baselines see noisy L1-normalized inputs while Ephris uses raw features.

**Query prior.** A long-tailed query prior slightly improves accuracy for every method (Ephris +1.92 pp) and has almost no effect on ECE (+0.002 for Ephris). Class-balanced context with imbalanced queries is therefore benign; the family gap is +2.64 pp.

**Context imbalance.** A 20:1 context imbalance hurts every method. Ephris loses 6.03 pp on average (worst 10.14 pp on Cornell), GraphSAGE 8.53 pp, GCN 10.95 pp, APPNP 10.55 pp, LP 5.54 pp, and the MLP 13.33 pp. On Reed98, where the two classes have a 20:1 context ratio and the query prior is balanced, every method collapses to about 21.5%, which is the minority-class prior; this is a prior-reversal failure rather than a structure failure. The family gap is +6.42 pp.

**Degree strata.** Restricting queries to the top 25% of nodes by degree slightly helps accuracy for Ephris (-2.70 pp gap, meaning shifted accuracy is higher than clean) and hurts the bottom 25% only slightly (+0.47 pp on the four-graph average, although Cora bottom-25 loses 2.02 pp). For GNNs, the top-25 stratum is much harder on WebKB (for example, Texas: GraphSAGE +20.29 pp, APPNP +28.26 pp; Wisconsin: GraphSAGE +11.34 pp, APPNP +18.65 pp), and GILT degrades on both strata. The family gap is +4.38 pp.

**Budget.** The largest failures occur here, and the hardened baselines make them sharper. On Cora, Ephris reaches 20.75% at k = 1 (LP 38.99%, APPNP 33.48%), 40.96% at k = 3 (APPNP 68.34%, LP 60.85%, GILT 64.88%), 71.34% at k = 10 (GPRGNN 76.79%), and 78.23% at k = 20 (APPNP 80.69%). On Cornell and Texas, the MLP is better at k = 3 and k = 10 (Cornell 44.64% and 76.94% vs 42.06% and 68.17%; Texas 59.22% and 76.06% vs 49.80% and 69.72%), and Wisconsin at k = 10 (73.43% vs 71.78%). At k = 1 and k = 3 Ephris remains the best method on WebKB, because these graphs have only five classes and 183 to 251 nodes, so one or three labels per class still cover a large fraction of the graph. The budget failure is therefore specific to multi-class graphs with small k, exactly the regime that the CSBM analysis predicts: with k = 1 the context has seven nodes on Cora, which is too few for the model to estimate class-conditional neighborhoods, while label propagation and APPNP can still use the graph structure globally. Over the 16 budget cells (k in {1, 3, 10, 20}), Ephris is 3.95 pp below the best hardened baseline.

### 5.3 Robustness and calibration summary

Table 6 aggregates the 64 distribution-shift cells (16 shifted configurations x 4 graphs) for the hardened comparison. Ephris attains the best or tied accuracy in 48 of 64 cells (46 strictly best and 2 ties, one with H2GCN and one with the MLP); the remaining 16 cells are won by the MLP (6), GPRGNN (5, one of them tied with H2GCN), APPNP (3), GraphSAGE (1), and LP (1). Its paired margin over the best hardened baseline is +1.79 pp (n = 192 pairs, 95% CI [+0.60, +2.94], 124 wins, 55 losses, 13 ties, p = 3 x 10^-6), and its ECE is lower by 0.0351 (p < 10^-4). Over the same 64 cells the mean accuracy of Ephris is 79.58%, versus 73.40% for H2GCN, 71.36% for GraphSAGE, 68.64% for the MLP, 68.28% for GPRGNN, 55.97% for APPNP, and 47.34% for LP. For reference, under the earlier fixed-protocol baselines on the same 64 cells, Ephris was best or tied in 53 of 64 cells with a mean margin of +5.35 pp; hardening the baselines reduces the margin by more than half but leaves the ordering and the significance intact. Per dataset, Ephris is ahead on Cornell (+2.80 pp), Texas (+2.50 pp), and Wisconsin (+6.74 pp), and behind on Cora (-2.67 pp), where the budget cells dominate.

Calibration behaves differently from accuracy. Ephris has lower ECE than every hardened baseline over the 64 cells (0.0970 versus 0.1303 for H2GCN, 0.1338 for GraphSAGE, 0.1486 for GPRGNN, 0.1533 for MLP, 0.1774 for LP, and 0.1872 for APPNP), and in the paired comparison the ECE reduction is 0.033 to 0.090 (all p < 10^-4). However, the per-family ECE gaps show where calibration fails: degree top-25 (+0.076), budget k = 1 (+0.099), and budget k = 3 (+0.073). Feature noise and homophily change ECE by at most 0.012 for Ephris, and query prior and context imbalance by at most 0.006. In other words, graph ICL is well calibrated on average under structural shift, but its confidence is not reliable when the query set is degree-biased or when the context is extremely small. Against the second backbone, Ephris exceeds GILT by +33.23 pp on the distribution-shift cells (n = 144, 95% CI [+30.46, +35.97], p < 10^-3), a gap that reflects GILT's low clean accuracy on WebKB as well as its shift behaviour.

### 5.4 The normalization artifact

The feature-noise result in Section 5.2 deserves a separate analysis. The official protocol row-normalizes features to unit L1 norm. When isotropic Gaussian noise is added, the row norm grows with the noise variance, so dividing by the L1 norm shrinks the signal along with the noise and amplifies the relative noise level. We reran the noise experiment for GCN, GraphSAGE, and MLP with row-L2, per-feature z-score, and PCA-128 normalization (Table 7). Under L2 normalization, GCN loses only 2.14 pp at 2 dB on the four-graph average (60.73% to 58.59%), GraphSAGE 4.87 pp (80.95% to 76.08%), and the MLP 6.78 pp (80.45% to 73.67%), compared with 18.88, 13.63, and 26.11 pp under L1. On Cora at 2 dB, GCN-L1 reaches 34.93% while GCN-L2 reaches 87.93%, a 53 pp difference caused solely by input normalization. Ephris uses raw features and is unaffected by this artifact (87.82% to 84.49% on the four-graph average), and GILT uses PCA plus batch normalization and is also stable (50.74% to 51.61% on the same average). The correct conclusion is therefore not that graph ICL is intrinsically noise-robust, but that the L1 protocol makes GNN baselines look fragile under feature noise.

### 5.5 What the stress test establishes

Taken together, the stress test supports a revised hypothesis. Graph ICL is not fragile under structural shift in general; with hardened baselines it is still the most accurate and best-calibrated method in 48 of 64 shifted cells, and its degradation under homophily, noise, query prior, and degree shift is smaller than that of tuned GNNs. Its robustness has a boundary, and the boundary is predictable from the discriminant and the context size: it fails when the context is too small to estimate class-conditional structure on a multi-class graph (Cora k <= 3, and more generally the budget family), when the context class ratio reverses the query prior on a binary graph (Reed98 20:1), and for calibration when queries are high-degree or the context is minimal. This boundary is the target for the training-free corrections studied next.

---
## 6. Training-Free Corrections: What Helps, What Does Not, and Why

### 6.1 Design and matched controls

We study three corrections that leave the pretrained weights untouched: context selection by personalized PageRank (F1), label-propagation fusion (F2), and temperature scaling of the context posterior (F3). F2 and F3 are evaluated on four graphs (Cora, Cornell, Texas, Wisconsin), the thirteen shifted configurations of the shift suite (four homophily levels, two noise levels, query prior, context imbalance, two degree strata, and budget k in {3, 5, 10}), and two seeds (42, 0), giving 104 shifted cells per method (Table 8). Every correction that estimates a parameter from labels must hold out part of the context, and the holdout itself changes accuracy and calibration. We therefore compare each fix with two references: the full-context Ephris, and a matched control Ephris-75 that receives the same 75% fit-context but no correction. The difference between a fix and Ephris-75 is the effect of the fix; the difference between Ephris-75 and Ephris is the price of holding out labels. Reporting only the first comparison would attribute the holdout cost to the fix.

### 6.2 Overall effect of the fixes

Against full-context Ephris, every method that holds out labels loses accuracy: Ephris-75 loses 1.78 pp (95% CI [−2.71, −0.90], p = 3 x 10^-4), and F2, F3, F3a, and their combination inherit that loss (Table 8). Relative to the matched control, accuracy and calibration separate cleanly. Always-on LP fusion changes accuracy by −0.45 pp (95% CI [−1.41, +0.46], p = 0.28) and raises ECE by +0.0251 (95% CI [+0.0155, +0.0348], p = 7 x 10^-6): averaged over all shifted cells, fusion is not a fix. Temperature scaling cannot change the predicted class and has zero accuracy effect by construction; it removes about 70% of the calibration cost of the holdout (dECE = −0.0105, 95% CI [−0.0238, +0.0043], p = 4.3 x 10^-4). A variant with a 10% holdout when the context has at least 200 nodes and 25% otherwise (F3a) loses only 0.07 pp relative to Ephris-75 and reduces ECE by 0.0079 (p = 0.0019). Two conclusions follow. Post-hoc scaling repairs the calibration that the holdout destroys but cannot repair accuracy, and LP fusion only makes sense where label propagation is a better predictor than the backbone.

### 6.3 Where LP fusion helps: the Cora low-budget regime

The per-cell breakdown shows that the average hides a sharp regime effect. F2 meets the G4 criterion (at least +2 pp accuracy without an accuracy drop, or a 20% ECE reduction at unchanged accuracy) in only 4 of 52 graph-configuration cells, and all four are budget cells. On Cora, F2 raises accuracy by +18.0 pp at k = 3 (34.9% to 52.9%), +4.9 pp at k = 5 (56.6% to 61.5%), and is neutral at k = 10 (−1.2 pp). Elsewhere it is harmful: relative to Ephris-75 the per-graph change is +2.53 pp on Cora, −1.66 pp on Cornell, −1.63 pp on Texas, and −1.04 pp on Wisconsin, and the family averages are negative for homophily (−0.57), feature noise (−1.04), query prior (−0.32), and context imbalance (−0.71). The pattern matches the CSBM analysis: LP helps when the graph is homophilous enough that propagation is informative, the number of classes is large enough that k labels per class starve the backbone, and the budget is small enough that the propagation prior dominates the backbone estimate. WebKB graphs have five classes and fewer than 260 nodes, so three labels per class already cover a large part of the graph and the backbone is not starved; Cora has seven classes and a 21-node context at k = 3. This is the regime that the pre-registered trigger is designed to isolate.

### 6.4 Regime-aware fusion: pre-registered F2R and cross-validated F2R-CV

**Pre-registered trigger and F2R.** Before running the experiment we fixed a label-free trigger that fires when the observable context size per class k_hat is between 2 and 5, the number of classes C is at least 3, and the feature homophily ratio h_feat is at least 1.5. When the trigger fires, F2R selects the fusion weight lambda between the Ephris posterior and the label-propagation posterior by cross-validation inside the context and applies the fused posterior to the queries; when it does not fire, F2R is exactly Ephris. The experiment covers seven graphs, k in {3, 5}, three seeds (42, 0, 1), and five methods, for 210 records (Table 9). The trigger fires in 18 of 42 (dataset, level, seed) cells — every k = 3 and k = 5 cell of Cora, Citeseer, and PubMed — and in none of the remaining 24 cells, where the output is bit-identical to Ephris. Over the full 14 (dataset, level) cells, F2R improves accuracy by +1.42 pp over Ephris (95% CI [−0.57, +3.53], p = 0.23; dataset-stratified bootstrap +1.42 pp, 95% CI [−1.12, +4.39]) and raises ECE by +0.0095 (p = 0.45); always-on F2 loses 1.19 pp (p = 0.74), and Ephris-75 loses 3.05 pp (p = 0.0057). The gain is concentrated on Cora (+8.44 pp) and PubMed (+5.44 pp) and turns negative on Citeseer (−3.91 pp). Per-seed inspection shows two avoidable causes. First, the fusion weight is chosen from 3 to 7 calibration nodes when k = 3 and the choice is noisy: on Citeseer at k = 3 with seed 42 the context has 6 nodes and the calibration set 6 nodes, F2R selects lambda = 1.0 (pure label propagation), and accuracy drops by 16.6 pp. Second, when the selected weight is zero the deployed predictor still uses the 75% fit-context, so 5 of the 18 triggered cells pay about 3 pp for a correction that was not applied.

**Pre-registered F2R-CV.** Both defects have the same origin: selection and deployment share a single small holdout. We therefore pre-registered a second variant, F2R-CV, that keeps the trigger unchanged and changes only the estimation procedure. Inside the context it runs a three-fold stratified cross-validation: for each fold it fits Ephris and LP on the other two folds, evaluates each candidate weight lambda in {0, 0.25, 0.5, 0.75, 1} on the held-out fold, pools the out-of-fold predictions over the three folds, and selects the weight with the highest pooled accuracy (ties broken by lower negative log-likelihood). The selected weight is then deployed on the full context, so that lambda = 0 reproduces Ephris exactly and the holdout costs nothing at deployment. The same out-of-fold fused probabilities are used to fit the temperature of F2R-CV+T. The experiment covers the three graphs on which the trigger fires (Cora, Citeseer, PubMed), k in {3, 5}, and three seeds, for 36 records; it was pre-registered before any F2R-CV result existed.

**Results.** Over the six triggered cells (three graphs x k in {3, 5} x three seeds, 18 records), F2R-CV improves accuracy by +10.06 pp over Ephris (49.88% to 59.94%; 95% CI [+6.72, +13.82]; 17 wins, 1 loss; p = 2.3 x 10^-5; dataset-stratified bootstrap +10.06 pp, 95% CI [+4.19, +16.72]) and does not raise ECE (dECE = −0.0045, p = 0.90). Relative to F2R on the same records the gain is +6.74 pp (95% CI [+3.83, +10.07], 16 wins, 2 losses, p = 1.1 x 10^-4). The improvement is positive in every one of the six (dataset, level) cells: +22.99 pp on Cora at k = 3 (41.07% to 64.06%), +10.46 pp on Cora at k = 5 (56.89% to 67.35%), +10.61 pp on PubMed at k = 3 (53.59% to 64.20%), +7.94 pp on PubMed at k = 5 (59.48% to 67.42%), +3.86 pp on Citeseer at k = 3 (41.32% to 45.18%), and +4.52 pp on Citeseer at k = 5 (46.90% to 51.42%). The selected weight is stable: it is positive in 16 of 18 records (0.25 in five, 0.5 in four, 0.75 in six, and 1.0 in one) and zero in two. The case that produced the worst F2R failure, Citeseer at k = 3 with seed 42, now selects lambda = 0.25 from 18 out-of-fold predictions and reaches 49.0% against 42.9% for Ephris and 26.4% for F2R. The single losing seed is Citeseer at k = 3 with seed 1, where cross-validation selects lambda = 0 and F2R-CV returns 44.5% against 44.7% for Ephris, which is the intended behaviour when the out-of-fold evidence does not support fusion. Calibration moves with the data rather than uniformly: F2R-CV lowers ECE on PubMed (0.164 to 0.076) and leaves it nearly unchanged on Citeseer (0.048 to 0.055), but raises it on Cora (0.073 to 0.140), where the fused posterior is more confident than the empirical accuracy warrants. The mean ECE over the triggered cells does not increase (0.0905 versus 0.0951). Temperature scaling fitted on the out-of-fold fused probabilities (F2R-CV+T) leaves accuracy unchanged and raises ECE by +0.0256 relative to Ephris (p = 0.09) and by +0.0301 relative to F2R-CV (p = 0.23); the fitted temperature ranges from 0.33 to 2.80 across the 18 records, because out-of-fold fusion on two-thirds of the context is systematically less confident than the full-context fusion that is deployed. Temperature scaling therefore repairs the calibration cost of a holdout only when the predictor is unchanged (Section 6.2) and does not transfer across the change in fusion context.

### 6.5 Negative result: context selection by personalized PageRank

F1 replaces the random context with the top-k context nodes ranked by personalized PageRank, with k = 5, on four graphs, six configurations (clean, four homophily levels, feature noise at 5 dB), and two seeds, for 48 cells. Relative to a random context of the same size, PPR selection changes accuracy by −2.17 pp (95% CI [−5.20, +0.83], 20 wins and 27 losses, p = 0.166). The effect is strongly graph-dependent: on clean graphs PPR gains +4.4 pp on Texas but loses 9.1 pp on Cora and 9.9 pp on Wisconsin, and it gains +17.5 pp on Texas at h = 0.7. Selecting context nodes by structural centrality is therefore not a reliable training-free fix in the form tested: the nodes with the highest PageRank are not necessarily the most informative labels, and on homophilous citation graphs they can concentrate the context in the densest part of one class.

### 6.6 What training-free correction can and cannot do

Taken together, the fix study defines a narrow operating envelope. Training-free correction helps when three conditions hold at once: the graph is homophilous enough that label propagation is informative, the class count and context size starve the backbone (small k on a multi-class graph), and the fusion weight can be estimated without giving up the context. The pre-registered trigger captures these conditions from label-free statistics (C >= 3, h_feat >= 1.5, 2 <= k_hat <= 5) and turns the correction off everywhere else, at zero cost when it does not fire. Within the triggered regime the cross-validated weight removes the two avoidable costs of F2R and adds +10.06 pp over Ephris on the triggered cells without raising ECE; temperature scaling does not improve the fused posterior, because a temperature fitted on out-of-fold fusion does not transfer to the full-context fusion. Outside the regime, no training-free post-processing recovers the accuracy that the context cannot supply: temperature scaling restores calibration but not accuracy, always-on fusion hurts both, and PageRank context selection hurts accuracy on average. This boundary is itself a result about graph ICL: the method's failures under small budgets are information failures of the context, not decision-rule failures that a post-hoc layer can repair.

## 7. Discussion and Limitations

**What graph ICL is.** Our results support a simple characterization: graph ICL behaves as a structure-adaptive feature classifier. Its structure gain is governed by the neighbor-mean discriminant |C h - 1|/(C - 1), it degenerates to a feature classifier when the discriminant vanishes, and it outperforms tuned GNNs under shift because it does not over-propagate when structure is weak. This characterization explains the otherwise puzzling pattern in the stress test, where the method that is most accurate under shift is also the one that loses to label propagation and APPNP at the smallest budgets: graph ICL's advantage comes from combining features and a small amount of structure, and when the context is too small to estimate class-conditional structure, methods that propagate globally do better.

**Implications for evaluation.** Three methodological lessons follow. First, feature normalization must be controlled when comparing graph ICL with GNNs under feature noise; the L1 protocol can make GNNs look far more fragile than they are. Second, fixes that hold out context labels must be compared with a matched control that receives the same reduced context, otherwise the cost of the holdout is attributed to the fix. Third, baseline strength matters: hardening the baselines with cross-validated hyperparameters and two heterophily-specific GNNs cut the mean shift margin from +5.35 pp to +1.79 pp and the number of best cells from 53/64 to 48/64, without changing the qualitative conclusion. Reporting only the fixed-protocol baselines would have overstated the robustness of graph ICL.

**When training-free correction helps.** The fix study gives a precise answer: LP fusion helps when the graph is homophilous enough that label propagation is informative, the number of classes is large enough that k labels per class starve the backbone, and the budget is small enough that the propagation prior dominates the backbone estimate. The label-free trigger that we pre-registered captures the first two conditions (feature homophily ratio >= 1.5, C >= 3) and the observable context size captures the third (2 <= k_hat <= 5). The pre-registered version, F2R, gains +1.42 pp on the budget grid but pays a holdout cost and mis-selects the fusion weight when the calibration set has 3-7 nodes; the cross-validated variant F2R-CV removes both defects and reaches +10.06 pp over Ephris on the triggered cells (17 wins, 1 loss, p = 2.3 x 10^-5) with ECE not higher than Ephris (0.0905 versus 0.0951). The calibration cost of fusion is real and is not removed by a temperature fitted out-of-fold (+0.0256 ECE), because out-of-fold fusion does not match the deployed full-context fusion.

**Limitations.** Several limitations should be stated plainly. (i) The study uses two backbones, Ephris and GILT; GILT's released default configuration reproduces the published 5-shot numbers only within 3-12 pp on citation graphs, so the second-backbone evidence is weaker than the primary evidence, and the findings may differ for larger graph foundation models or for models pretrained with different synthetic priors. (ii) The shift operators are synthetic perturbations (rewiring, Gaussian noise, resampling), not naturally occurring distribution shifts; they allow controlled attribution but do not capture all forms of real-world drift. (iii) The shift comparison with hardened baselines covers four graphs and three seeds; Reed98 is evaluated with the original protocol only, and Coauthor-CS could not be included because a single inference takes more than 11 minutes on our hardware. (iv) The F3 and F1 fix experiments use two seeds (42, 0); F3 covers 112 cells including clean and F1 covers 48 cells (six configurations), while the F2R/F2R-CV experiments use three seeds on seven graphs but only the budget cells k in {3, 5}. The trigger was therefore not evaluated on the other shift families: it cannot fire when k_hat > 5, but it can fire on a non-budget cell whose context size happens to lie in [2, 5] (for example a homophily cell with k = 5), and measuring that false-positive rate is left for future work. (v) The CSBM propositions are first-moment arguments; they ignore feature correlations and higher-order structure, which is why the real-graph correlation, while strong within datasets, is not one across datasets. (vi) We did not evaluate conformal prediction or other distribution-free calibration methods; temperature scaling was chosen as the simplest training-free baseline.

**Future work.** Three directions follow directly. First, the trigger could be extended with a label-free estimate of label-propagation reliability (for example based on mean degree and feature homophily), which is the quantity that separates the Citeseer k = 3 failure from the Cora and PubMed gains. Second, the discriminant analysis suggests a structural curriculum for pretraining graph ICL models, in which synthetic pretraining graphs cover h near 1/C so that the model learns when to ignore structure. Third, the stress-test protocol can be extended to edge-level and graph-level tasks and to naturally occurring shifts such as temporal drift in citation networks.

---

## 8. Conclusion

We studied graph in-context learning through the lens of structural bias, structural shift, and training-free correction. On synthetic CSBM graphs and rewired real graphs, the structure gain of graph ICL is non-monotone in homophily and vanishes at h = 1/C, where the neighbor-mean discriminant (C h - 1)/(C - 1) is zero; two propositions show that the neighbor-mean signal equals alpha = (C h - 1)/(C - 1) times the class mean and that the Bayes structure gain is monotone in |alpha|, and the relation predicts within-graph rank order on real data. Under six families of structural shift and with hardened baselines, Ephris is the most accurate and best-calibrated method in 48 of 64 cells, with a paired margin of +1.79 pp over the best hardened baseline and lower ECE than every baseline, but it fails sharply on multi-class graphs with small budgets and under extreme context imbalance, and its calibration degrades for high-degree queries and minimal context. A normalization control shows that part of the apparent noise robustness of graph ICL in prior protocols is an artifact of L1 input normalization. Among training-free corrections, a pre-registered regime-aware LP fusion gains +1.42 pp on the budget grid at a small calibration cost, its cross-validated variant F2R-CV improves accuracy by +10.06 pp on the triggered budget cells (17 wins, 1 loss, p = 2.3 x 10^-5) without raising ECE, temperature scaling only restores the calibration cost of held-out context when the predictor is unchanged and does not transfer to the fused posterior, and PageRank-based context selection is harmful. Graph ICL is therefore a strong and robust default under structural shift, with a predictable boundary that training-free fixes can narrow but not remove. The code, shift operators, and all result files are available in the accompanying repository.

---

## Declarations

**Data availability.** All datasets used in this study are public (Cora, Citeseer, PubMed, Cornell, Texas, Wisconsin, Reed98). The shift operators, evaluation scripts, and result JSON files are available in the repository `graph-icl-shift`.

**Code availability.** The repository contains the scripts for the baseline suite, the CSBM experiments, the shift stress test, the normalization control, the training-free fixes, the theoretical checks, the statistical analysis, and the figures. Pretrained weights for Ephris and GILT are not redistributed; the README describes how to obtain them from their original releases.

**Competing interests.** The author declares no competing interests.

**Funding.** This research received no external funding.

**Author contributions.** Fengrui Dong designed the study, implemented the experiments, analyzed the results, and wrote the manuscript.

---

## References

[1] Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., et al. Language Models are Few-Shot Learners. NeurIPS, 2020.

[2] Garg, S., Tsipras, D., Liang, P., Valiant, G. What Can Transformers Learn In-Context? A Case Study of Simple Function Classes. NeurIPS, 2022.

[3] Akyürek, E., Schuurmans, D., Andreas, J., Ma, T., Zhou, D. What Learning Algorithm Is In-Context Learning? Investigations with Linear Models. ICLR, 2023.

[4] von Oswald, J., Niklasson, E., Randazzo, E., Sacramento, J., Mordvintsev, A., Zhmoginov, A., Vladymyrov, M. Transformers Learn In-Context by Gradient Descent. ICML, 2023.

[5] Müller, S., Hollmann, N., Arango, S. P., Grabocka, J., Hutter, F. Transformers Can Do Bayesian Inference. ICLR, 2022.

[6] Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Gao, H. P., Hutter, F. Accurate Predictions on Small Data with a Tabular Foundation Model. Nature, 2025.

[7] Lee, et al. Ephris: Message Passing Does More with Less for In-Context Learning on Graphs. arXiv:2609.37057, 2026.

[8] GILT: An LLM-Free, Tuning-Free Graph Foundational Model for In-Context Learning. arXiv:2510.04567, 2025.

[9] Node4All: A Universal Graph Model for Node-Level Tasks. arXiv:2607.17272, KDD 2026.

[10] NodePFN: A Prior-Data Fitted Network for Graph Node-Level Tasks. arXiv:2604.19028, 2026.

[11] Acacia: A Graph Foundation Model Trained from Scratch on Web Graphs. arXiv:2609.30894, 2026.

[12] GTAlign: Surprisingly Simple and Effective Multi-Domain Graph Foundation Model through Graph-to-Table Alignment. arXiv:2607.11374, 2026.

[13] Liu, Z., Yu, X., Fang, Y., Zhang, X. GraphPrompt: Unifying Pre-Training and Downstream Tasks for Graph Neural Networks. WWW, 2023.

[14] Sun, X., Cheng, H., Li, J., Liu, B., Guan, J. All in One: Multi-Task Prompting for Graph Neural Networks. KDD, 2023.

[15] Huang, Q., Ren, H., Chen, P., Kržmanc, G., Zeng, D., Liang, P., Leskovec, J. PRODIGY: Enabling In-Context Learning over Graphs. NeurIPS (Spotlight), 2023.

[16] Zhao, J., Zhu, Z., Galkin, M., Mostafa, H., Bronstein, M., Tang, J. GraphAny: A Foundation Model for Node Classification on Any Graph (Fully-Inductive Node Classification on Arbitrary Graphs). ICLR, 2025; arXiv:2405.20445.

[17] Tang, J., Yang, Y., Wei, W., Shi, L., Su, L., Cheng, S., Yin, D., Huang, C. GraphGPT: Graph Instruction Tuning for Large Language Models. SIGIR, 2024.

[18] NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era. arXiv:2609.39673, 2026.

[19] Deshpande, Y., Sen, S., Montanari, A., Mossel, E. Contextual Stochastic Block Models. NeurIPS, 2018.

[20] Baranwal, A., Fountoulakis, K., Jagannath, A. Graph Convolution for Semi-Supervised Classification: Improved Linear Separability and Out-of-Distribution Generalization. ICML, 2021.

[21] Baranwal, A., Fountoulakis, K., Jagannath, A. Effects of Graph Convolutions in Deep Networks. NeurIPS, 2022.

[22] Oono, K., Suzuki, T. Graph Neural Networks Exponentially Lose Expressive Power for Node Classification. ICLR, 2020.

[23] Cai, C., Wang, Y. A Note on Over-Smoothing for Graph Neural Networks. arXiv:2006.13318, 2020.

[24] Abu-El-Haija, S., Perozzi, B., Kapoor, A., Alipourfard, N., Liao, K., Harutyunyan, H., Steeg, G. V., Galstyan, A. MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing. ICML, 2019.

[25] Chien, E., Peng, W.-C., Li, P., Milenkovic, O. Adaptive Universal Generalized PageRank Graph Neural Network. ICLR, 2021.

[26] Pei, H., Wei, B., Chang, K. C.-C., Lei, Y., Yang, B. Geom-GCN: Geometric Graph Convolutional Networks. ICLR, 2020.

[27] Zhu, J., Yan, Y., Zhao, L., He, M., Li, L., Cui, B. Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs. NeurIPS, 2020.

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

[55] Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.

[56] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. Graph Attention Networks. ICLR, 2018.

[57] Hamilton, W. L., Ying, R., Leskovec, J. Inductive Representation Learning on Large Graphs. NeurIPS, 2017.

[58] Klicpera, J., Bojchevski, A., Günnemann, S. Predict Then Propagate: Graph Neural Networks Meet Personalized PageRank. ICLR, 2019.

[59] Yang, Z., Cohen, W. W., Salakhutdinov, R. Revisiting Semi-Supervised Learning with Graph Embeddings. ICML, 2016.

[60] Sen, P., Namata, G., Bilgic, M., Getoor, L., Galligher, B., Eliassi-Rad, T. Collective Classification in Network Data. AI Magazine, 29(3), 2008.

[61] Craven, M., DiPasquio, D., Freitag, D., McCallum, A., Mitchell, T., Nigam, K., Slattery, S. Learning to Extract Symbolic Knowledge from the World Wide Web. AAAI, 1998.

[62] Giles, C. L., Bollacker, K. D., Lawrence, S. CiteSeer: An Automatic Citation Indexing System. ACM DL, 1998.

[63] Fey, M., Lenssen, J. E. Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop, 2019.

[64] Hu, W., Fey, M., Zitnik, M., Dong, Y., Ren, H., Liu, B., Catasta, M., Leskovec, J. Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS, 2020.

---

## Figure captions

**Fig. 1.** Clean accuracy on seven public graphs under high and low label budgets (mean over five seeds; hardened baseline protocol) for Ephris and the strongest hardened baselines (MLP, H2GCN, GPRGNN, GraphSAGE, APPNP); the full set of eight baselines is in Table 2. Source: `outputs/e1_baselines.json`, `outputs/e6_hardened_baselines.json`, `outputs/e7_new_graphs.json`; `outputs/figures/fig1_v2_baselines.pdf`.

**Fig. 2.** CSBM structure gain. Left: accuracy of Ephris, its no-edge control, the MLP, and GraphSAGE against homophily h at s = 0.5 (C = 3, high budget). Right: structure gain against the discriminant |C h - 1|/(C - 1) for C in {2, 3, 5}. Source: `outputs/e2_synthetic.json`, `outputs/e2c_c5.json`; `outputs/figures/fig2_v2_csbm.pdf`.

**Fig. 3.** Homophily sweeps on the five core graphs (common target grid h in {0.7, 0.5, 0.3, 0.2}): accuracy of Ephris and the MLP control. Source: `outputs/e3_shift.json`; `outputs/figures/fig3_v2_homophily.pdf`.

**Fig. 4.** Mean OOD gap by shift family for Ephris and the baselines (four core graphs, hardened baselines for GraphSAGE, APPNP, GPRGNN, H2GCN, and MLP). Source: `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`; `outputs/figures/fig4_v2_shift_families.pdf`.

**Fig. 5.** Normalization control for feature noise on Cora: GCN, GraphSAGE, and MLP under L1, L2, z-score, and PCA-128 input normalization, with Ephris and GILT for reference. Source: `outputs/e3c_noise_control.json`; `outputs/figures/fig5_v2_noise_control.pdf`.

**Fig. 6.** Training-free correction. Left: Cora low-budget accuracy at k = 3 and k = 5 for Ephris, the matched control Ephris-75, F2, F2R, and F2R-CV (three seeds). Right: distribution of F3's relative ECE change against the matched control across shifted cells. Source: `outputs/e4_fixes.json`, `outputs/e8_f2r.json`, `outputs/e8b_f2rcv.json`; `outputs/figures/fig6_v2_fixes.pdf`.
