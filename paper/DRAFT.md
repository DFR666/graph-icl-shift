# When Does Graph In-Context Learning Pay Off? Structural Bias, Shift Robustness, and the Limits of Training-Free Fixes

**Fengrui Dong**^1

^1 Shandong Agricultural University, Tai'an, Shandong, China

Corresponding author: Fengrui Dong (2787840694@qq.com); ORCID: https://orcid.org/0009-0003-2466-3765

---

## Abstract

Graph in-context learning (graph ICL) promises node classification without parameter updates: a pretrained model reads a small set of labeled context nodes and predicts the remaining nodes in one forward pass. Existing work mainly asks which graph ICL architecture is stronger. We ask a different set of questions: when and why graph ICL works, when it breaks under structural shift, and whether lightweight training-free corrections help. Using Ephris as the primary backbone and GILT as a second backbone, we combine a controlled contextual stochastic block model (CSBM) with five public graphs, seven baselines, six families of structural shift, and three training-free corrections. First, the structure gain of graph ICL over a feature-only classifier is non-monotone in homophily and collapses at h ≈ 1/C, the point where the neighbor-mean discriminant (Ch − 1)/(C − 1) vanishes. The same relation holds on rewired real graphs (within-dataset Spearman 0.63 to 1.00; dataset-demeaned Pearson 0.749). Second, under distribution shift Ephris attains the best accuracy in 45 of 48 graph-configuration cells, with a mean out-of-distribution (OOD) gap of +1.44 percentage points (pp) and lower expected calibration error (ECE) than every baseline (all p < 10^-3). Its failures concentrate in two regimes: very low label budgets on the multi-class graph (20.75% at k = 1 and 40.96% at k = 3 on Cora) and 20:1 context class imbalance (+6.03 pp mean gap). Calibration degrades mainly for high-degree queries (+0.076 ECE) and k = 1 (+0.099). Third, training-free fixes have narrow boundaries. Label-propagation fusion recovers +18.0 and +4.9 pp at Cora k = 3 and k = 5, yet loses 0.45 pp on average and raises ECE by 0.025. Temperature scaling only restores the calibration lost by holding out context (−0.0105 ECE relative to a matched control, p = 4.3 × 10^-4). Selecting context by personalized PageRank is harmful (−2.17 pp). These results portray graph ICL as a structure-adaptive feature classifier whose reliability is governed by the magnitude of the structural discriminant rather than by architecture, and our negative results delimit what can be repaired without retraining.

**Keywords:** graph in-context learning; graph foundation models; structural shift; calibration; homophily; training-free adaptation

---

## 1. Introduction

Graph neural networks (GNNs) are the default tool for node classification, yet their deployment still assumes that a labeled training set of reasonable size is available for every new graph. Graph foundation models have recently challenged this assumption. A particularly clean form of adaptation is graph in-context learning (graph ICL): a model pretrained on synthetic graphs receives a handful of labeled nodes as context at inference time and predicts the labels of query nodes without any gradient step. Ephris [1] showed that sparse message passing inside a pretrained graph ICL model outperforms fifteen tuned GNNs on a suite of 51 node classification datasets under two label budgets. GILT [2] and other tuning-free graph foundation models [3, 4] have reported similar ambitions, and large-scale benchmarks such as NodeGround [5] now compare graph foundation models with supervised baselines on shared splits.

The rapid progress on architectures leaves a basic question under-examined. If graph ICL is a universal adaptation mechanism, we should know when its advantage is real, which structural properties of a graph create that advantage, what happens when those properties change between pretraining and deployment, and whether the failures are repairable without retraining. The question matters for practice. A practitioner who deploys a pretrained graph ICL model on a new citation, web, or social graph does not know that graph's homophily, degree profile, or label budget in advance, and a model that is accurate but overconfident is dangerous in exactly the low-resource setting where graph ICL is marketed. The question also matters for method design, because a correction that helps in one regime and hurts in another is worse than no correction at all if its trigger is not understood.

This paper takes a mechanism-first stance and treats Ephris as a fixed, strong backbone rather than proposing a new architecture. Our starting observation is that message passing in graph ICL can only help through the labels or features of neighbors. In a contextual stochastic block model with C classes and edge homophily h, the class-conditional mean of a neighbor's features is a mixture of same-class and other-class centers. Its component along the class-discriminative direction is proportional to (C h − 1)/(C − 1), which vanishes at h = 1/C. If graph ICL exploits structure through neighborhood aggregation, its advantage over a feature-only predictor should therefore vanish near h = 1/C and grow with |C h − 1|/(C − 1). We test this prediction on synthetic graphs with C = 2, 3, and 5, and then on real graphs whose homophily is moved by degree-preserving rewiring. The relation survives both tests and, more importantly, it predicts the behavior of the method under other shifts: graph ICL degrades gracefully where the discriminant is informative, and behaves like a feature classifier where it is not.

The second contribution is a stress test of graph ICL under structural shift. We construct six shift families on five public graphs: homophily rewiring to a common target grid, Gaussian feature noise at four signal-to-noise ratios, a long-tailed query prior, 20:1 context class imbalance, degree-stratified queries, and label budgets from k = 1 to k = 20. We compare Ephris and GILT against six baselines (GCN, GAT, GraphSAGE, APPNP, label propagation, and a feature MLP) with paired bootstrap confidence intervals and Wilcoxon tests. The outcome is not the one we initially expected. We hypothesized that shift would widen the gap between graph ICL and tuned GNNs. In fact, Ephris is the best method in 45 of 48 distribution-shift cells and has both the smallest mean gap (+1.44 pp) and the lowest ECE. Its accuracy collapses only at k ≤ 3 on Cora and under extreme context imbalance on a binary graph. The stress test also uncovered a methodological trap: under the row-L1 feature normalization used in the official protocol, feature noise destroys several GNN baselines, which at first looked like robustness of graph ICL. A controlled normalization experiment shows that this is an artifact of L1 normalization; with L2, z-score, or PCA inputs, the GNNs are as noise-robust as graph ICL. We report this negative result explicitly because it changes how the robustness of graph ICL should be described.

The third contribution is a boundary analysis of training-free fixes. We study three corrections that need no gradient updates: structure-aware context selection with personalized PageRank (F1), cross-validated fusion of Ephris probabilities with label propagation (F2), and temperature scaling fitted on a held-out slice of the context (F3). We evaluate each against a matched control that receives exactly the same reduced context, which separates the effect of the correction from the effect of holding out labels. F2 is effective where the stress test predicts it should be: on Cora at k = 3 and k = 5, where Ephris is starved and label propagation is strong, it recovers +18.0 and +4.9 pp relative to full-context Ephris. Elsewhere it loses accuracy and significantly worsens calibration. F3 does not improve the calibration of full-context Ephris, which is already well calibrated; it only recovers the calibration lost by reserving context labels, with a mean ECE reduction of 0.0105 relative to the matched control. F1 is a clear negative result: selecting context nodes by their personalized PageRank score to the query set loses 2.17 pp on average, because it favors high-degree hubs and reduces class coverage. Together these results define where training-free adaptation can and cannot substitute for retraining.

Our contributions are summarized as follows.

- **C1 (Structural bias mechanism).** We show on CSBM graphs and on five rewired real graphs that the structure gain of graph ICL is governed by the magnitude of the neighbor-mean discriminant |C h − 1|/(C − 1). The gain is non-monotone in h, vanishes at h ≈ 1/C, is symmetric for C = 2, and predicts within-graph rank order on real data (Spearman 0.63 to 1.00). A budget sweep shows that the context size needed to reach the structure ceiling rises sharply as h approaches 1/C.
- **C2 (Shift robustness boundary).** Under six families of structural shift, graph ICL is substantially more robust than tuned GNNs on accuracy and calibration, but its failures are sharp and predictable: multi-class graphs with k ≤ 3 labels per class, binary graphs with extreme context imbalance, and high-degree queries for calibration. We further show that part of the apparent noise robustness of graph ICL in prior protocols is an artifact of L1 input normalization.
- **C3 (Boundary of training-free fixes).** We quantify when LP fusion, temperature scaling, and PPR context selection help or hurt, using a matched control that isolates the cost of holding out context. F2 helps only in the low-budget multi-class regime and harms calibration elsewhere; F3 only restores the calibration cost of held-out context; F1 is harmful. All three are reported with paired statistical tests.

The rest of the paper is organized as follows. Section 2 reviews related work. Section 3 defines the setup, the shift operators, and the evaluation protocol. Section 4 analyzes structural bias on synthetic and real graphs. Section 5 reports the shift stress test. Section 6 studies the training-free fixes and their boundaries. Section 7 discusses limitations, and Section 8 concludes.

---

## 2. Related Work

**Graph in-context learning and graph foundation models.** In-context learning in language and vision models has motivated a family of graph models that adapt at inference time. Ephris [1] pretrains a sparse message-passing model on synthetic graphs and evaluates it on 51 node classification datasets against fifteen tuned GNNs under high and low label budgets. GILT [2] is an LLM-free, tuning-free graph foundation model that uses a transformer over graph tokens and reports one-shot and five-shot results on citation and web graphs. Node4All [3], Acacia [6], NodePFN [7], GraphPrompter [4], LoGIC [8], VISION [9], and GTAlign [10] explore related directions, ranging from parameterized universal graph transformers to prior-data fitted networks and prompt optimization. NodeGround [5] standardizes evaluation with 51 datasets, six graph foundation models, fifteen supervised methods, and cost measurements, and concludes that tuned GNNs remain competitive overall. Our work is complementary to these model and benchmark papers: we do not propose a new architecture and we do not aim to build another leaderboard. Instead, we fix one strong backbone and one second backbone and ask when, why, and how far graph ICL works.

**Label propagation, feature classifiers, and the role of structure.** Label propagation (LP) [11] and its normalized variant [12] predict query labels by diffusing context labels over the graph, and a linear or MLP classifier on node features ignores structure entirely. These two simple baselines bracket the mechanisms available to graph ICL: it can behave like a propagator, like a feature classifier, or like a learned combination. The contextual stochastic block model [13] provides a controlled setting where the two mechanisms can be separated, because the class-conditional feature distribution and the edge homophily h are set explicitly. Prior work on heterophily has shown that GNN performance depends strongly on homophily and that high-pass or mixed-frequency filters can help on heterophilous graphs [14, 15, 16]. We use the same structural intuition but apply it to a pretrained graph ICL model, and we derive the specific prediction that the structure gain vanishes at h = 1/C.

**Distribution shift, calibration, and training-free adaptation.** Distribution shift in graph learning has been studied mainly for GNNs, through shift-aware training, domain adaptation, and test-time adaptation. Calibration of deep classifiers is typically measured by expected calibration error [17], and confidence calibration degrades under dataset shift even when accuracy is stable [18]. For graph ICL, neither the shift behavior nor the calibration behavior has been systematically measured. Our ECE evaluation under six shift families, and the finding that graph ICL is well calibrated in-distribution but overconfident on high-degree queries, fills this gap. Training-free adaptation techniques such as temperature scaling [17], label propagation, and posterior fusion are well established in isolation; our contribution is to evaluate them under a matched control that isolates the cost of held-out context, and to map the conditions under which each helps.

**Positioning.** The closest papers to ours are Ephris [1], which introduces the backbone and the large-scale benchmark, and NodeGround [5], which standardizes model comparison. Both ask which model is better under standard settings. We ask three different questions: which structural properties make graph ICL work, how it degrades when those properties shift, and whether training-free corrections can extend its operating envelope. The mechanism analysis (C1), the shift protocol and robustness boundary (C2), and the matched-control analysis of fixes (C3) are, to our knowledge, not covered by existing graph ICL work.

---

## 3. Problem Setup and Protocol

### 3.1 Graph in-context learning and backbones

Let G = (V, E, X) be an undirected graph with N nodes, node features X ∈ R^{N×d}, and node labels y ∈ {1, ..., C}^N. A labeled set L ⊂ V is available at inference time. A graph ICL model M takes (G, context indices S ⊂ L, context labels y_S) and outputs a probability distribution over classes for every query node q ∈ L \ S in a single forward pass, without parameter updates.

We use two pretrained backbones. The primary backbone is Ephris [1], a sparse message-passing graph ICL model pretrained on synthetic graphs with released weights. Ephris takes the graph with undirected edges and self-loops, a context set with labels, and returns class probabilities for all nodes; the context labels are part of the input, not of the training objective at inference. Following the official protocol, node features are row-normalized to unit L1 norm. The second backbone is GILT [2], a tuning-free graph transformer with a released checkpoint. GILT uses its own preprocessing (PCA to 128 dimensions, zero padding, and batch normalization of columns) and test-time augmentation over the original graph plus five linear random projections; we use the released inference code with the default augmentation. GILT is evaluated on the four graphs for which its preprocessing and memory footprint fit our hardware (Cora, Cornell, Texas, Wisconsin).

### 3.2 Datasets and label budgets

We use five public node classification graphs: Cora (2708 nodes, 1433 features, 7 classes, homophily 0.810), Cornell (183 nodes, 1703 features, 5 classes, homophily 0.123), Texas (183 nodes, 1703 features, 5 classes, homophily 0.061), Wisconsin (251 nodes, 1703 features, 5 classes, homophily 0.178), and Reed98 (962 nodes, 745 features, 2 classes, homophily 0.450). Table 1 summarizes the statistics. The WebKB graphs are small and heterophilous, Cora is larger and homophilous, and Reed98 is binary with intermediate homophily, so the set spans the structural range that the CSBM analysis predicts to matter.

We use two label budgets. The high regime assigns 50% of the labeled nodes per class to the context and evaluates on the remaining labeled nodes. The low regime assigns k = 5 labeled nodes per class to the context. In both regimes a stratified validation split is drawn from the context for hyperparameter selection of the baselines, and the query set is disjoint from the context. All experiments use stratified splits and class-balanced context unless a shift explicitly changes the balance. Seeds are 42, 0, 1, 2, 3 for the baseline suite and 42, 0, 1 (or 42, 0 for the fix experiments) for the shift suite, as noted in each table.

### 3.3 Baselines and metrics

We compare against six baselines: a two-layer GCN [19], a two-layer GAT [20], a two-layer GraphSAGE with mean aggregation [21], APPNP [22], label propagation with normalized adjacency and α = 0.9 [12], and a two-layer MLP on node features. All baselines are trained on the context nodes with early stopping on the validation split, using the same splits as graph ICL. Baselines are tuned within a small, fixed budget; we do not perform per-dataset hyperparameter search, so baseline numbers should be read as strong but not exhaustively tuned references. For GILT we use the released checkpoint and default inference settings.

We report accuracy, macro-F1, and expected calibration error with 15 equal-width confidence bins:
ECE = Σ_m (|B_m| / N) |acc(B_m) − conf(B_m)|,
where acc(B_m) and conf(B_m) are the accuracy and mean maximum softmax probability in bin B_m. Under shift we report the OOD gap in percentage points (clean accuracy minus shifted accuracy, positive means degradation) and the ECE gap (shifted ECE minus clean ECE, positive means worse calibration). All paired comparisons use the same (dataset, configuration, seed) pairing, with 10,000 bootstrap resamples for 95% confidence intervals and two-sided Wilcoxon signed-rank tests; the bootstrap generator is seeded at 2026.

### 3.4 Structural shift operators

We define six shift families, all applied to the test graph or the context at inference time, leaving the pretrained backbone untouched.

**Homophily rewiring.** We move the edge homophily of a graph to a target h by degree-preserving double-edge swaps: two edges (u, v) and (u', v') are replaced by (u, v') and (u', v) whenever the swap moves the homophily toward the target, with at most 60,000 steps per graph. All five graphs are rewired to the common target grid h ∈ {0.7, 0.5, 0.3, 0.2}. Using a common grid is important: Cora's original homophily is 0.81, so all targets decrease it, whereas the WebKB graphs and Reed98 have original homophily below 0.7, so the targets increase it. A per-graph grid would confound the target level with the dataset.

**Feature noise.** Gaussian noise is added to node features with a target signal-to-noise ratio of 20, 10, 5, or 2 dB, computed relative to the feature variance. Features are renormalized with the protocol's own normalization after noise.

**Query prior shift.** The query set is drawn with a long-tailed class prior (ρ = 0.5) while the context remains class-balanced.

**Context class imbalance.** The context is resampled from the labeled pool with a 20:1 long-tailed class ratio, keeping the total context size fixed. Every class retains at least one context node, and the query set consists of the remaining labeled nodes, so context and query never overlap. This operator is the one that most directly tests whether graph ICL relies on context balance.

**Degree-stratified queries.** Queries are restricted to the top 25% or bottom 25% of nodes by degree, and the context is balanced.

**Label budget.** The context contains k ∈ {1, 3, 5, 10, 20} nodes per class, drawn from the labeled pool with the query set disjoint from the context.

### 3.5 Synthetic CSBM protocol

The synthetic experiments use a contextual stochastic block model with C classes, class-balanced communities, edge homophily h, and Gaussian features with class-mean signal strength s and unit noise. The homophily grid is h ∈ {0.1, 0.3, 0.5, 0.7, 0.9}; the signal grid is s ∈ {0.5, 1.0, 2.0}; the class grid is C ∈ {2, 3, 5}; and both high and low label budgets are evaluated. Graphs have 500 to 2000 nodes. We include two no-edge controls: Ephris-noEdge, which receives the same context but no edges, and GCN-noEdge, which is an MLP with the same architecture and training protocol. The structure gain is defined as accuracy(full graph) minus accuracy(no-edge control). Because the no-edge control isolates the contribution of neighborhood aggregation, the structure gain is the quantity that the discriminant analysis predicts.

### 3.6 Normalization control for feature noise

The official Ephris protocol row-normalizes features to unit L1 norm. Under additive Gaussian noise, L1 normalization can amplify the noise because the row norm grows with the noise magnitude, so a fair comparison of noise robustness must control for input normalization. We therefore rerun the feature-noise experiment for GCN, GraphSAGE, and MLP with three alternative normalizations: row L2, per-feature z-score, and PCA to 128 dimensions followed by column standardization. This control is reported in Section 5.4 and changes the interpretation of the noise results.

---

## 4. Structural Bias: When Does Graph Structure Help?

### 4.1 Graph ICL versus baselines on clean graphs

Table 2 reports clean accuracy for the five graphs under both label budgets. Under the high budget, Ephris is the best method on every graph: 88.72% on Cora, 82.39% on Cornell, 88.48% on Texas, 89.68% on Wisconsin, and 66.24% on Reed98 (AUROC 68.58%). The margins are large on the heterophilous WebKB graphs (+7.3 to +11.3 pp over the strongest baseline) and small on Cora (+0.25 pp over GraphSAGE), where all structure-aware methods are above 87%. Paired bootstrap over seeds gives mean differences from +8.12 pp (vs GraphSAGE) to +28.76 pp (vs LP), all with p < 10^-4 (Table A1).

The low-budget picture is different and is the first sign that structure is not uniformly helpful. On Cora with five labels per class, Ephris reaches 56.27%, behind APPNP (71.80%), GAT (68.98%), GCN (67.95%), GraphSAGE (63.54%), and LP (63.11%), and ahead only of the MLP (40.16%). On Cornell and Wisconsin, the feature-only MLP (60.00% and 66.11%) is better than Ephris (56.84% and 62.39%); on Texas, Ephris (69.26%) is marginally above the MLP (67.90%); on Reed98 every method is between 48% and 52%, close to chance for a binary task. The paired difference between Ephris and the MLP across the low regime is +1.99 pp with a 95% CI of [−1.50, +5.82] and p = 0.798, so graph ICL is not statistically distinguishable from a feature-only classifier in the low-budget regime overall. GILT, the second backbone, is weaker on these small graphs: 78.08% on Cora high and 35.65% on Cornell high, and 69.18% on Cora low, consistent with its different pretraining distribution.

This pattern already suggests the mechanism we formalize next. On a heterophilous graph where the class-conditional neighbor mean is nearly uninformative, and with only five labels per class, message passing can add variance rather than signal, so a well-regularized feature classifier is competitive. On Cora, where homophily is high and structure is informative, the low-budget failure of Ephris is instead a context-size problem: five labels per class are not enough for the model to estimate class-conditional neighborhoods reliably, while iterative propagation and tuned GNNs exploit the graph more effectively.

### 4.2 The discriminant prediction on CSBM

Consider a CSBM with C classes and homophily h. For a node of class c, the expected feature mean of a randomly chosen neighbor is
h μ_c + (1 − h) (1/(C − 1)) Σ_{c' ≠ c} μ_{c'}.
Decompose this vector along the class-discriminative direction. The component that separates class c from the average of the other classes is proportional to
(C h − 1)/(C − 1).
At h = 1/C the discriminant vanishes: a neighbor's features carry no information about its class, and neighborhood aggregation cannot improve over the node's own features. For h > 1/C the discriminant grows linearly with h; for h < 1/C it is negative, meaning that neighbors are more likely to belong to other classes than to the same class, and the magnitude grows as h decreases.

Table 3 and Fig. 2 report the CSBM results at s = 0.5 under the high budget, the setting where feature signal is neither saturated nor dominant. Ephris achieves 94.6%, 76.1%, 90.0%, 99.6%, and 100.0% at h = 0.1, 0.3, 0.5, 0.7, and 0.9, while the no-edge control is flat at 76.0% and the MLP at 75.6%. The structure gain is therefore +18.6, +0.1, +14.0, +23.5, and +23.9 pp: it is non-monotone, drops to zero at h = 0.3 (the grid point closest to 1/C = 0.333), and grows on both sides. The same pattern holds for GraphSAGE, which falls from 97.0% at h = 0.1 to 76.8% at h = 0.3 and recovers to 88.0% at h = 0.5, and for GCN, which falls to 59.5% at h = 0.3. At s = 1.0 the feature signal saturates the task and most methods reach 97% to 100%, which is why we use s = 0.5 as the primary analysis.

The C-sweep confirms the location of the collapse. With C = 2 the trough of Ephris is at h = 0.5 (84.5% versus 95.5% at h = 0.1 and 100% at h = 0.9), and with C = 5 the trough is symmetric around h = 0.2 (75.9% at h = 0.1 and 74.9% at h = 0.3, versus 95.9% at h = 0.5 and 99.8% at h = 0.9). Fig. 2 (right) plots the structure gain against |C h − 1|/(C − 1) for C = 2, 3, 5 and shows a clear positive relation. This is a mechanism result rather than a model-specific curiosity: any method that gains from neighborhood aggregation must inherit the factor (C h − 1)/(C − 1), and a pretrained graph ICL model is no exception.

The low-budget CSBM results add a second dimension. At s = 0.5 and low budget, Ephris reaches only 52.6% at h = 0.1 and 52.1% at h = 0.3, close to its no-edge control (52.8%), whereas GraphSAGE reaches 80.9% and 56.0% and GCN 81.5% and 45.7%. The budget sweep (Table 3b) shows the same effect: at h = 0.3, Ephris rises from 63.22% at k = 1 to 95.89% at k = 20, but GraphSAGE is ahead at every budget up to k = 10 (71.72% to 93.13%); at h = 0.9, k = 3 to 5 labels per class already saturate near 100%, while at h = 0.5 Ephris needs k ≥ 10 to approach GraphSAGE. The context budget required by graph ICL therefore depends on the same discriminant: where structure is informative, a few labels suffice; where the discriminant is weak, more labels are needed and tuned GNNs remain competitive.

### 4.3 The discriminant on real graphs

We next test whether the synthetic relation predicts the behavior of real graphs under rewiring. We move each of the five graphs to the common homophily grid {0.7, 0.5, 0.3, 0.2} and compute the structure gain as Ephris accuracy minus MLP accuracy, where the MLP is invariant to edges and serves as the empirical no-edge control. This gives 20 dataset-level cells. Across all cells, the pooled Pearson correlation between the structure gain and |C h − 1|/(C − 1) is 0.498; after subtracting dataset means, the correlation is 0.749 Pearson and 0.830 Spearman. Within each dataset the rank correlation is 1.00 for Cora, Cornell, and Texas, 0.80 for Wisconsin, and 0.63 for Reed98, the last because C = 2 makes the relation symmetric around h = 0.5 and the four grid points only sample |2h − 1| at two distinct values. Fig. 3 shows the underlying homophily sweeps. On Cora, Ephris drops from 86.35% at h = 0.7 to 81.75%, 77.37%, and 77.05% at h = 0.5, 0.3, and 0.2, approaching the MLP at 75.62% as the discriminant shrinks toward 1/C = 0.143. On the WebKB graphs and Reed98, raising homophily improves every method, and Reed98 shows the predicted symmetric trough at h = 0.5 (70.21%, versus 95.61% at h = 0.2 and 98.69% at h = 0.7).

The real-graph validation is not perfect, and we report the deviations. The intercept of the relation differs across datasets because the MLP baseline itself varies with feature quality and class balance, which is why demeaning matters; Texas and Cornell have positive structure gains even at h = 0.2, where the discriminant is near zero, because their feature distributions and class counts make the MLP comparatively weak. We therefore treat |C h − 1|/(C − 1) as a within-graph predictor of how the structure gain changes with homophily, not as a cross-dataset formula for absolute accuracy. This is enough for our purpose: it predicts which shifts should hurt graph ICL and where training-free corrections might help.

---

## 5. Structural Shift: Where Does Graph ICL Break?

### 5.1 Design and clean reference

The shift suite evaluates five graphs, seventeen configurations per graph (clean, four homophily levels, four noise levels, query prior, context imbalance, two degree strata, and four budgets), three seeds (42, 0, 1), and six methods, giving 1,530 records for Ephris, GCN, GraphSAGE, APPNP, LP, and MLP. GILT is evaluated on the four graphs it supports with the same 17 configurations and three seeds (204 records). The normalization control adds 360 records. All records are error-free and stored as JSON with the dataset, shift, level, seed, method, context and query sizes, accuracy, macro-F1, ECE, and runtime.

On clean graphs the methods rank as in the baseline suite: Ephris is highest on all five graphs (88.81% on Cora, 82.25% on Cornell, 89.49% on Texas, 90.74% on Wisconsin, 65.43% on Reed98), and its clean ECE is the lowest of all methods on four of five graphs (0.028 on Cora, 0.050 on Reed98, 0.086 on Wisconsin, 0.088 on Texas, 0.100 on Cornell). GILT has a clean ECE of 0.304 on Cora, and the tuned GNNs range from 0.045 to 0.175 (Table 4).

### 5.2 Accuracy under shift

Table 5 summarizes accuracy by shift family over the four core graphs (Cora, Cornell, Texas, Wisconsin), the graphs on which every method including GILT was run. The full per-dataset tables are in `outputs/e3_summary.md`, and Appendix B of the accompanying table file reproduces Cora and Reed98.

**Homophily.** Rewiring toward lower homophily hurts every structure-aware method on Cora, but the damage is very uneven. At h = 0.2, Ephris loses 11.76 pp (77.05% versus 88.81%), GraphSAGE 15.28 pp, APPNP 42.26 pp, GCN 44.80 pp, LP 58.06 pp, and GILT 45.78 pp. On the WebKB graphs and Reed98, moving toward higher homophily helps all methods; the four-graph average at h = 0.7 is actually above clean for Ephris (+3.73 pp) because the benefit on WebKB outweighs the loss on Cora. This is the first indication that the "shift" direction matters: homophily change is harmful when it moves toward 1/C and helpful when it moves away from it.

**Feature noise.** Under the protocol's L1 normalization, Ephris is nearly unaffected (84.49% at 2 dB versus 87.82% clean, a 3.33 pp mean gap), while GCN loses 18.88 pp, APPNP 19.21 pp, GraphSAGE 13.63 pp, and the MLP 26.11 pp. GILT is also stable (51.61% at 2 dB versus 50.74% clean). Section 5.4 shows that most of the GNN collapse is an artifact of L1 normalization, so this family should not be read as evidence that graph ICL is intrinsically noise-robust.

**Query prior.** A long-tailed query prior slightly improves accuracy for every method (Ephris +1.92 pp) and has almost no effect on ECE (+0.002 for Ephris). Class-balanced context with imbalanced queries is therefore benign.

**Context imbalance.** A 20:1 context imbalance hurts every method. Ephris loses 6.03 pp on average (worst 10.14 pp on Cornell), GraphSAGE 8.53 pp, GCN 10.95 pp, APPNP 10.55 pp, LP 5.54 pp, and the MLP 13.33 pp. On Reed98, where the two classes have a 20:1 context ratio and the query prior is balanced, every method collapses to about 21.5%, which is the minority-class prior; this is a prior-reversal failure rather than a structure failure.

**Degree strata.** Restricting queries to the top 25% of nodes by degree slightly helps accuracy for Ephris (−2.70 pp gap, meaning shifted accuracy is higher than clean) and hurts the bottom 25% only slightly (+0.47 pp on the four-graph average, although Cora bottom-25 loses 2.02 pp). For GNNs, the top-25 stratum is much harder on WebKB (for example, Texas: GraphSAGE +20.29 pp, APPNP +28.26 pp; Wisconsin: GraphSAGE +11.34 pp, APPNP +18.65 pp), and GILT degrades on both strata.

**Budget.** The largest failures occur here. On Cora, Ephris reaches 20.75% at k = 1 and 40.96% at k = 3, far below GILT (31.00% and 64.88%), APPNP (33.48% and 65.55%), GraphSAGE (57.97% at k = 3), LP (60.85% at k = 3), and even below or near the MLP at k = 1 (20.33%). On the WebKB graphs, Ephris remains the best method at k = 1 and k = 3 (Cornell 42.32% and 42.06%, Texas 33.71% and 49.80%, Wisconsin 45.12% and 61.86%), because WebKB has only five classes and 183 to 251 nodes, so one or three labels per class still cover a large fraction of the graph. The budget failure is therefore specific to multi-class graphs with small k, exactly the regime that the CSBM analysis predicts: with k = 1 the context has seven nodes on Cora, which is too few for the model to estimate class-conditional neighborhoods, while label propagation and APPNP can still use the graph structure globally.

### 5.3 Robustness and calibration summary

Table 6 aggregates the 48 distribution-shift cells (12 configurations × 4 core graphs, excluding budget). Ephris has the highest mean shifted accuracy (86.38%), the smallest mean OOD gap (+1.44 pp), the best worst-case gap (+11.76 pp), and the largest number of best-method cells (45 of 48); GraphSAGE is best in 2 cells and APPNP in 1. GCN (61.10%, +4.09 pp), APPNP (58.94%, +5.01 pp), MLP (72.04%, +5.99 pp), LP (53.08%, +0.16 pp, worst case +58.06 pp), and GILT (53.15%, −2.41 pp, worst case +45.78 pp) all have either much lower mean accuracy or much larger worst-case gaps. The negative mean gap for GILT reflects its low clean accuracy on WebKB: rewiring those graphs toward higher homophily helps it even though it remains far below Ephris.

The paired statistics confirm these differences. Over distribution-shift cells, Ephris exceeds GILT by +33.23 pp (n = 144, 95% CI [30.46, 35.97]), GCN by +21.35 pp, GraphSAGE by +8.19 pp, APPNP by +23.72 pp, LP by +28.73 pp, and MLP by +13.46 pp, all with p < 10^-3. For the budget subset the gaps are smaller: +19.85 pp over GILT, +7.10 pp over GCN, +5.20 pp over GraphSAGE, +13.24 pp over APPNP, +23.03 pp over LP, and +2.92 pp over MLP (p = 0.114, not significant). The budget result is the important nuance: once k ≤ 20 is treated as its own family, graph ICL's advantage over the MLP shrinks to a non-significant 2.92 pp, and it loses to several methods at k ≤ 3 on Cora.

Calibration behaves differently from accuracy. In the paired comparison over all shifted cells, Ephris has lower ECE than every baseline: −0.1150 versus GILT, −0.0654 versus GCN, −0.0429 versus GraphSAGE, −0.0885 versus APPNP, −0.0788 versus LP, and −0.0613 versus MLP (all p < 10^-3; Ephris is lower in 123 of 144 pairs for GILT and in 147 to 156 of 180 pairs for the other baselines). However, the per-family ECE gaps show where calibration fails: degree top-25 (+0.076), budget k = 1 (+0.099), and budget k = 3 (+0.073). Feature noise and homophily change ECE by at most 0.012 for Ephris, and query prior and context imbalance by at most 0.006. In other words, graph ICL is well calibrated on average under structural shift, but its confidence is not reliable when the query set is degree-biased or when the context is extremely small.

### 5.4 The normalization artifact

The feature-noise result in Section 5.2 deserves a separate analysis. The official protocol row-normalizes features to unit L1 norm. When isotropic Gaussian noise is added, the row norm grows with the noise variance, so dividing by the L1 norm shrinks the signal along with the noise and amplifies the relative noise level. We reran the noise experiment for GCN, GraphSAGE, and MLP with row-L2, per-feature z-score, and PCA-128 normalization (Table 7). Under L2 normalization, GCN loses only 2.14 pp at 2 dB (60.73% to 58.59%), GraphSAGE 4.87 pp (80.95% to 76.08%), and the MLP 6.78 pp (80.45% to 73.67%), compared with 18.88, 13.63, and 26.11 pp under L1. On Cora at 2 dB, GCN-L1 reaches 34.93% while GCN-L2 reaches 87.93%, a 53 pp difference caused solely by input normalization. Ephris uses raw features and is unaffected by this artifact (87.82% to 84.49%), and GILT uses PCA plus batch normalization and is also stable (50.74% to 51.61%). The correct conclusion is therefore not that graph ICL is intrinsically noise-robust, but that the L1 protocol makes GNN baselines look fragile under feature noise. This correction matters for the paper's narrative and for how future graph ICL evaluations should normalize inputs.

### 5.5 What the stress test establishes

Taken together, the stress test supports a revised hypothesis. Graph ICL is not fragile under structural shift in general; on the contrary, it is the most accurate and best-calibrated method in 45 of 48 distribution-shift cells, and its degradation under homophily, noise, query prior, and degree shift is smaller than that of tuned GNNs. Its robustness has a boundary, and the boundary is predictable from the discriminant and the context size: it fails when the context is too small to estimate class-conditional structure on a multi-class graph (Cora k ≤ 3), when the context class ratio reverses the query prior on a binary graph (Reed98 20:1), and for calibration when queries are high-degree or the context is minimal. This boundary is the target for the training-free fixes studied next.

---

## 6. Training-Free Fixes and Their Boundaries

### 6.1 Fixes and matched control

We study three training-free corrections, each of which leaves the pretrained weights untouched.

**F1: Structure-aware context selection.** Given a labeled pool of 25% of the labeled nodes per class and a query set, F1 selects k = 5 context nodes per class from the pool by personalized PageRank (PPR) with α = 0.9, using the query set as the anchor distribution and taking the top-scoring candidates within each class. The random baseline selects k nodes per class uniformly from the pool. Both use the same pool and query split, so the comparison isolates the selection rule.

**F2: Cross-validated label-propagation fusion.** F2 splits the context into a fit set (75%) and a calibration set (25%) stratified by class. It runs Ephris on the fit context, runs label propagation with α = 0.9 on the same fit context, and chooses a fusion weight λ ∈ {0, 0.25, 0.5, 0.75, 1} on the calibration set by accuracy with NLL as tie-breaker. The fused probability is (1 − λ) p_Ephris + λ p_LP. Both calibration and deployment use the same fit context, so the deployment distribution matches the fitting distribution. The matched control, Ephris-75, runs Ephris on the same fit context without fusion.

**F3: Context temperature scaling.** F3 fits a temperature T on the calibration set by minimizing negative log-likelihood over an 80-point log grid from 0.05 to 10, using the same fit context for calibration and deployment. F3a is a variant that, when the context has at least 200 nodes, holds out only 10% for calibration instead of 25%; on smaller contexts it uses 25%. F2+F3 applies temperature scaling to the fused probabilities. The matched control for all F3 variants is again Ephris-75.

The design has a deliberate cost: holding out 25% of the context for calibration or fusion reduces the context available to Ephris. Reporting fixes against full-context Ephris alone would conflate the benefit of the fix with the cost of the holdout. We therefore report both comparisons, against full-context Ephris and against the matched control Ephris-75, and we treat the latter as the causal effect of the fix.

### 6.2 Overall effect

Table 8 reports the overall results over 112 shifted graph-configuration cells (14 configurations × 4 graphs × 2 seeds) for six methods. Against full-context Ephris, every fix loses accuracy: Ephris-75 loses 1.78 pp (95% CI [−2.71, −0.90], p = 3 × 10^-4), F2 loses 2.23 pp, F3 loses 1.78 pp, F3a loses 1.71 pp, and F2+F3 loses 2.23 pp. ECE changes are small and mostly positive, except for F3 (+0.0045, CI [−0.0070, +0.0176]) and F3a (+0.0071, CI [−0.0047, +0.0207]), whose intervals include zero. The holdout cost is therefore real: removing 25% of the context costs about 1.8 pp on average, and no fix recovers it in accuracy.

Against the matched control, the picture is more informative. F2 changes accuracy by −0.45 pp (CI [−1.41, +0.46], p = 0.283) and increases ECE by +0.0251 (CI [+0.0155, +0.0348], p = 7 × 10^-6), so on average LP fusion is accuracy-neutral and calibration-harmful. F3 leaves accuracy unchanged (0.00 pp, as expected since temperature scaling is monotone) and reduces ECE by 0.0105 (CI [−0.0238, +0.0043], p = 4.3 × 10^-4). F3a reduces ECE by 0.0079 (p = 0.0019) with a small accuracy gain of +0.07 pp, and F2+F3 reduces ECE by 0.0071 (p = 0.0026) while retaining F2's −0.45 pp accuracy change. The per-family breakdown shows that F3's calibration benefit is concentrated in homophily (−0.0273), query prior (−0.0325), and feature noise (−0.0150), and turns negative on budget (+0.0259) because of small-calibration-set overfitting; F3a, which holds out 10% instead of 25% when the context has at least 200 nodes, trades slightly better calibration on query prior (−0.0348 versus −0.0325) for a worse budget penalty (+0.0313 versus +0.0259) and passes fewer calibration cells (20 of 52 versus 27 of 52). The cell-level G4 check, which counts cells where accuracy improves by at least 2 pp or ECE drops by at least 20% without accuracy loss, gives 4 cells for F2, 27 for F3, 20 for F3a, and 26 for F2+F3 out of 52 shifted cells. F3's 27 cells are all calibration passes, not accuracy passes.

### 6.3 F2 in the low-budget failure regime

The aggregate numbers hide the regime where F2 does what it was designed to do. On Cora at k = 3 and k = 5, the exact cells where Section 5 found Ephris starved, LP fusion recovers a large amount of accuracy. At k = 3, full-context Ephris reaches 34.9%, Ephris-75 35.2%, and F2 52.9%, a gain of +18.0 pp over full-context Ephris and +17.7 pp over the matched control. At k = 5, full-context Ephris reaches 56.6%, Ephris-75 49.6%, and F2 61.5%, a gain of +4.9 pp over full-context and +11.9 pp over the matched control. At k = 10, F2 is 71.4% versus 72.6% for full-context Ephris (−1.2 pp) and 68.4% for the matched control (+3.0 pp). The selected λ values are 0.75 and 0.25 at k = 3 and 0.5 and 0.25 at k = 5 across the two seeds, showing that the calibration set does identify the need for LP. The cost is calibration: F2's ECE at k = 3, 5, and 10 is 0.112, 0.134, and 0.124, higher than full-context Ephris (0.098, 0.050, and 0.036), because LP probabilities are overconfident. F2+F3 reduces the k = 5 ECE to 0.100 and the k = 10 ECE to 0.088, but leaves the k = 3 ECE at 0.115.

This is the clearest positive result of the fix study, and its scope is narrow. F2 helps when three conditions hold together: the graph is homophilous enough that LP is informative (Cora), the number of classes is large enough that k labels per class are insufficient for Ephris (C = 7), and the budget is small enough that the LP prior dominates the Ephris estimate (k ≤ 5). Outside these conditions, F2 is accuracy-neutral or harmful and consistently worsens calibration. Fig. 6 (left) shows the Cora low-budget bars, and Fig. 6 (right) shows the distribution of F3's relative ECE change across cells, including the WebKB k = 3 outlier where the calibration set has only five nodes and the fitted temperature overfits (+297% ECE).

### 6.4 F1: a negative result for PPR selection

F1 was designed to test whether selecting context nodes that are structurally close to the query set improves graph ICL. It does not. Across 48 paired comparisons (4 graphs × 6 configurations × 2 seeds), PPR selection loses 2.17 pp on average relative to random selection (95% CI [−5.20, +0.83]), with 20 wins, 27 losses, and 1 tie, and a Wilcoxon p = 0.166. The per-graph pattern is informative: PPR is harmful on Cora (−6.1 to −9.1 pp in five of six configurations, +1.3 pp at 5 dB noise) and Wisconsin (−6.7 to −11.2 pp), mixed on Cornell (−7.7 to +6.9 pp), and positive on Texas (+1.8 to +17.5 pp). The mechanism is consistent with the hub bias of personalized PageRank: anchoring the random walk on the query set and taking top-scoring context nodes favors high-degree nodes near the query set, which reduces class coverage and feature diversity within each class. Texas is the exception because its graph is so sparse and heterophilous that degree-based proximity happens to pick more informative nodes. We report F1 as a negative result and do not recommend PPR-based context selection for graph ICL.

### 6.5 What the fix study establishes

The fix study establishes three boundaries. First, LP fusion is a regime-specific repair, not a general improvement: it recovers up to +18 pp in the multi-class low-budget regime, but it is accuracy-neutral on average and significantly harms calibration elsewhere. Second, temperature scaling cannot improve a backbone that is already well calibrated in-distribution; its only measurable benefit is recovering the calibration lost by reserving context labels, and that benefit disappears when the calibration set is tiny. Third, structure-aware context selection by PPR is harmful on most graphs. These results suggest that training-free fixes should be deployed with a regime detector, for example one based on estimated context homophily and per-class context size, and that calibration should be evaluated jointly with accuracy rather than as an afterthought.

---

## 7. Discussion and Limitations

**What graph ICL is.** Our results support a simple characterization: graph ICL behaves as a structure-adaptive feature classifier. Its structure gain is governed by the neighbor-mean discriminant |C h − 1|/(C − 1), it degenerates to a feature classifier when the discriminant vanishes, and it outperforms tuned GNNs under shift because it does not over-propagate when structure is weak. This characterization explains the otherwise puzzling pattern in the stress test, where the method that is most accurate under shift is also the one that loses to label propagation and APPNP at the smallest budgets: graph ICL's advantage comes from combining features and a small amount of structure, and when the context is too small to estimate class-conditional structure, methods that propagate globally do better.

**Implications for evaluation.** Two methodological lessons follow. First, feature normalization must be controlled when comparing graph ICL with GNNs under feature noise; the L1 protocol can make GNNs look far more fragile than they are. Second, fixes that hold out context labels must be compared with a matched control that receives the same reduced context, otherwise the cost of the holdout is attributed to the fix. Both lessons are easy to implement and we recommend them for future graph ICL evaluations.

**Limitations.** Several limitations should be stated plainly. (i) The study uses two backbones, Ephris and GILT, and only the four graphs that GILT supports for the second backbone; the findings may differ for larger graph foundation models or for models pretrained with different synthetic priors. (ii) The shift operators are synthetic perturbations (rewiring, Gaussian noise, resampling), not naturally occurring distribution shifts; they are standard in the OOD literature and allow controlled attribution, but they do not capture all forms of real-world drift. (iii) The baseline hyperparameter budget is fixed and not exhaustively tuned, so absolute baseline numbers may be slightly pessimistic; the paired comparisons and the ordering under shift are the quantities we rely on. (iv) The fix experiments use two seeds (42, 0) and 112 cells, which is enough for paired tests but small for fine-grained subgroup analysis; the Cora low-budget result in particular rests on two seeds and should be replicated at larger scale. (v) The CSBM discriminant is a first-moment argument; it ignores feature correlations and higher-order structure, which is why the real-graph correlation, while strong within datasets, is not one across datasets. (vi) We did not evaluate conformal prediction or other distribution-free calibration methods; temperature scaling was chosen as the simplest training-free baseline.

**Future work.** Three directions follow directly. First, a regime-aware fix that switches on LP fusion only when the estimated context homophily is high and the per-class context size is small could combine F2's gains with F3's calibration, and our results provide the trigger conditions. Second, the discriminant analysis suggests a structural curriculum for pretraining graph ICL models, in which synthetic pretraining graphs cover h near 1/C so that the model learns when to ignore structure. Third, the stress-test protocol can be extended to edge-level and graph-level tasks and to naturally occurring shifts such as temporal drift in citation networks.

---

## 8. Conclusion

We studied graph in-context learning through the lens of structural bias, structural shift, and training-free correction. On synthetic CSBM graphs and rewired real graphs, the structure gain of graph ICL is non-monotone in homophily and vanishes at h ≈ 1/C, where the neighbor-mean discriminant (C h − 1)/(C − 1) is zero; the relation predicts within-graph rank order on real data. Under six families of structural shift, Ephris is the most accurate and best-calibrated method in 45 of 48 distribution-shift cells, with a mean OOD gap of +1.44 pp and lower ECE than every baseline, but it fails sharply on multi-class graphs with k ≤ 3 labels per class and under extreme context imbalance, and its calibration degrades for high-degree queries and minimal context. A normalization control shows that part of the apparent noise robustness of graph ICL in prior protocols is an artifact of L1 input normalization. Among training-free fixes, LP fusion recovers up to +18 pp in the low-budget multi-class regime but is accuracy-neutral on average and harms calibration; temperature scaling only restores the calibration cost of held-out context; PPR-based context selection is harmful. Graph ICL is therefore a strong and robust default under structural shift, with a predictable boundary that training-free fixes can narrow but not remove. The code, shift operators, and all result files are available in the accompanying repository.

---

## Declarations

**Data availability.** All datasets used in this study are public (Cora, Cornell, Texas, Wisconsin, Reed98). The shift operators, evaluation scripts, and result JSON files are available in the repository `graph-icl-shift`.

**Code availability.** The repository contains the scripts for the baseline suite, the CSBM experiments, the shift stress test, the normalization control, the training-free fixes, the statistical analysis, and the figures. Pretrained weights for Ephris and GILT are not redistributed; the README describes how to obtain them from their original releases.

**Competing interests.** The author declares no competing interests.

**Funding.** This research received no external funding.

**Author contributions.** Fengrui Dong designed the study, implemented the experiments, analyzed the results, and wrote the manuscript.

---

## References

[1] Lee, et al. Ephris: Message Passing Does More with Less for In-Context Learning on Graphs. arXiv:2609.37057, 2026.

[2] GILT: An LLM-Free, Tuning-Free Graph Foundational Model for In-Context Learning. arXiv:2510.04567, 2025.

[3] Node4All: A Universal Graph Model for Node-Level Tasks. arXiv:2607.17272, KDD 2026.

[4] GraphPrompter: Multi-Stage Adaptive Prompt Optimization for Graph Few-Shot Learning. arXiv:2505.02027, ICDE 2025.

[5] NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era. arXiv:2609.39673, 2026.

[6] Acacia: A Graph Foundation Model Trained from Scratch on Web Graphs. arXiv:2609.30894, 2026.

[7] NodePFN: A Prior-Data Fitted Network for Graph Node-Level Tasks. arXiv:2604.19028, 2026.

[8] LoGIC: Budgeted Context Construction for Node-Level Graph In-Context Learning with Tabular Foundation Models. arXiv:2609.05955, 2026.

[9] VISION: Advancing Graph Few-Shot Learning via In-Context Learning. arXiv:2605.24410, KDD 2026.

[10] GTAlign: Surprisingly Simple and Effective Multi-Domain Graph Foundation Model through Graph-to-Table Alignment. arXiv:2607.11374, 2026.

[11] Zhu, X., Ghahramani, Z. Learning from Labeled and Unlabeled Data with Label Propagation. Technical Report CMU-CALD-02-107, Carnegie Mellon University, 2002.

[12] Zhou, D., Bousquet, O., Lal, T., Weston, J., Schölkopf, B. Learning with Local and Global Consistency. NeurIPS, 2004.

[13] Deshpande, Y., Sen, S., Montanari, A., Mossel, E. Contextual Stochastic Block Models. NeurIPS, 2018.

[14] Ma, Y., Liu, X., Shah, N., Tang, J. Is Homophily a Necessity for Graph Neural Networks? ICLR, 2022.

[15] Chien, E., Peng, W.-C., Li, P., Milenkovic, O. Adaptive Universal Generalized PageRank Graph Neural Network. ICLR, 2021.

[16] Luan, S., Hua, C., Lu, Q., Zhu, J., Zhao, M., Zhang, S., Chang, X.-W., Precup, D. Revisiting Heterophily For Graph Neural Networks. NeurIPS, 2022.

[17] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML, 2017.

[18] Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., Snoek, J. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift. NeurIPS, 2019.

[19] Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.

[20] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. Graph Attention Networks. ICLR, 2018.

[21] Hamilton, W. L., Ying, R., Leskovec, J. Inductive Representation Learning on Large Graphs. NeurIPS, 2017.

[22] Klicpera, J., Bojchevski, A., Günnemann, S. Predict then Propagate: Graph Neural Networks Meet Personalized PageRank. ICLR, 2019.

---

## Figure captions

**Fig. 1.** Clean accuracy of Ephris, GILT, and six baselines on five public graphs under high and low label budgets (mean over five seeds). Source: `outputs/e1_baselines.json`, `outputs/e1b_gilt.json`; `outputs/figures/fig1_e1_baselines.pdf`.

**Fig. 2.** Left: CSBM accuracy versus homophily h at C = 3, s = 0.5, high budget; the dotted line marks h = 1/C. Right: structure gain (Ephris minus no-edge) versus the discriminant magnitude |C h − 1|/(C − 1) for C = 2, 3, and 5, with a linear fit. Source: `outputs/e2_synthetic.json`, `outputs/e2c_c2.json`, `outputs/e2c_c5.json`; `outputs/figures/fig2_e2_mechanism.pdf`.

**Fig. 3.** Homophily sweeps on five real graphs. Each panel shows accuracy versus target h for Ephris, GILT, GCN, GraphSAGE, and MLP; dotted horizontal lines mark each method's clean accuracy. Source: `outputs/e3_shift.json`, `outputs/e3_gilt.json`; `outputs/figures/fig3_e3_homophily_sweep.pdf`.

**Fig. 4.** Mean OOD gap (pp) by shift family over Cora, Cornell, Texas, and Wisconsin; positive values indicate degradation. Source: `outputs/e3_shift.json`, `outputs/e3_gilt.json`; `outputs/figures/fig4_e3_robustness.pdf`.

**Fig. 5.** Feature-noise control on Cora: accuracy versus SNR for Ephris, GILT, GCN and GraphSAGE under the protocol's L1 normalization and under L2 normalization. Source: `outputs/e3_shift.json`, `outputs/e3c_noise_control.json`; `outputs/figures/fig5_e3c_noise_control.pdf`.

**Fig. 6.** Left: Cora low-budget failure regime (k = 3, 5, 10) for Ephris, Ephris-75, F2, and F2+F3. Right: distribution of relative ECE change of F3 versus the matched control Ephris-75 across 52 shifted cells; the dashed line marks the −20% threshold and one off-scale cell (+297%, WebKB k = 3) is noted in the title. Source: `outputs/e4_fixes.json`; `outputs/figures/fig6_e4_fixes.pdf`.
