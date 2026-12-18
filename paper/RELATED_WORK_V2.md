# Related Work (v2, expanded) and consolidated reference list

Working note for the v2 manuscript. Citation keys are mapped to full entries in the list
at the end; numbering is assigned in `paper/DRAFT.md` when the section is merged.

## 2. Related Work

**In-context learning and prior-data fitted networks.** In-context learning (ICL) was
popularised by large language models, where a handful of input-output pairs in the prompt
steers a frozen model [brown2020; gpt3], and was then isolated in controlled settings with
linear and function-class regression tasks [garg2022; akyurek2023; vonoswald2023]. A
parallel line replaces in-context examples with a Bayesian prior over tasks, so that a
transformer amortises posterior inference and predicts on new data without gradient steps
[muller2022; hollmann2025]. Graph in-context learning imports this idea to node
classification: a model is pretrained on synthetic graphs and, at inference time, receives
a small set of labeled nodes as context. Ephris [ephris] is the backbone we study; it
pretrains a sparse message-passing network on synthetic graphs and reports gains over
fifteen tuned GNNs across 51 datasets under two label budgets. GILT [gilt] is an LLM-free,
tuning-free graph foundation model that combines a GCN encoder with a transformer over
graph tokens and a multi-hop structural feature channel, and is our second backbone.

**Graph foundation models and prompt-based adaptation.** A growing family of models targets
transfer across graphs without per-graph training: universal node-level models and
prior-data fitted graph networks [node4all; nodepfn], foundation models trained on web
graphs or multi-domain tables [acacia; gtalign], graph prompt learning and multi-task
prompting [graphprompt; allinone], in-context learning over graphs with pretrained
subgraph representations [prodigy], and foundation models for node classification on
arbitrary graphs [graphany]. Related efforts adapt large language models to graphs
[graphgpt]. NodeGround [nodeground]
standardises evaluation with 51 datasets, six graph foundation models, fifteen supervised
methods, and cost measurements, and reports that tuned GNNs remain competitive overall.
Our work is complementary to these architecture and benchmark papers: we fix one strong
backbone and one second backbone and ask when, why, and how far graph ICL works.

**Theory of graph convolution and contextual stochastic block models.** The contextual
stochastic block model (CSBM) [csbm] gives an explicit generative model in which node
features and edges are coupled through class labels. A line of work analyses graph
convolution on the CSBM: graph convolution improves linear separability of class means
and changes out-of-distribution behaviour [baranwal2021], multi-layer graph convolution
concentrates class means as a function of homophily [baranwal2022], and GNNs are shown to
lose expressive power with depth through oversmoothing [oono2020; cai2020].  Our Proposition 1 and 2 are
deliberately minimal: they only track the first two moments of the CSBM, which is enough
to derive the discriminant alpha = (C h - 1)/(C - 1) and the collapse point h = 1/C that we
test empirically. The analysis is complementary to depth-based results because the graph
ICL backbone does not train on the target graph and its context is small.

**Heterophily and structural representation learning.** The role of homophily in GNNs has
been studied through heterophily-specific designs and analyses: mixed-frequency and
high-pass filters [mixhop; gprgnn], geometric and non-linear aggregation [geomgcn; h2gcn],
heterophily-aware convolution [acm], and the finding that degree and edge direction matter
as much as homophily itself [wrgnn]. Benchmark work has questioned whether heterophilous
graphs are evaluated fairly and introduced harder synthetic and real benchmarks
[platonov2023; lim2021linkx], and the homophily ratio has been decomposed into more
informative structural statistics [ma2022; acm]. Our work uses the same structural
intuition but applies it to a pretrained graph ICL model, and we derive a specific
prediction, the collapse at h = 1/C, that can be tested on both synthetic and rewired real
graphs. Because our backbone is not trained on the target graph, heterophily affects it
only through the context-to-query aggregation at inference time, which makes the mechanism
easier to isolate than for trained GNNs.

**Label propagation, graph regularisation, and post-processing.** Label propagation (LP)
[zhu2002] and its normalised variant [zhou2004] diffuse context labels over the graph and
remain strong baselines on homophilous graphs [bengio2006]. LP can be interpreted as the
limit of graph convolution [wang2020zgl], and combining a simple base predictor with LP
gives results competitive with deep GNNs [huang2021cs]. Our robustness analysis uses LP
both as a baseline and as the propagation partner in the F2/F2R corrections; the
matched-control design isolates the cost of holding out context from the benefit of
propagation.

**Distribution shift, out-of-distribution generalisation, and test-time adaptation.** OOD
generalisation on graphs has been addressed with invariant learning, shift-aware training,
and disentangled representations [arjovsky2019; wu2022eerm; yang2021srgnn; li2022oodgnn],
and OOD detection has been studied separately [gui2023goodd]. In vision and sequence
models, test-time adaptation and training-free transductive methods are well established
[wang2021tent; sun2020ttt]. For graph ICL, neither the shift behaviour nor the
calibration behaviour has been measured systematically. We contribute a controlled shift
protocol with six families, a paired statistical analysis, and a negative control for the
L1 normalisation artifact that we found while running the noise experiments.

**Calibration and uncertainty.** Expected calibration error [naeini2015] and temperature
scaling [guo2017] are standard tools; modern networks are often miscalibrated in ways
that change under distribution shift [ovadia2019; minderer2021], and training-time
interventions such as mixup, focal loss, and label smoothing change calibration
[thulasidasan2019; mukhoti2020]. Distribution-free uncertainty sets are provided by
conformal prediction [angelopoulos2023], which has been extended to graph neural networks
[zargarbashi2023]. We focus on the training-free side: temperature scaling and
probability fusion, evaluated against a matched control that removes the confound of the
held-out context.

**Evaluation methodology.** Evaluation pitfalls in graph learning are well documented:
unfair splits and missing repeated runs [shchur2018], inconsistent model selection
[errica2020], and weak baselines under heterophily [platonov2023]. The v2 protocol follows
these recommendations: five seeds for the baseline suite, three seeds for the shift suite,
three-fold cross-validation for baseline hyperparameters inside the context, matched
controls for every training-free correction, and paired bootstrap intervals with
Wilcoxon tests reported alongside every headline comparison.

## Consolidated reference list (keys)

- [brown2020] Brown, T., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., et al. Language Models are Few-Shot Learners. NeurIPS, 2020.
- [garg2022] Garg, S., Tsipras, D., Liang, P., Valiant, G. What Can Transformers Learn In-Context? A Case Study of Simple Function Classes. NeurIPS, 2022.
- [akyurek2023] Akyürek, E., Schuurmans, D., Andreas, J., Ma, T., Zhou, D. What Learning Algorithm Is In-Context Learning? Investigations with Linear Models. ICLR, 2023.
- [vonoswald2023] von Oswald, J., Niklasson, E., Randazzo, E., Sacramento, J., Mordvintsev, A., Zhmoginov, A., Vladymyrov, M. Transformers Learn In-Context by Gradient Descent. ICML, 2023.
- [muller2022] Müller, S., Hollmann, N., Arango, S. P., Grabocka, J., Hutter, F. Transformers Can Do Bayesian Inference. ICLR, 2022.
- [hollmann2025] Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Gao, H. P., Hutter, F. Accurate Predictions on Small Data with a Tabular Foundation Model. Nature, 2025.
- [ephris] Lee, et al. Ephris: Message Passing Does More with Less for In-Context Learning on Graphs. arXiv:2609.37057, 2026.
- [gilt] GILT: An LLM-Free, Tuning-Free Graph Foundational Model for In-Context Learning. arXiv:2510.04567, 2025.
- [node4all] Node4All: A Universal Graph Model for Node-Level Tasks. arXiv:2607.17272, KDD 2026.
- [nodepfn] NodePFN: A Prior-Data Fitted Network for Graph Node-Level Tasks. arXiv:2604.19028, 2026.
- [acacia] Acacia: A Graph Foundation Model Trained from Scratch on Web Graphs. arXiv:2609.30894, 2026.
- [gtalign] GTAlign: Surprisingly Simple and Effective Multi-Domain Graph Foundation Model through Graph-to-Table Alignment. arXiv:2607.11374, 2026.
- [graphprompt] Liu, Z., Yu, X., Fang, Y., Zhang, X. GraphPrompt: Unifying Pre-Training and Downstream Tasks for Graph Neural Networks. WWW, 2023.
- [allinone] Sun, X., Cheng, H., Li, J., Liu, B., Guan, Z. All in One: Multi-Task Prompting for Graph Neural Networks. KDD, 2023.
- [prodigy] Huang, Q., Ren, H., Chen, P., Kržmanc, G., Zeng, D., Liang, P., Leskovec, J. PRODIGY: Enabling In-Context Learning over Graphs. NeurIPS (Spotlight), 2023.
- [graphany] Zhao, J., Zhu, Z., Galkin, M., Mostafa, H., Bronstein, M., Tang, J. GraphAny: A Foundation Model for Node Classification on Any Graph (Fully-Inductive Node Classification on Arbitrary Graphs). ICLR, 2025; arXiv:2405.20445.
- [graphgpt] Tang, J., Yang, Y., Wei, W., et al. GraphGPT: Graph Instruction Tuning for Large Language Models. SIGIR, 2024.
- [nodeground] NodeGround: A Node Classification Benchmark in the Graph Foundation Model Era. arXiv:2609.39673, 2026.
- [csbm] Deshpande, Y., Sen, S., Montanari, A., Mossel, E. Contextual Stochastic Block Models. NeurIPS, 2018.
- [baranwal2021] Baranwal, A., Fountoulakis, K., Jagannath, A. Graph Convolution for Semi-Supervised Classification: Improved Linear Separability and Out-of-Distribution Generalization. ICML, 2021.
- [baranwal2022] Baranwal, A., Fountoulakis, K., Jagannath, A. Effects of Graph Convolutions in Deep Networks. NeurIPS, 2022.
- [oono2020] Oono, K., Suzuki, T. Graph Neural Networks Exponentially Lose Expressive Power for Node Classification. ICLR, 2020.
- [cai2020] Cai, C., Wang, Y. A Note on Over-Smoothing for Graph Neural Networks. arXiv:2006.13318, 2020.
- [mixhop] Abu-El-Haija, S., Perozzi, B., Kapoor, A., Alipourfard, N., Liao, K., Harutyunyan, H., Steeg, G. V., Galstyan, A. MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing. ICML, 2019.
- [gprgnn] Chien, E., Peng, W.-C., Li, P., Milenkovic, O. Adaptive Universal Generalized PageRank Graph Neural Network. ICLR, 2021.
- [geomgcn] Pei, H., Wei, B., Chang, K. C.-C., Lei, Y., Yang, B. Geom-GCN: Geometric Graph Convolutional Networks. ICLR, 2020.
- [h2gcn] Zhu, J., Yan, Y., Zhao, L., He, M., Li, L., Cui, B. Beyond Homophily in Graph Neural Networks: Current Limitations and Effective Designs. NeurIPS, 2020.
- [acm] Luan, S., Hua, C., Lu, Q., Zhu, J., Zhao, M., Zhang, S., Chang, X.-W., Precup, D. Revisiting Heterophily for Graph Neural Networks. NeurIPS, 2022.
- [wrgnn] Suresh, S., Li, V., Hao, Z., Wu, L. Understanding and Exploiting the Role of Homophily in Graph Representation Learning: An Analysis Using the Stochastic Block Model. KDD, 2021.
- [platonov2023] Platonov, O., Kuznedelev, D., Diskin, M., Babenko, A., Prokhorenkova, L. A Critical Look at the Evaluation of GNNs under Heterophily: Are We Really Making Progress? ICLR, 2023.
- [lim2021linkx] Lim, D., Hohne, F., Li, X., Huang, S. L., Gupta, V., Bhalerao, O., Lim, S.-N. Large Scale Learning on Non-Homophilous Graphs: New Benchmarks and Strong Simple Methods. NeurIPS, 2021.
- [ma2022] Ma, Y., Liu, X., Shah, N., Tang, J. Is Homophily a Necessity for Graph Neural Networks? ICLR, 2022.
- [zhu2002] Zhu, X., Ghahramani, Z. Learning from Labeled and Unlabeled Data with Label Propagation. Technical Report CMU-CALD-02-107, Carnegie Mellon University, 2002.
- [zhou2004] Zhou, D., Bousquet, O., Lal, T., Weston, J., Schölkopf, B. Learning with Local and Global Consistency. NeurIPS, 2004.
- [bengio2006] Bengio, Y., Delalleau, O., Le Roux, N. Label Propagation and Quadratic Criterion. Semi-Supervised Learning, MIT Press, 2006.
- [wang2020zgl] Wang, H., Leskovec, J. Unifying Graph Convolutional Neural Networks and Label Propagation. arXiv:2002.06755, 2020.
- [huang2021cs] Huang, Q., He, H., Singh, A., Lim, S.-N., Benson, A. R. Combining Label Propagation and Simple Models Out-Performs Graph Neural Networks. ICLR, 2021.
- [arjovsky2019] Arjovsky, M., Bottou, L., Gulrajani, I., Lopez-Paz, D. Invariant Risk Minimization. arXiv:1907.02893, 2019.
- [wu2022eerm] Wu, Q., Zhao, H., Long, B., Jiang, J. Handling Distribution Shifts on Graphs: An Invariance Perspective. ICLR, 2022.
- [yang2021srgnn] Zhu, Q., Ponomareva, N., Han, J., Perozzi, B. Shift-Robust GNNs: Overcoming the Limitations of Localized Graph Training Data. NeurIPS, 2021.
- [li2022oodgnn] Li, H., Wang, X., Zhang, Z., Zhu, W. OOD-GNN: Out-of-Distribution Generalized Graph Neural Network. IEEE TKDE, 2022.
- [gui2023goodd] Gui, S., Li, X., Wang, L., Ji, S. GOOD-D: On Unsupervised Graph Out-of-Distribution Detection. WSDM, 2023.
- [wang2021tent] Wang, D., Shelhamer, E., Liu, S., Olshausen, B., Darrell, T. Tent: Fully Test-Time Adaptation by Entropy Minimization. ICLR, 2021.
- [sun2020ttt] Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., Hardt, M. Test-Time Training with Self-Supervision for Generalization under Distribution Shifts. ICML, 2020.
- [naeini2015] Naeini, M. P., Cooper, G. F., Hauskrecht, M. Obtaining Well Calibrated Probabilities Using Bayesian Binning. AAAI, 2015.
- [guo2017] Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. On Calibration of Modern Neural Networks. ICML, 2017.
- [ovadia2019] Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J. V., Lakshminarayanan, B., Snoek, J. Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift. NeurIPS, 2019.
- [minderer2021] Minderer, M., Djolonga, J., Romijnders, R., Hubis, F., Zhai, X., Houlsby, N., Tran, D., Lucic, M. Revisiting the Calibration of Modern Neural Networks. NeurIPS, 2021.
- [thulasidasan2019] Thulasidasan, S., Chennupati, G., Bilmes, J. A., Bhattacharya, T., Michalak, S. On Mixup Training: Improved Calibration and Predictive Uncertainty under Distributional Shift. NeurIPS, 2019.
- [mukhoti2020] Mukhoti, J., Kulharia, V., Sanyal, A., Golodetz, S., Torr, P. H. S., Dokania, P. K. Calibrating Deep Neural Networks Using Focal Loss. NeurIPS, 2020.
- [angelopoulos2023] Angelopoulos, A. N., Bates, S. Conformal Prediction: A Gentle Introduction. Foundations and Trends in Machine Learning, 2023.
- [zargarbashi2023] Zargarbashi, S. H., Antonelli, S., Bojchevski, A. Conformal Prediction Sets for Graph Neural Networks. ICML, 2023.
- [shchur2018] Shchur, O., Mumme, M., Bojchevski, A., Günnemann, S. Pitfalls of Graph Neural Network Evaluation. arXiv:1811.05868, 2018.
- [errica2020] Errica, F., Podda, M., Bacciu, D., Micheli, A. A Fair Comparison of Graph Neural Networks for Graph Classification. ICLR, 2020.
- [kipf2017] Kipf, T. N., Welling, M. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.
- [gat2018] Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., Bengio, Y. Graph Attention Networks. ICLR, 2018.
- [sage2017] Hamilton, W. L., Ying, R., Leskovec, J. Inductive Representation Learning on Large Graphs. NeurIPS, 2017.
- [appnp2019] Klicpera, J., Bojchevski, A., Günnemann, S. Predict Then Propagate: Graph Neural Networks Meet Personalized PageRank. ICLR, 2019.
- [planetoid2016] Yang, Z., Cohen, W. W., Salakhutdinov, R. Revisiting Semi-Supervised Learning with Graph Embeddings. ICML, 2016.
- [sen2008] Sen, P., Namata, G., Bilgic, M., Getoor, L., Galligher, B., Eliassi-Rad, T. Collective Classification in Network Data. AI Magazine, 29(3), 2008.
- [craven1998] Craven, M., DiPasquo, D., Freitag, D., McCallum, A., Mitchell, T., Nigam, K., Slattery, S. Learning to Extract Symbolic Knowledge from the World Wide Web. AAAI, 1998.
- [giles1998] Giles, C. L., Bollacker, K. D., Lawrence, S. CiteSeer: An Automatic Citation Indexing System. ACM DL, 1998.
- [pyg2019] Fey, M., Lenssen, J. E. Fast Graph Representation Learning with PyTorch Geometric. ICLR Workshop, 2019.
- [ogb2020] Hu, W., Fey, M., Zitnik, M., Dong, Y., Ren, H., Liu, B., Catasta, M., Leskovec, J. Open Graph Benchmark: Datasets for Machine Learning on Graphs. NeurIPS, 2020.
