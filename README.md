# graph-icl-shift

Code, result files, and paper tables for the study:

> **When Does Graph Structure Hurt Graph In-Context Learning? A Semi-Empirical Signed Boundary and a Principled Fusion Rule**
> Fengrui Dong, Shandong Agricultural University

The study analyzes a pretrained graph in-context learning (graph ICL) backbone, Ephris, with GILT as a second backbone, on seven public node classification graphs (Cora, Citeseer, PubMed, Cornell, Texas, Wisconsin, Reed98). The v3 study adds (i) a finite-context theory: two first-moment propositions for the neighbor-mean discriminant alpha = (C h - 1)/(C - 1), a finite-context proposition for the plug-in prototype variance V(k) = L^2 + 2 mu^2/k + 2 d/k + d/k^2, and a Brier-optimal fusion proposition with a closed-form weight lambda* and an automatic fusion test; (ii) a 3000-run CSBM phase diagram that confirms the law for k >= 10 (Spearman 0.966, MAE 3.64 pp), locates its failure at k <= 5 (Spearman 0.251, MAE 8.84 pp) and measures the in-context efficiency gap that edges can fill; (iii) a hardened stress test under six families of structural shift with eight baselines (including GPRGNN and H2GCN) and five seeds, with a normalization control for feature noise; and (iv) training-free corrections, including the cross-validated grid rule F2R-CV and the plug-in Brier rule on six graphs with design and held-out seeds, evaluated against matched controls and a second backbone. The v4 study adds a signed finite-context law: Propositions 4 and 5 model the pretrained predictor as a prior-locked propagator, show that a positive neighbour weight loses whenever alpha < 0, and locate the sign boundary k*(alpha) ~ 3.75 - 3.25 alpha; on the 3000-run CSBM grid the fitted line reproduces the sign of the observed gain in 173 of 200 cells in sample (125 of 132 with |gain| >= 2 pp) and transfers at 81-84% across signal scale and class count, while an inversion of the observed accuracy shows that the effective weight has the wrong sign at small k and is corrected later for alpha < 0. On an independent grid with new seeds (7, 8), new context sizes and new class counts, the fixed boundary predicts the sign in 312 of 360 cells (86.7%, against 83.1% for always predicting a gain; 237 of 247 with |gain| >= 2 pp, 96.0%; on the 61 harmful cells recall 54.1%, MCC 0.509), a Monte Carlo check confirms Propositions 4-5 at k >= 3 (MAE 2.56 pp at k = 3, 1.42 pp at k = 10), and a structure-abstention control (E14) shows that dropping the graph costs accuracy. The Brier fusion proposition is Proposition 6 in v4. The large-graph test (E23) adds Coauthor-CS, 18,333 nodes and 15 classes, where the plug-in rule is safe and abstains in three of six cells.

The submission version is the compressed manuscript `paper/DRAFT_V5.md` (main text about 8,200 prose words, structured abstract of 171 words with 12 numeric tokens, 8 tables, 5 figures; Appendix A proofs, Appendix B 21 tables, Appendix C 6 figures; 30 pages), assembled by `scripts/build_draft_v5.py` from `paper/v5_parts/` and converted by `scripts/make_docx_html_v5.py` (the L1/L2 figure is drawn by `scripts/fig12_l1l2.py`); the docx is `paper/D1_GraphICL_manuscript_v5.docx` and `scripts/check_manuscript_v5.py` checks word counts, abstract format, table and figure numbering, cross references and docx coverage. `scripts/e26_holm.py` computes the Holm-adjusted p values for the paired-test families (Section 9.3) from the existing statistics files and writes `outputs/e26_holm.json` and `.md`. The full v4 manuscript is `paper/DRAFT_V4.md` with tables in `paper/TABLES_V4.md`; the theoretical statements and proofs are in `paper/THEORY_V4.md` (Propositions 4-5, semi-empirical signed boundary; `THEORY.md` for Propositions 1-2, `THEORY_V3.md` for Proposition 3) and the design notes in `paper/UPGRADE_PLAN_V4.md`. The v3 manuscript (`paper/DRAFT_V3.md`, `paper/TABLES_V3.md`) and the earlier v2 and v1 versions are kept for history. The v4 document is assembled by `scripts/build_draft_v4.py` from `paper/DRAFT_V3.md` and `paper/v4_parts/`, tables by `paper/TABLES_V4.md`, and the submission HTML by `scripts/make_docx_html_v4.py` (40 table blocks, 10 figures), which is then converted to .docx with the html-to-doc tool; `scripts/clean_docx_meta.py` sets the author metadata and `scripts/fix_docx_pagination_v4.py` adds keep-with-next and no-row-split properties. `scripts/check_manuscript_v4.py` checks references, captions and placeholders.

## Repository layout

```
graph-icl-shift/
  scripts/                  experiment, analysis, and figure scripts
  outputs/                  raw result JSON files and summary markdown files
  outputs/figures/          paper figures (PDF and PNG; *_v2_* for v2, *_v3_* for v3, *_v4_* for v4)
  paper/DRAFT_V5.md         v5 submission manuscript (compressed; current)
  paper/v5_parts/           v5 sections used by build_draft_v5.py
  paper/DRAFT_V4.md         v4 manuscript draft (full version)
  paper/TABLES_V4.md        v4 tables
  paper/v4_parts/           v4 sections and table blocks used by build_draft_v4.py
  paper/THEORY_V4.md        Propositions 4-5 with proofs (semi-empirical signed boundary)
  paper/UPGRADE_PLAN_V4.md  v4 design notes: diagnosis, predictions, decision gates
  paper/DRAFT_V3.md         v3 manuscript draft
  paper/TABLES_V3.md        v3 tables generated from outputs/*.json
  paper/v3_parts/           new v3 sections and table blocks used by build_draft_v3.py
  paper/THEORY_V3.md        Propositions 3-4 with proofs (v3)
  paper/UPGRADE_PLAN_V3.md  v3 design notes: predictions, experiments, decision gates
  paper/DRAFT_V2.md         v2 manuscript draft
  paper/TABLES_V2.md        v2 tables
  paper/THEORY.md           Propositions 1-2 with proofs
  paper/RELATED_WORK_V2.md  related-work text and citation notes
  requirements.txt          base environment for the analysis scripts
  LICENSE                   MIT
```

No datasets, model checkpoints, or virtual environments are included.

## Environment

Experiments were run on Windows 11 with Git Bash, one RTX 4060 Laptop GPU (8 GB), and Python 3.11. Three environments were used:

| Role | Packages |
| --- | --- |
| `PY_GPU` (Ephris and all GNN/LP/MLP baselines) | Python 3.11, torch 2.14.1+cu126, torch-geometric 2.8.0, ephris 1.0.1, numpy, scipy, scikit-learn |
| `PY_GILT` (second backbone) | Python 3.11, torch 2.3.0+cu121, torch-scatter, torch-sparse, torch-geometric 2.7.0, and the GILT release requirements |
| `PY_ANA` (summaries, statistics, figures) | Python 3.11, numpy, scipy, matplotlib (no torch needed) |

A minimal CPU environment for the analysis scripts is described in `requirements.txt`. For the GPU environment, install torch for your CUDA version first, then:

```bash
pip install torch-geometric==2.8.0 ephris==1.0.1
```

## Data

Datasets are downloaded by PyTorch Geometric on first use into `./data`:

- Cora: `Planetoid(root="data", name="Cora")`
- Citeseer: `Planetoid(root="data", name="Citeseer")`
- PubMed: `Planetoid(root="data", name="PubMed")`
- Cornell, Texas, Wisconsin: `WebKB(root="data", name=...)`
- Reed98: `LINKXDataset(root="data", name="reed98")`

`scripts/fetch_extra_data.py` downloads and preprocesses the extra citation graphs. Coauthor-CS (18333 nodes, 6805 features, 15 classes) is used in the large-graph test (E23, Section 8.5): 15 classes exceed the 10-way head of the checkpoint, so Ephris decodes with an eight-column ECOC codebook; the six cells (k in {3, 5}, seeds 42/0/1) give +0.20 pp for the plug-in rule over Ephris (3 wins, 0 losses) with lambda_hat* in [-0.19, 0.22].

## Pretrained weights

Weights are not redistributed in this repository.

- **Ephris**: downloaded by the `ephris` package from Hugging Face (`nums-ai/ephris`). If Hugging Face is slow from your network, set `HF_ENDPOINT=https://hf-mirror.com` for the first run; afterwards `HF_HUB_OFFLINE=1` works with the cached weights.
- **GILT**: clone `https://github.com/yiming421/inductnode` into `code/gilt` and place the released checkpoint at `code/gilt/checkpoints/gilt_model.pt`. The GILT scripts add `code/gilt` to `sys.path` and use the repository's inference utilities and preprocessing.

## Reproducing the experiments

All scripts resolve paths relative to the repository root (`ROOT = parent of scripts/`) and write JSON results into `outputs/`. Most scripts are resumable: records already present in the output file are skipped, so a run can be restarted after an interruption. Use a fresh `--out` path or delete the file to recompute from scratch.

```bash
# E1: clean baselines, 5 graphs x 2 budgets x 5 seeds x 7 methods
PY_GPU scripts/e1_baselines.py
# E1b: second backbone GILT, 5 graphs x 2 budgets x 5 seeds (needs code/gilt)
PY_GILT scripts/e1b_gilt.py
# GILT reproduction check on Citeseer and PubMed (low budget)
PY_GILT scripts/e1b_gilt.py --datasets citeseer,pubmed --regimes low --seeds 42,0,1 --out outputs/e1b_gilt_extra.json

# E2a: CSBM, C=3, h x s x budget x 3 seeds x 8 methods
PY_GPU scripts/e2_synthetic.py
# E2b: CSBM budget sweep
PY_GPU scripts/e2b_budget.py
# E2c: class-count sweep (C=2 and C=5)
PY_GPU scripts/e2_synthetic.py --classes 2 --out outputs/e2c_c2.json
PY_GPU scripts/e2_synthetic.py --classes 5 --out outputs/e2c_c5.json

# E3: structural shift stress test, 5 graphs x 17 configs x 3 seeds x 6 methods
PY_GPU scripts/e3_shift.py
# E3 with GILT, 4 graphs x 17 configs x 3 seeds
PY_GILT scripts/e3_gilt.py
# E3c: feature-noise normalization control
PY_GPU scripts/e3c_noise_control.py
# E3 discriminant correlation table
PY_ANA scripts/e3_discriminant.py

# E4: training-free fixes and matched control
PY_GPU scripts/e4_fixes.py
# E4 F1: PPR versus random context selection
PY_GPU scripts/e4_f1.py

# E5: paired statistics and figures (v1 manuscript)
PY_ANA scripts/e5_stats.py
PY_ANA scripts/e5_figures.py

# E6: hardened baselines (CV-selected lr/width, GPRGNN and H2GCN added), 5 graphs
PY_GPU scripts/e6_hardened_baselines.py
# E7: clean baselines on Citeseer and PubMed, 5 seeds, 9 methods
PY_GPU scripts/e1_baselines.py --datasets citeseer,pubmed --out outputs/e7_new_graphs.json
# E6b: hardened baselines under the 17-configuration shift suite (deployed with the E6 choices)
PY_GPU scripts/e6b_shift_baselines.py

# E8: regime-aware LP fusion (F2R), 7 graphs x budget k3/k5 x 3 seeds x 5 methods
PY_GPU scripts/e8_f2r.py --datasets cora,citeseer,pubmed,cornell,texas,wisconsin,reed98 \
  --shifts budget --levels k3,k5 --out outputs/e8_f2r.json
# E8b: a priori cross-validated fusion (F2R-CV), 3 graphs x budget k3/k5 x 3 seeds x 2 methods
PY_GPU scripts/e8b_f2rcv.py --datasets cora,citeseer,pubmed --seeds 42,0,1 \
  --shifts budget --levels k3,k5 --out outputs/e8b_f2rcv.json
# E9: numerical check of Propositions 1-2
PY_ANA scripts/e9_theory_check.py

# E10: v2 statistics, tables, and figures
PY_ANA scripts/e10_stats.py
PY_ANA scripts/e10_tables.py
PY_ANA scripts/e10_figures.py

# E11: CSBM phase diagram (3000 runs) and analysis of Proposition 3
PY_GPU scripts/e11_csbm_grid.py --out outputs/e11_csbm_grid.json
PY_ANA scripts/e11_theory.py

# E12: plug-in Brier fusion vs the grid rule (six graphs, five seeds)
PY_GPU scripts/e12_plugin_fusion.py --datasets cora,citeseer,pubmed --seeds 42,0,1,2,3 --levels k3,k5
PY_GPU scripts/e12_plugin_fusion.py --datasets cornell,texas,wisconsin --seeds 42,0,1 --levels k3,k5
PY_ANA scripts/e12_analyze.py

# E13: second backbone GILT with the same plug-in rule (needs code/gilt)
PY_GILT scripts/e13_gilt_budget.py

# E16: signed boundary and effective-weight inversion (uses E11 outputs)
PY_ANA scripts/e16_signed_law.py

# E17/E18: independent validation grid (new seeds 7, 8; k in 2..15; C in 2..7)
PY_GPU scripts/e11_csbm_grid.py --classes 2,3,4,5,6,7 --homophily 0.1,0.3,0.5,0.7,0.9 --signal 0.5,1.0 --kshots 2,4,6,8,12,15 --seeds 7,8 --methods Ephris,Ephris-noEdge --out outputs/e17_boundary_validation.json
PY_ANA scripts/e18_validate_boundary.py

# E19: Monte Carlo check of Propositions 4-5
PY_ANA scripts/e19_check_props45.py

# E20: old finite-context reference vs signed boundary on the E17 grid
PY_ANA scripts/e20_oldlaw_vs_signed.py

# E21: plug-in rule on Reed98, the seventh graph (small out-of-fold context)
PY_GPU scripts/e12_plugin_fusion.py --datasets reed98 --seeds 42,0,1 --levels k3,k5 --out outputs/e21_reed98.json
PY_ANA scripts/e21_reed98_analyze.py

# E22: per-query adaptive fusion weight (R2) vs the global plug-in rule
PY_GPU scripts/e22_perquery_lambda.py --datasets cora,citeseer,pubmed --seeds 42,0,1,2,3 --levels k3,k5 --out outputs/e22_perquery_lambda.json
PY_GPU scripts/e22_perquery_lambda.py --datasets cornell,texas,wisconsin --seeds 42,0,1 --levels k3,k5 --out outputs/e22_perquery_lambda.json
PY_ANA scripts/e22_analyze.py

# E23: plug-in fusion on the large graph Coauthor-CS (15 classes, eight-column ECOC; six cells)
PY_GPU scripts/e12_plugin_fusion.py --datasets coauthor-cs --seeds 42,0,1 --levels k3,k5 --out outputs/e23_coauthor.json
PY_ANA scripts/e23_coauthor_analyze.py

# E14: structure abstention control (Ephris vs no-edge vs LP on budget cells)
PY_GPU scripts/e14_abstain.py --datasets cornell,texas,wisconsin --seeds 42,0,1 --levels k3,k5
PY_GPU scripts/e14_abstain.py --datasets cora,citeseer,pubmed --seeds 42,0,1,2,3 --levels k3,k5

# E24: signed boundary on real graphs (WebKB at k = 1, 10, 20; citation k = 3, 5 from E14)
PY_GPU scripts/e14_abstain.py --datasets cornell,texas,wisconsin --seeds 42,0,1 --levels k1,k10,k20 --out outputs/e24_realgraph_boundary.json
PY_GPU scripts/e14_abstain.py --datasets cora,citeseer,pubmed --seeds 42,0,1,2,3 --levels k1 --out outputs/e24_realgraph_boundary_cite_k1.json
PY_ANA scripts/e24_realgraph_analyze.py

# E25: L2-normalized hardened baselines on the 64-cell shift suite
PY_GPU scripts/e25_l2_stress.py --datasets cora,cornell,texas,wisconsin --seeds 42,0,1 --out outputs/e25_l2_stress.json
PY_ANA scripts/e25_l2_analyze.py

# E26: Holm-adjusted p values for the paired-test families (no new experiments)
PY_ANA scripts/e26_holm.py

# v5 manuscript: draft, submission HTML, checks
PY_ANA scripts/build_draft_v5.py
PY_ANA scripts/make_docx_html_v5.py
PY_ANA scripts/check_manuscript_v5.py

# v4 manuscript: draft, tables, submission HTML, checks
PY_ANA scripts/build_draft_v4.py
PY_ANA scripts/check_manuscript_v4.py
PY_ANA scripts/make_docx_html_v4.py

# v3 manuscript: draft, tables, submission HTML, checks
PY_ANA scripts/build_draft_v3.py
PY_ANA scripts/make_tables_v3.py
PY_ANA scripts/make_docx_html_v3.py
PY_ANA scripts/check_manuscript_v3.py
```

Notes:

- `e3_shift.py` accepts `--shifts all` (default) or a subset; `--datasets` and `--seeds` restrict the run.
- `e3_shift.py`, `e4_fixes.py`, `e6*.py`, `e8*.py` expect the PyG datasets under `./data`; the CSBM scripts generate synthetic graphs in memory.
- `e6b_shift_baselines.py` reads `outputs/e6_hardened_baselines.json` to pick, per (dataset, method), the most frequent cross-validated configuration, and `e8b_f2rcv.py` reuses the trigger of `e8_f2r.py`.
- `e5_stats.py`, `e10_stats.py`, `e10_tables.py`, `e10_figures.py` read the JSON files in `outputs/` and require only numpy, scipy, and matplotlib.

## Result files and paper mapping (v4 manuscript)

| Paper item | File |
| --- | --- |
| Table 1, Table 2, Fig. 1 | `outputs/e2_synthetic.json`, `outputs/e2b_budget.json`, `outputs/e2c_c2.json`, `outputs/e2c_c5.json` |
| Table 3, Table 4, Fig. 2, Fig. 3 | `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`, `outputs/e11_theory_v3.md` |
| Table 3b, Table 3c, Fig. 10 | `outputs/e16_signed_law.json`, `outputs/e16_signed_law.md` |
| Table 3d (independent validation) | `outputs/e17_boundary_validation.json`, `outputs/e18_boundary_validation.json`, `outputs/e18_boundary_validation.md` |
| Numerical check of Propositions 4-5 | `outputs/e19_props45_check.json`, `outputs/e19_props45_check.md` |
| Table 3d, bottom (old reference vs signed boundary) | `outputs/e20_law_comparison.json`, `outputs/e20_law_comparison.md` |
| Table 14b (Reed98, context-size limit) | `outputs/e21_reed98.json`, `outputs/e21_reed98_stats.json`, `outputs/e21_reed98_stats.md` |
| Table 14c, Fig. 11 (per-query weights, R2) | `outputs/e22_perquery_lambda.json`, `outputs/e22_stats.json`, `outputs/figures/fig11_v4_perquery.pdf` |
| Table 14d (large graph, E23) | `outputs/e23_coauthor.json`, `outputs/e23_coauthor_stats.json`, `outputs/e23_coauthor_stats.md` |
| E14 control (Section 8.4) | `outputs/e14_abstain.json` |
| Table 3e (real-graph boundary, E24) | `outputs/e14_abstain.json`, `outputs/e24_realgraph_boundary.json`, `outputs/e24_realgraph_boundary_cite_k1.json`, `outputs/e24_realgraph_boundary_stats.json` |
| Table 5 | `outputs/dataset_stats.json` |
| Table 6, Table A1, Fig. 4 | `outputs/e1_baselines.json`, `outputs/e6_hardened_baselines.json`, `outputs/e7_new_graphs.json`, `outputs/e10_stats.json` |
| Table 7 | `outputs/e3_shift.json`, `outputs/e3_gilt.json`, `outputs/e1b_gilt_extra.json` |
| Table 8, Table 9, Table 10, Table A2, Fig. 6 | `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`, `outputs/e10_stats.json` |
| Table 9b (L2 rerun, E25) | `outputs/e25_l2_tuning.json`, `outputs/e25_l2_stress.json`, `outputs/e25_l2_stats.json`, `outputs/e25_l2_stats.md` |
| Table 11, Fig. 7 | `outputs/e3c_noise_control.json` |
| Table 12 | `outputs/e4_fixes.json`, `outputs/e4_f1.json`, `outputs/e5_stats.json` |
| Table 13, Table A3, Table A3b, Fig. 8 | `outputs/e8_f2r.json`, `outputs/e8b_f2rcv.json`, `outputs/e10_stats.json` |
| Table 14, Fig. 9 | `outputs/e12_plugin_fusion.json`, `outputs/e12_stats.json`, `outputs/e12_stats.md` |
| Table 15 | `outputs/e13_gilt_budget.json` |
| Propositions 1-2 | `paper/THEORY.md`, `outputs/e9_theory_check.json` |
| Proposition 3 | `paper/THEORY_V3.md`, `outputs/e11_theory_v3.json` |
| Propositions 4-5 | `paper/THEORY_V4.md`, `outputs/e16_signed_law.json` |
| Proposition 6 | `paper/THEORY_V3.md`, `outputs/e12_stats.json` |
| Fig. 5 | `outputs/e3_shift.json` |
| Table source map | `paper/TABLES_V4.md` (v3: `paper/TABLES_V3.md`) |

## Result files and paper mapping (v2 manuscript, for reference)

| Paper item | File |
| --- | --- |
| Table 1 | `outputs/dataset_stats.json` |
| Table 2, Table A1, Fig. 1 | `outputs/e1_baselines.json`, `outputs/e6_hardened_baselines.json`, `outputs/e7_new_graphs.json`, `outputs/e6_summary.md`, `outputs/e10_stats.json` |
| Table 3, Table 3b, Fig. 2 | `outputs/e2_synthetic.json`, `outputs/e2b_budget.json`, `outputs/e2c_c2.json`, `outputs/e2c_c5.json`, `outputs/e2_summary.md` |
| Table 4 | `outputs/e3_shift.json`, `outputs/e3_gilt.json`, `outputs/e1b_gilt_extra.json` |
| Table 5, Table 5b, Table 6, Table A2, Fig. 4 | `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`, `outputs/e6b_summary.md`, `outputs/e10_stats.json` |
| Table 7, Fig. 5 | `outputs/e3_shift.json`, `outputs/e3_gilt.json`, `outputs/e3c_noise_control.json` |
| Table 8 | `outputs/e4_fixes.json`, `outputs/e4_f1.json`, `outputs/e4_summary.md`, `outputs/e5_stats.json` |
| Table 9, Table A3, Table A3b, Fig. 6 | `outputs/e8_f2r.json`, `outputs/e8b_f2rcv.json`, `outputs/e8_summary.md`, `outputs/e8b_summary.md`, `outputs/e10_stats.json` |
| Propositions 1-2 | `paper/THEORY.md`, `outputs/e9_theory_check.json` |
| Fig. 3 | `outputs/e3_shift.json` |
| Table source map | `paper/TABLES_V2.md` (v1: `paper/TABLES.md`) |

Every JSON record stores the dataset, shift family, level, seed, method, context and query sizes, accuracy, macro-F1, AUROC when defined, ECE, and runtime.

## Protocol summary

- **Metrics**: accuracy, macro-F1, ECE with 15 equal-width confidence bins. OOD gap is clean accuracy minus shifted accuracy in percentage points; ECE gap is shifted ECE minus clean ECE.
- **Seeds**: 42, 0, 1, 2, 3 for E1/E1b/E6/E7; 42, 0, 1 for E2/E3/E6b/E8/E8b; 42, 0 for E3c/E4; 42, 0, 1 for the E11 CSBM grid; 7, 8 for the E17 validation grid; 42, 0, 1 (design) and 2, 3 (held-out) for E12 on the citation graphs, 42, 0, 1 on WebKB; 42, 0, 1, 2, 3 for E13.
- **Hardened baselines** (`scripts/e6_hardened_baselines.py`): 200 full-batch epochs, dropout 0.5, weight decay 5e-4, learning rate in {0.01, 0.005} and hidden width in {64, 128} selected by three-fold stratified cross-validation inside the context, then refit on the full context. Baselines: GCN, GAT, GraphSAGE, APPNP, GPRGNN, H2GCN, label propagation, MLP.
- **Paired statistics**: pairing by (dataset, configuration, seed); 10,000 bootstrap resamples for 95% confidence intervals; two-sided Wilcoxon signed-rank tests; bootstrap generator seeded at 2026.
- **Shift operators** (`scripts/shifts.py`): degree-preserving double-edge swaps toward target homophily, Gaussian feature noise at target SNR, long-tailed query prior (rho = 0.5), 20:1 context class imbalance with disjoint query set, degree strata (top/bottom 25%), and label budgets k = 1, 3, 5, 10, 20.
- **Fixes**: F1 PPR context selection (alpha = 0.9); F2 context-CV lambda fusion with label propagation over lambda in {0, 0.25, 0.5, 0.75, 1}; F3 temperature scaling over an 80-point log grid from 0.05 to 10; F3a holds out 10% when context size is at least 200; Ephris-75 is the matched control on the same 75% fit context. F2R fires only when 2 <= k_hat <= 5, C >= 3, and the label-free feature homophily ratio h_feat >= 1.5, and fuses Ephris and LP posteriors with a weight chosen by cross-validation inside the context. F2R-CV keeps the trigger and replaces the single holdout by three-fold stratified cross-validation: the weight is chosen on pooled out-of-fold predictions (accuracy, NLL tie-break) and deployed on the full context, so lambda = 0 reproduces Ephris exactly. The v3 plug-in rule drops the trigger and the grid: lambda_hat* = <e - p_E, p_L - p_E>/||p_L - p_E||^2 is averaged over the same three out-of-fold splits, the deployed weight is clip(lambda_hat*, 0, 1) if lambda_hat* > 0 and zero otherwise, and an optional out-of-fold guard fuses only when the out-of-fold accuracy of the fused prediction exceeds that of the backbone. E12 compares the plug-in rule with the trigger-free grid rule, the guarded variant, and a convex mixture-NLL variant.

## Main findings

1. **Theory and mechanism.** For a CSBM with C classes and edge homophily h, the expected neighbor feature mean of a class-c node is alpha * mu_c with alpha = (C h - 1)/(C - 1), and the Bayes structure gain is monotone in |alpha| and vanishes at h = 1/C. On synthetic graphs the structure gain of Ephris over a no-edge control is non-monotone in h and collapses near h = 1/C; on rewired real graphs the discriminant predicts within-graph rank order (dataset-demeaned Pearson 0.749, Spearman 0.830).
2. **Clean accuracy with hardened baselines.** Under the high budget, Ephris is best on five of seven graphs (Cornell, Texas, Wisconsin, PubMed, Reed98) and tied on Cora and Citeseer, with a paired margin of +5.7 to +7.3 pp over the three strongest hardened baselines. Under the low budget, global propagation is better on the three multi-class citation graphs.
3. **Robustness under structural shift.** Over 64 shifted cells with hardened baselines, Ephris attains the best or tied accuracy in 48 of 64 cells (46 strictly best, 2 ties) with a paired margin of +1.79 pp over the best hardened baseline (95% CI [+0.60, +2.94], p = 3e-6) and lower ECE than every baseline (0.0970 versus 0.1303-0.1872). The budget family is its main failure mode (-3.95 pp). With the same baselines retrained on L2-normalized inputs (E25: 1,428 records, 7 methods, hyperparameters re-selected under L2) the margin falls to +0.11 pp by cell mean (41 of 64 best or tied; paired -0.78 pp, 95% CI [-1.89, +0.25]), the noise-family gap from +6.06 to +2.10 pp, and the non-noise mean from +1.10 to -0.55 pp; only context imbalance (+4.90) and degree (+3.25) remain in Ephris's favour.
4. **Normalization artifact.** Part of the apparent feature-noise robustness of graph ICL under the L1 protocol is an artifact of row-L1 input normalization; with L2, z-score, or PCA inputs the GNN baselines are much more noise-robust. The L2 rerun of the full 64-cell suite (E25) shows that the artifact extends beyond noise: it accounts for most of the overall margin over tuned GNNs, and the ECE gap vanishes under L2 (dECE -0.0001).
5. **Semi-empirical signed boundary (v4).** A prior-locked positive propagator loses whenever alpha < 0 and alpha^2 <= tau^2 (Proposition 4; when alpha^2 > tau^2 only below a threshold weight), and with finite context its effective weight is anti-aligned until the boundary k*(alpha) = k_0 ln(1 + b_0/|b*|) of Proposition 5, which on the grid is well approximated by the fitted line k* ~ 3.75 - 3.25 alpha. On the 3000-run grid the reference predicts a non-negative gain in all 200 cells while 48 of 120 low-context cells are negative; the harm is concentrated at alpha < 0 and k <= 5 (61% negative, mean -2.95 pp, against 4% at k >= 10). The fitted line reproduces the sign in 173 of 200 cells in sample (125 of 132 with |gain| >= 2 pp) and transfers at 81-84% across s and C; an inversion of the observed accuracy locates the correction of the effective weight between k = 5 and k = 10 for alpha < 0. On the independent grid the unsigned reference predicts a negative gain in only 6 of the 61 harmful cells (recall 9.8%, balanced accuracy 53.9%, MCC 0.163; 298/360 overall), against 33 of 61 for the semi-empirical boundary (recall 54.1%, balanced accuracy 73.9%, MCC 0.509; 312/360, Wilson 95% CI [82.8, 89.8]). On the independent grid (E17, 1440 runs, seeds 7 and 8, k in {2, 4, 6, 8, 12, 15}, C in {2..7}) the boundary fixed from E11 predicts the sign in 312 of 360 cells (86.7%, against 83.1% for always predicting a gain) and in 237 of 247 cells with |gain| >= 2 pp (96.0%), the harmful region reproduces (alpha < 0, k <= 4: mean -2.67 pp, 75.0% negative), and a Monte Carlo check (E19, 480 cells) reproduces Propositions 4-5 with MAE 2.56 pp at k = 3 and 1.42 pp at k = 10. Removing the graph is not a free lunch (E14: WebKB -2.13 pp; Cora -11.9 pp, Citeseer -6.7 pp; PubMed +0.62 pp over 10 cells, still 9.0 pp below label propagation). On six real graphs at k in {1, 3, 5, 10, 20} (E24) the fixed boundary predicts 19 of 24 signs (79.2%, Wilson 95% CI [59.5, 90.8], against 75.0% for always predicting a gain); on the heterophilous graphs the mean gain is +0.01 pp below the boundary (67% negative, n = 6) against +3.73 pp and no negative cell above it (n = 9; one-sided Mann-Whitney p = 0.0088); in the predicted harm region of the citation graphs (k = 1) the gain is +0.46 (Cora), -0.69 (Citeseer) and +0.51 (PubMed) pp; the harm on real graphs is shallow (at most 1.9 pp), and the label-free feature homophily ranks the 24 cells as alpha does (Spearman 0.903).
6. **Finite-context law and its boundary (v3).** Proposition 3 predicts the gain of the graph over features as Delta_ref(alpha, k) = A_C(m_graph(k)) - A_C(m_feat(k)) with no free parameter. On the 3000-run CSBM grid the prediction is quantitative for k >= 10 (Spearman 0.966, MAE 3.64 pp, bias -3.43 pp, n = 80) and fails for k <= 5 (Spearman 0.251, MAE 8.84 pp, bias +4.91 pp, n = 120); the in-context efficiency gap is largest in the failing regime (13.08 pp at k = 3, up to 21.07 pp at C = 2, against 3.62 pp at k = 10).
7. **Brier-optimal plug-in fusion (v3).** On six graphs the plug-in rule gains +8.70 pp over Ephris on the design seeds (95% CI [+5.23, +12.72], 16 wins, 0 losses, p = 4.4e-4) and +7.82 pp on the held-out seeds (95% CI [+4.83, +10.94], 12 wins, 0 losses, p = 4.9e-4), matches the trigger-free grid rule within 1.4 pp in either direction, lowers ECE from 0.0961 to 0.0825 and 0.0735, and loses only 0.40 pp on the WebKB cells where the hand-set trigger never fires (grid rule -1.97 pp; out-of-fold guard 1 of 18 cells, -0.07 pp). The mixture-NLL variant is discarded (-20.65 pp on WebKB). A second backbone (GILT) confirms that the fusion boundary is a property of the pair of predictors, while the plug-in rule's advantage over the grid depends on the strength of the backbone. The rule has a context-size floor: on Reed98 (binary, C = 2, k in {3, 5}, out-of-fold context 6-10 nodes) lambda_hat* exceeds 1 in 4 of 6 cells and is clipped to 1, the rule fires in all 6 cells, the mean gain is -0.37 pp (95% CI [-5.14, +4.24], 4 wins / 2 losses, p = 1.0) and ECE improves from 0.1563 to 0.1234 (Table 14b); on the six graphs of Table 14 the smallest out-of-fold context is 9 and single-cell losses of up to 6.47 pp occur, which the out-of-fold guard removes. Per-query weights (E22, 48 cells) have a large oracle headroom (+11.9 pp over the global plug-in rule, 48/48 wins; design +14.1, held-out +12.1, WebKB +9.5 pp), but a label-free mapping fitted on the 9 to 35 out-of-fold nodes of a cell does not realise it: a ridge regression on seven query-time observables gives +0.58 pp on the design seeds, -0.62 pp on the held-out seeds and -5.19 pp on WebKB, a three-bin rule on the LP margin gives +1.31, +0.30 and -2.60 pp, and pooled over the 48 cells they are -1.88 pp (p = 0.08) and -0.41 pp (p = 0.87); the scalar rule is kept. On the large graph Coauthor-CS (18,333 nodes, 15 classes, eight-column ECOC; E23) the rule is safe and mostly abstains: lambda_hat* stays in [-0.19, 0.22], it never falls below Ephris (+0.20 pp, 3 wins, 0 losses, p = 0.25), and ECE does not improve (0.2077 against 0.1941).
8. **Training-free correction and its boundary.** On 104 shifted cells, always-on LP fusion loses 0.45 pp and raises ECE by 0.025; temperature scaling restores about 70% of the calibration cost of a holdout (-0.0105 ECE versus the matched control) but cannot recover accuracy; PPR context selection loses 2.17 pp. The a priori regime-aware fusion F2R gains +1.42 pp on the budget grid but raises ECE. The cross-validated variant F2R-CV gains +10.06 pp over Ephris on the six triggered cells (95% CI [+6.72, +13.82], 17 wins and 1 loss, p = 2.3e-5) without raising ECE (0.0951 to 0.0905), and is positive in every triggered cell; a temperature fitted on out-of-fold fusion does not transfer to the deployed full-context fusion (+0.0256 ECE).

## License

MIT License. See `LICENSE`.

## Contact

Fengrui Dong, Shandong Agricultural University, 2787840694@qq.com, ORCID 0009-0003-2466-3765.
