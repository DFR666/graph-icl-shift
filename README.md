# graph-icl-shift

Code, result files, and paper tables for the study:

> **When Does Graph In-Context Learning Pay Off? A Study of Ephris on Structural Bias, Shift Robustness, and Training-Free Correction**
> Fengrui Dong, Shandong Agricultural University

The study analyzes a pretrained graph in-context learning (graph ICL) backbone, Ephris, with GILT as a second backbone, on seven public node classification graphs (Cora, Citeseer, PubMed, Cornell, Texas, Wisconsin, Reed98). It covers (i) a first-moment theory and controlled CSBM analysis of when graph structure helps, (ii) a hardened stress test under six families of structural shift with eight baselines (including GPRGNN and H2GCN) and five seeds, (iii) a normalization control for feature noise, and (iv) training-free corrections (LP fusion, regime-aware fusion F2R, cross-validated fusion F2R-CV, context temperature scaling, PPR context selection) evaluated against a matched holdout control.

The current manuscript is `paper/DRAFT_V2.md` with tables in `paper/TABLES_V2.md`. The earlier version (`paper/DRAFT.md`, `paper/TABLES.md`) is kept for history. The submission document is assembled from these two files by `scripts/make_docx_html_v2.py`, which writes `paper/_build/manuscript_v2.html` (text, 21 table blocks, 6 figures) and is then converted to .docx with the html-to-doc tool; `scripts/fix_docx_pagination_v2.py` adds keep-with-next and no-row-split properties to the converted file.

## Repository layout

```
graph-icl-shift/
  scripts/                  experiment, analysis, and figure scripts
  outputs/                  raw result JSON files and summary markdown files
  outputs/figures/          paper figures (PDF and PNG; *_v2_* are used by the v2 manuscript)
  paper/DRAFT_V2.md         v2 manuscript draft
  paper/TABLES_V2.md        v2 tables generated from outputs/*.json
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

`scripts/fetch_extra_data.py` downloads and preprocesses the extra citation graphs. Coauthor-CS (18333 nodes, 15 classes) was also preprocessed but is not part of the main experiments because one Ephris inference takes more than 11 minutes on the reference hardware.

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
# E8b: pre-registered cross-validated fusion (F2R-CV), 3 graphs x budget k3/k5 x 3 seeds x 2 methods
PY_GPU scripts/e8b_f2rcv.py --datasets cora,citeseer,pubmed --seeds 42,0,1 \
  --shifts budget --levels k3,k5 --out outputs/e8b_f2rcv.json
# E9: numerical check of Propositions 1-2
PY_ANA scripts/e9_theory_check.py

# E10: v2 statistics, tables, and figures
PY_ANA scripts/e10_stats.py
PY_ANA scripts/e10_tables.py
PY_ANA scripts/e10_figures.py
```

Notes:

- `e3_shift.py` accepts `--shifts all` (default) or a subset; `--datasets` and `--seeds` restrict the run.
- `e3_shift.py`, `e4_fixes.py`, `e6*.py`, `e8*.py` expect the PyG datasets under `./data`; the CSBM scripts generate synthetic graphs in memory.
- `e6b_shift_baselines.py` reads `outputs/e6_hardened_baselines.json` to pick, per (dataset, method), the most frequent cross-validated configuration, and `e8b_f2rcv.py` reuses the trigger of `e8_f2r.py`.
- `e5_stats.py`, `e10_stats.py`, `e10_tables.py`, `e10_figures.py` read the JSON files in `outputs/` and require only numpy, scipy, and matplotlib.

## Result files and paper mapping (v2 manuscript)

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
- **Seeds**: 42, 0, 1, 2, 3 for E1/E1b/E6/E7; 42, 0, 1 for E2/E3/E6b/E8/E8b; 42, 0 for E3c/E4.
- **Hardened baselines** (`scripts/e6_hardened_baselines.py`): 200 full-batch epochs, dropout 0.5, weight decay 5e-4, learning rate in {0.01, 0.005} and hidden width in {64, 128} selected by three-fold stratified cross-validation inside the context, then refit on the full context. Baselines: GCN, GAT, GraphSAGE, APPNP, GPRGNN, H2GCN, label propagation, MLP.
- **Paired statistics**: pairing by (dataset, configuration, seed); 10,000 bootstrap resamples for 95% confidence intervals; two-sided Wilcoxon signed-rank tests; bootstrap generator seeded at 2026.
- **Shift operators** (`scripts/shifts.py`): degree-preserving double-edge swaps toward target homophily, Gaussian feature noise at target SNR, long-tailed query prior (rho = 0.5), 20:1 context class imbalance with disjoint query set, degree strata (top/bottom 25%), and label budgets k = 1, 3, 5, 10, 20.
- **Fixes**: F1 PPR context selection (alpha = 0.9); F2 context-CV lambda fusion with label propagation over lambda in {0, 0.25, 0.5, 0.75, 1}; F3 temperature scaling over an 80-point log grid from 0.05 to 10; F3a holds out 10% when context size is at least 200; Ephris-75 is the matched control on the same 75% fit context. F2R fires only when 2 <= k_hat <= 5, C >= 3, and the label-free feature homophily ratio h_feat >= 1.5, and fuses Ephris and LP posteriors with a weight chosen by cross-validation inside the context. F2R-CV keeps the trigger and replaces the single holdout by three-fold stratified cross-validation: the weight is chosen on pooled out-of-fold predictions (accuracy, NLL tie-break) and deployed on the full context, so lambda = 0 reproduces Ephris exactly.

## Main findings

1. **Theory and mechanism.** For a CSBM with C classes and edge homophily h, the expected neighbor feature mean of a class-c node is alpha * mu_c with alpha = (C h - 1)/(C - 1), and the Bayes structure gain is monotone in |alpha| and vanishes at h = 1/C. On synthetic graphs the structure gain of Ephris over a no-edge control is non-monotone in h and collapses near h = 1/C; on rewired real graphs the discriminant predicts within-graph rank order (dataset-demeaned Pearson 0.749, Spearman 0.830).
2. **Clean accuracy with hardened baselines.** Under the high budget, Ephris is best on five of seven graphs (Cornell, Texas, Wisconsin, PubMed, Reed98) and tied on Cora and Citeseer, with a paired margin of +5.7 to +7.3 pp over the three strongest hardened baselines. Under the low budget, global propagation is better on the three multi-class citation graphs.
3. **Robustness under structural shift.** Over 64 shifted cells with hardened baselines, Ephris attains the best or tied accuracy in 48 of 64 cells (46 strictly best, 2 ties) with a paired margin of +1.79 pp over the best hardened baseline (95% CI [+0.60, +2.94], p = 3e-6) and lower ECE than every baseline (0.0970 versus 0.1303-0.1872). The budget family is its main failure mode (-3.95 pp).
4. **Normalization artifact.** Part of the apparent feature-noise robustness of graph ICL under the L1 protocol is an artifact of row-L1 input normalization; with L2, z-score, or PCA inputs the GNN baselines are much more noise-robust.
5. **Training-free correction and its boundary.** On 104 shifted cells, always-on LP fusion loses 0.45 pp and raises ECE by 0.025; temperature scaling restores about 70% of the calibration cost of a holdout (-0.0105 ECE versus the matched control) but cannot recover accuracy; PPR context selection loses 2.17 pp. The pre-registered regime-aware fusion F2R gains +1.42 pp on the budget grid but raises ECE. The cross-validated variant F2R-CV gains +10.06 pp over Ephris on the six triggered cells (95% CI [+6.72, +13.82], 17 wins and 1 loss, p = 2.3e-5) without raising ECE (0.0951 to 0.0905), and is positive in every triggered cell; a temperature fitted on out-of-fold fusion does not transfer to the deployed full-context fusion (+0.0256 ECE).

## License

MIT License. See `LICENSE`.

## Contact

Fengrui Dong, Shandong Agricultural University, 2787840694@qq.com, ORCID 0009-0003-2466-3765.
