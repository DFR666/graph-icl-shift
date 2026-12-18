# graph-icl-shift

Code, result files, and paper tables for the study:

> **When Does Graph In-Context Learning Pay Off? Structural Bias, Shift Robustness, and the Limits of Training-Free Fixes**
> Fengrui Dong, Shandong Agricultural University

The study analyzes a pretrained graph in-context learning (graph ICL) backbone, Ephris, with GILT as a second backbone, on five public node classification graphs. It covers (i) a controlled CSBM analysis of when graph structure helps, (ii) a stress test under six families of structural shift, (iii) a normalization control for feature noise, and (iv) training-free corrections (LP fusion, context temperature scaling, PPR context selection) evaluated against a matched holdout control.

## Repository layout

```
graph-icl-shift/
  scripts/                  experiment, analysis, and figure scripts
  outputs/                  raw result JSON files and summary markdown files
  outputs/figures/          paper figures (PDF and PNG)
  paper/DRAFT.md            manuscript draft
  paper/TABLES.md           all paper tables with source mapping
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
- Cornell, Texas, Wisconsin: `WebKB(root="data", name=...)`
- Reed98: `LINKXDataset(root="data", name="reed98")`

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

# E2a: CSBM, C=3, h x s x budget x 3 seeds x 8 methods
PY_GPU scripts/e2_synthetic.py
# E2b: CSBM budget sweep
PY_GPU scripts/e2b_budget.py
# E2c: class-count sweep (C=2 and C=5)
PY_GPU scripts/e2_synthetic.py --classes 2 --out outputs/e2c_c2.json
PY_GPU scripts/e2_synthetic.py --classes 5 --out outputs/e2c_c5.json

# E3: structural shift stress test, 5 graphs x 20 configs x 3 seeds x 6 methods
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

# E5: paired statistics and figures
PY_ANA scripts/e5_stats.py
PY_ANA scripts/e5_figures.py
```

Notes:

- `e3_shift.py` accepts `--shifts all` (default) or a subset; `--datasets` and `--seeds` restrict the run.
- `e3_shift.py` and `e4_fixes.py` expect the PyG datasets under `./data`; the CSBM scripts generate synthetic graphs in memory.
- `e5_stats.py` and `e5_figures.py` read the JSON files in `outputs/` and require only numpy, scipy, and matplotlib.

## Result files and paper mapping

| Paper item | File |
| --- | --- |
| Table 1, 2, A1, A2 | `outputs/e1_baselines.json`, `outputs/e1b_gilt.json`, `outputs/e1_summary.md`, `outputs/e1b_summary.md`, `outputs/e5_stats.json` |
| Table 3 | `outputs/e2_synthetic.json`, `outputs/e2b_budget.json`, `outputs/e2c_c2.json`, `outputs/e2c_c5.json`, `outputs/e2_summary.md` |
| Table 4, 5, 6, B1, B2 | `outputs/e3_shift.json`, `outputs/e3_gilt.json`, `outputs/e3_summary.md`, `outputs/e5_stats.json` |
| Table 7, Fig. 5 | `outputs/e3c_noise_control.json`, `outputs/e3_summary.md`, `outputs/figures/fig5_e3c_noise_control.pdf` |
| Table 8, 9, Fig. 6 | `outputs/e4_fixes.json`, `outputs/e4_f1.json`, `outputs/e4_summary.md`, `outputs/e5_stats.json`, `outputs/figures/fig6_e4_fixes.pdf` |
| Fig. 1 | `outputs/figures/fig1_e1_baselines.pdf` |
| Fig. 2 | `outputs/figures/fig2_e2_mechanism.pdf` |
| Fig. 3 | `outputs/figures/fig3_e3_homophily_sweep.pdf` |
| Fig. 4 | `outputs/figures/fig4_e3_robustness.pdf` |
| Table source map | `paper/TABLES.md` |

Every JSON record stores the dataset, shift family, level, seed, method, context and query sizes, accuracy, macro-F1, AUROC when defined, ECE, and runtime.

## Protocol summary

- **Metrics**: accuracy, macro-F1, ECE with 15 equal-width confidence bins. OOD gap is clean accuracy minus shifted accuracy in percentage points; ECE gap is shifted ECE minus clean ECE.
- **Seeds**: 42, 0, 1, 2, 3 for E1/E1b; 42, 0, 1 for E2/E3; 42, 0 for E3c/E4.
- **Paired statistics**: pairing by (dataset, configuration, seed); 10,000 bootstrap resamples for 95% confidence intervals; two-sided Wilcoxon signed-rank tests; bootstrap generator seeded at 2026.
- **Shift operators** (`scripts/shifts.py`): degree-preserving double-edge swaps toward target homophily, Gaussian feature noise at target SNR, long-tailed query prior (rho = 0.5), 20:1 context class imbalance with disjoint query set, degree strata (top/bottom 25%), and label budgets k = 1, 3, 5, 10, 20.
- **Fixes** (`scripts/e4_fixes.py`, `scripts/e4_f1.py`): F1 PPR context selection (alpha = 0.9); F2 context-CV lambda fusion with label propagation over lambda in {0, 0.25, 0.5, 0.75, 1}; F3 temperature scaling over an 80-point log grid from 0.05 to 10; F3a holds out 10% when context size is at least 200; Ephris-75 is the matched control on the same 75% fit context.

## Main findings

1. The structure gain of graph ICL is non-monotone in homophily and vanishes near h = 1/C, where the neighbor-mean discriminant (C h - 1)/(C - 1) is zero. On rewired real graphs, the structure gain tracks the discriminant magnitude (dataset-demeaned Pearson 0.749, Spearman 0.830; within-dataset Spearman 0.63 to 1.00).
2. Under distribution shift, Ephris is the best method in 45 of 48 graph-configuration cells, with mean OOD gap +1.44 pp and lower ECE than every baseline. Failures concentrate at k <= 3 on Cora and under 20:1 context imbalance on Reed98; calibration degrades for high-degree queries and k = 1.
3. Part of the apparent feature-noise robustness of graph ICL under the L1 protocol is an artifact of row-L1 normalization; with L2, z-score, or PCA inputs the GNN baselines are much more noise-robust.
4. Training-free fixes have narrow boundaries: LP fusion recovers +18.0 and +4.9 pp at Cora k = 3 and k = 5 but loses 0.45 pp on average and increases ECE by 0.025; temperature scaling only restores the calibration cost of held-out context (-0.0105 ECE versus the matched control); PPR context selection loses 2.17 pp on average.

## License

MIT License. See `LICENSE`.

## Contact

Fengrui Dong, Shandong Agricultural University, 2787840694@qq.com, ORCID 0009-0003-2466-3765.
