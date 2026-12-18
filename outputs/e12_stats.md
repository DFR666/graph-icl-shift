# E12: plug-in Brier-optimal fusion vs the grid rule

## Citation graphs, design seeds 42/0/1

| cell | seed | Ephris | F2R-CV | LPplug | LPplugNLL | lam_cv | lam_brier | decision | guard |
|---|---|---|---|---|---|---|---|---|---|
| citeseer k3 | 0 | 36.7 | 42.2 | 37.2 | 31.5 | 0.25 | 0.03 | 1 | 0 |
| citeseer k3 | 1 | 44.6 | 44.6 | 44.6 | 44.6 | 0.00 | -0.06 | 0 | 0 |
| citeseer k3 | 42 | 42.9 | 49.1 | 48.3 | 37.6 | 0.25 | 0.19 | 1 | 1 |
| citeseer k5 | 0 | 43.4 | 47.3 | 44.3 | 34.3 | 0.25 | 0.04 | 1 | 0 |
| citeseer k5 | 1 | 47.7 | 53.0 | 51.1 | 43.1 | 0.25 | 0.16 | 1 | 1 |
| citeseer k5 | 42 | 49.7 | 49.7 | 53.5 | 41.9 | 0.00 | 0.25 | 1 | 0 |
| cora k3 | 0 | 30.8 | 61.7 | 60.8 | 30.8 | 0.75 | 0.63 | 1 | 1 |
| cora k3 | 1 | 53.4 | 67.1 | 63.8 | 53.4 | 0.50 | 0.99 | 1 | 1 |
| cora k3 | 42 | 39.3 | 63.4 | 62.3 | 39.3 | 0.75 | 0.55 | 1 | 1 |
| cora k5 | 0 | 59.0 | 66.4 | 62.7 | 59.0 | 0.75 | 1.08 | 1 | 1 |
| cora k5 | 1 | 58.1 | 68.2 | 66.7 | 58.1 | 0.75 | 0.85 | 1 | 1 |
| cora k5 | 42 | 53.8 | 67.5 | 66.1 | 53.8 | 0.75 | 0.98 | 1 | 1 |
| pubmed k3 | 0 | 54.6 | 65.3 | 68.3 | 54.6 | 0.50 | 0.60 | 1 | 0 |
| pubmed k3 | 1 | 53.0 | 57.8 | 54.6 | 51.0 | 0.50 | 0.21 | 1 | 0 |
| pubmed k3 | 42 | 52.9 | 69.2 | 69.2 | 52.9 | 1.00 | 1.17 | 1 | 1 |
| pubmed k5 | 0 | 59.1 | 69.2 | 68.3 | 70.7 | 0.50 | 0.47 | 1 | 1 |
| pubmed k5 | 1 | 58.8 | 58.8 | 58.8 | 66.7 | 0.00 | -0.01 | 0 | 0 |
| pubmed k5 | 42 | 60.5 | 74.3 | 74.3 | 60.5 | 0.75 | 0.76 | 1 | 1 |

Means: Ephris 49.90, Ephris+F2R-CV 59.70, Ephris+LPplug 58.60, Ephris+LPplugNLL 49.09
- LPplug - Ephris: {'n': 18, 'mean_pp': 8.7, 'ci95': [5.23, 12.72], 'wins': 16, 'losses': 0, 'p': 0.000438}
- F2R-CV - Ephris: {'n': 18, 'mean_pp': 9.8, 'ci95': [6.29, 13.68], 'wins': 15, 'losses': 0, 'p': 0.000655}
- LPplug - F2R-CV: {'n': 18, 'mean_pp': -1.1, 'ci95': [-2.06, -0.1], 'wins': 2, 'losses': 13, 'p': 0.0356}
- LPplugNLL - Ephris: {'n': 18, 'mean_pp': -0.81, 'ci95': [-2.92, 1.47], 'wins': 2, 'losses': 6, 'p': 0.575}
- Spearman(lam_cv, lam_brier) = 0.859 (all 18 cells); 0.816 on 16 cells with lam_brier > 0
- rule plug: mean 58.60, decisions 16/18, vs Ephris {'n': 18, 'mean_pp': 8.7, 'ci95': [5.14, 12.79], 'wins': 16, 'losses': 0, 'p': 0.000438}
- rule plug_guard: mean 57.46, decisions 11/18, vs Ephris {'n': 18, 'mean_pp': 7.56, 'ci95': [3.88, 11.9], 'wins': 11, 'losses': 0, 'p': 0.00335}
- rule grid: mean 59.70, decisions 15/18, vs Ephris {'n': 18, 'mean_pp': 9.8, 'ci95': [6.4, 13.84], 'wins': 15, 'losses': 0, 'p': 0.000655}
- rule grid_guard: mean 59.44, decisions 14/18, vs Ephris {'n': 18, 'mean_pp': 9.54, 'ci95': [5.99, 13.57], 'wins': 14, 'losses': 0, 'p': 0.000982}
- ECE: {'Ephris': 0.0961, 'Ephris+F2R-CV': 0.0878, 'Ephris+LPplug': 0.0825, 'Ephris+LPplugNLL': 0.1146}

## Citation graphs, independent seeds 2/3

| cell | seed | Ephris | F2R-CV | LPplug | LPplugNLL | lam_cv | lam_brier | decision | guard |
|---|---|---|---|---|---|---|---|---|---|
| citeseer k3 | 2 | 40.4 | 35.8 | 44.6 | 35.8 | 1.00 | 0.74 | 1 | 1 |
| citeseer k3 | 3 | 41.1 | 41.1 | 43.8 | 31.1 | 0.00 | 0.18 | 1 | 0 |
| citeseer k5 | 2 | 45.6 | 45.7 | 45.7 | 34.1 | 0.50 | 0.51 | 1 | 1 |
| citeseer k5 | 3 | 47.7 | 47.7 | 48.8 | 36.2 | 0.00 | 0.13 | 1 | 0 |
| cora k3 | 2 | 47.5 | 61.5 | 59.6 | 47.5 | 0.75 | 0.96 | 1 | 1 |
| cora k3 | 3 | 41.5 | 52.2 | 61.0 | 41.5 | 0.25 | 0.68 | 1 | 1 |
| cora k5 | 2 | 56.0 | 69.4 | 65.9 | 56.0 | 0.75 | 1.07 | 1 | 1 |
| cora k5 | 3 | 53.7 | 64.2 | 63.8 | 53.7 | 0.50 | 0.69 | 1 | 1 |
| pubmed k3 | 2 | 46.6 | 52.9 | 54.2 | 46.6 | 0.50 | 0.57 | 1 | 0 |
| pubmed k3 | 3 | 54.9 | 60.0 | 59.2 | 62.9 | 0.25 | 0.22 | 1 | 0 |
| pubmed k5 | 2 | 56.2 | 65.4 | 64.8 | 56.2 | 0.75 | 0.84 | 1 | 1 |
| pubmed k5 | 3 | 55.3 | 67.4 | 69.0 | 55.3 | 0.50 | 0.58 | 1 | 1 |

Means: Ephris 48.88, Ephris+F2R-CV 55.27, Ephris+LPplug 56.69, Ephris+LPplugNLL 46.41
- LPplug - Ephris: {'n': 12, 'mean_pp': 7.82, 'ci95': [4.83, 10.94], 'wins': 12, 'losses': 0, 'p': 0.000488}
- F2R-CV - Ephris: {'n': 12, 'mean_pp': 6.39, 'ci95': [3.0, 9.64], 'wins': 9, 'losses': 1, 'p': 0.00586}
- LPplug - F2R-CV: {'n': 12, 'mean_pp': 1.43, 'ci95': [-0.49, 3.67], 'wins': 6, 'losses': 5, 'p': 0.365}
- LPplugNLL - Ephris: {'n': 12, 'mean_pp': -2.47, 'ci95': [-5.73, 0.64], 'wins': 1, 'losses': 4, 'p': 0.188}
- Spearman(lam_cv, lam_brier) = 0.864 (all 12 cells); 0.864 on 12 cells with lam_brier > 0
- rule plug: mean 56.69, decisions 12/12, vs Ephris {'n': 12, 'mean_pp': 7.82, 'ci95': [4.8, 10.97], 'wins': 12, 'losses': 0, 'p': 0.000488}
- rule plug_guard: mean 55.39, decisions 8/12, vs Ephris {'n': 12, 'mean_pp': 6.51, 'ci95': [3.0, 10.21], 'wins': 8, 'losses': 0, 'p': 0.00781}
- rule grid: mean 55.27, decisions 10/12, vs Ephris {'n': 12, 'mean_pp': 6.39, 'ci95': [2.9, 9.63], 'wins': 9, 'losses': 1, 'p': 0.00586}
- rule grid_guard: mean 54.32, decisions 8/12, vs Ephris {'n': 12, 'mean_pp': 5.44, 'ci95': [1.81, 9.05], 'wins': 7, 'losses': 1, 'p': 0.0234}
- ECE: {'Ephris': 0.0961, 'Ephris+F2R-CV': 0.0832, 'Ephris+LPplug': 0.0735, 'Ephris+LPplugNLL': 0.1523}

## WebKB graphs, seeds 42/0/1 (old grid trigger never fires)

| cell | seed | Ephris | F2R-CV | LPplug | LPplugNLL | lam_cv | lam_brier | decision | guard |
|---|---|---|---|---|---|---|---|---|---|
| cornell k3 | 0 | 47.6 | 47.6 | 47.6 | 47.6 | 0.00 | -0.36 | 0 | 0 |
| cornell k3 | 1 | 42.3 | 42.3 | 42.3 | 42.3 | 0.00 | -0.32 | 0 | 0 |
| cornell k3 | 42 | 35.7 | 36.3 | 35.7 | 25.0 | 0.25 | 0.48 | 1 | 0 |
| cornell k5 | 0 | 51.9 | 50.6 | 50.6 | 23.4 | 0.25 | 0.27 | 1 | 1 |
| cornell k5 | 1 | 58.9 | 58.9 | 58.9 | 30.4 | 0.00 | 0.03 | 1 | 0 |
| cornell k5 | 42 | 51.9 | 51.9 | 51.9 | 51.9 | 0.00 | -0.11 | 0 | 0 |
| texas k3 | 0 | 64.1 | 30.6 | 57.6 | 17.6 | 0.75 | 0.42 | 1 | 0 |
| texas k3 | 1 | 43.5 | 44.1 | 44.1 | 15.3 | 0.25 | 0.07 | 1 | 0 |
| texas k3 | 42 | 41.8 | 41.2 | 41.8 | 41.8 | 0.25 | -0.45 | 0 | 0 |
| texas k5 | 0 | 79.6 | 78.4 | 79.6 | 21.0 | 0.25 | 0.05 | 1 | 0 |
| texas k5 | 1 | 64.8 | 64.8 | 64.8 | 16.7 | 0.00 | -0.18 | 0 | 0 |
| texas k5 | 42 | 63.0 | 63.0 | 63.0 | 42.0 | 0.00 | -0.14 | 0 | 0 |
| wisconsin k3 | 0 | 71.6 | 71.6 | 71.6 | 71.6 | 0.00 | -0.23 | 0 | 0 |
| wisconsin k3 | 1 | 72.0 | 72.0 | 72.0 | 72.0 | 0.00 | -0.34 | 0 | 0 |
| wisconsin k3 | 42 | 42.8 | 42.8 | 42.8 | 28.4 | 0.00 | -0.11 | 0 | 0 |
| wisconsin k5 | 0 | 68.6 | 68.6 | 68.6 | 24.8 | 0.00 | -0.09 | 0 | 0 |
| wisconsin k5 | 1 | 63.3 | 63.3 | 63.3 | 19.9 | 0.00 | -0.22 | 0 | 0 |
| wisconsin k5 | 42 | 53.5 | 53.5 | 53.5 | 53.5 | 0.00 | -0.23 | 0 | 0 |

Means: Ephris 56.50, Ephris+F2R-CV 54.53, Ephris+LPplug 56.10, Ephris+LPplugNLL 35.84
- LPplug - Ephris: {'n': 18, 'mean_pp': -0.4, 'ci95': [-1.19, 0.07], 'wins': 1, 'losses': 2, 'p': 0.285}
- F2R-CV - Ephris: {'n': 18, 'mean_pp': -1.97, 'ci95': [-5.76, 0.06], 'wins': 2, 'losses': 4, 'p': 0.173}
- LPplug - F2R-CV: {'n': 18, 'mean_pp': 1.57, 'ci95': [-0.03, 4.65], 'wins': 3, 'losses': 1, 'p': 0.273}
- LPplugNLL - Ephris: {'n': 18, 'mean_pp': -20.65, 'ci95': [-30.1, -11.72], 'wins': 0, 'losses': 11, 'p': 0.00335}
- Spearman(lam_cv, lam_brier) = 0.565 (all 18 cells); 0.676 on 6 cells with lam_brier > 0
- rule plug: mean 56.10, decisions 6/18, vs Ephris {'n': 18, 'mean_pp': -0.4, 'ci95': [-1.15, 0.07], 'wins': 1, 'losses': 2, 'p': 0.285}
- rule plug_guard: mean 56.42, decisions 1/18, vs Ephris {'n': 18, 'mean_pp': -0.07, 'ci95': [-0.21, 0.0], 'wins': 0, 'losses': 1, 'p': 0.317}
- rule grid: mean 54.53, decisions 6/18, vs Ephris {'n': 18, 'mean_pp': -1.97, 'ci95': [-5.76, 0.06], 'wins': 2, 'losses': 4, 'p': 0.173}
- rule grid_guard: mean 56.36, decisions 4/18, vs Ephris {'n': 18, 'mean_pp': -0.14, 'ci95': [-0.35, 0.03], 'wins': 1, 'losses': 3, 'p': 0.273}
- ECE: {'Ephris': 0.1561, 'Ephris+F2R-CV': 0.1529, 'Ephris+LPplug': 0.1566, 'Ephris+LPplugNLL': 0.2029}

## Per dataset-level means (all seeds)

| dataset | level | n seeds | lam_brier | lam_cv | decisions | guard | Ephris | F2R-CV | LPplug | plug+guard |
|---|---|---|---|---|---|---|---|---|---|---|
| cora | k3 | 5 | 0.76 | 0.60 | 5/5 | 5/5 | 42.5 | 61.2 | 61.5 | 61.5 |
| cora | k5 | 5 | 0.93 | 0.70 | 5/5 | 5/5 | 56.1 | 67.1 | 65.0 | 65.0 |
| citeseer | k3 | 5 | 0.22 | 0.30 | 4/5 | 2/5 | 41.1 | 42.6 | 43.7 | 43.1 |
| citeseer | k5 | 5 | 0.22 | 0.20 | 5/5 | 2/5 | 46.8 | 48.7 | 48.7 | 47.5 |
| pubmed | k3 | 5 | 0.55 | 0.55 | 5/5 | 1/5 | 52.4 | 61.0 | 61.1 | 55.7 |
| pubmed | k5 | 5 | 0.53 | 0.50 | 4/5 | 4/5 | 58.0 | 67.0 | 67.0 | 67.0 |
| cornell | k3 | 3 | -0.07 | 0.08 | 1/3 | 0/3 | 41.9 | 42.1 | 41.9 | 41.9 |
| cornell | k5 | 3 | 0.06 | 0.08 | 2/3 | 1/3 | 54.2 | 53.8 | 53.8 | 53.8 |
| texas | k3 | 3 | 0.01 | 0.42 | 2/3 | 0/3 | 49.8 | 38.6 | 47.8 | 49.8 |
| texas | k5 | 3 | -0.09 | 0.08 | 1/3 | 0/3 | 69.1 | 68.7 | 69.1 | 69.1 |
| wisconsin | k3 | 3 | -0.23 | 0.00 | 0/3 | 0/3 | 62.1 | 62.1 | 62.1 | 62.1 |
| wisconsin | k5 | 3 | -0.18 | 0.00 | 0/3 | 0/3 | 61.8 | 61.8 | 61.8 | 61.8 |

