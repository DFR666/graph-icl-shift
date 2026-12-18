## Table 14. Plug-in Brier-optimal fusion vs the grid rule (E12): accuracy (%), decisions, and weight agreement

| group | n cells | Ephris | grid (trigger-free) | plug-in | plug-in + guard | mixture NLL | decisions plug / guard / grid | Spearman(lambda_cv, lambda_hat*) |
|---|---|---|---|---|---|---|---|---|
| citation, design seeds 42/0/1 | 18 | 49.90 | 59.70 | 58.60 | 57.46 | 49.09 | 16 / 11 / 15 | 0.859 |
| citation, held-out seeds 2/3 | 12 | 48.88 | 55.27 | 56.69 | 55.39 | 46.41 | 12 / 8 / 10 | 0.864 |
| WebKB (trigger never fires) | 18 | 56.50 | 54.53 | 56.10 | 56.42 | 35.84 | 6 / 1 / 6 | 0.565 |
| all six graphs, all seeds | 48 | 52.12 | 56.65 | 57.19 | 56.55 | 43.45 | 34 / 20 / 31 | 0.865 |

Note: grid = F2R-CV weight selection applied to every cell without the hand-set trigger; plug-in = lambda_hat* > 0 with lambda = clip(lambda_hat*, 0, 1); guard = plug-in with the out-of-fold accuracy guard of Section 3.5; mixture NLL = convex log-loss minimiser. Paired differences against Ephris on the citation design seeds: plug-in +8.70 pp (95% CI [+5.23, +12.72], 16/0, p = 4.4 x 10^-4), grid +9.80 pp ([+6.29, +13.68], 15/0, p = 6.6 x 10^-4), plug-in - grid -1.10 pp (p = 0.036); on the held-out seeds: plug-in +7.82 pp ([+4.83, +10.94], 12/0, p = 4.9 x 10^-4), grid +6.39 pp ([+3.00, +9.64], 9/1, p = 0.0059), plug-in - grid +1.43 pp (p = 0.37); on WebKB: grid -1.97 pp ([−5.76, +0.06], p = 0.17), plug-in -0.40 pp ([−1.19, +0.07], p = 0.29). Mean ECE on the citation cells (design / held-out): Ephris 0.0961 / 0.0961, grid 0.0878 / 0.0832, plug-in 0.0825 / 0.0735. Source: `outputs/e12_plugin_fusion.json`, `outputs/e12_stats.json`.

## Table 15. Second backbone: GILT on the budget grid with the plug-in and grid rules (E13)

| dataset | level | GILT | GILT+LPplug | GILT+F2R-CV | LP | lambda_hat* | lambda_cv | decisions |
|---|---|---|---|---|---|---|---|---|
| cora | k3 | 65.7 | 64.4 | 68.0 | 59.4 | 0.70 | 0.40 | 5/5 |
| cora | k5 | 69.2 | 67.2 | 69.5 | 63.1 | 0.81 | 0.30 | 5/5 |
| citeseer | k3 | 49.2 | 49.2 | 47.4 | 35.8 | 0.08 | 0.25 | 3/5 |
| citeseer | k5 | 50.6 | 51.1 | 50.4 | 37.9 | 0.18 | 0.05 | 4/5 |
| pubmed | k3 | 56.6 | 61.0 | 61.4 | 61.6 | 0.46 | 0.50 | 4/5 |
| pubmed | k5 | 63.8 | 66.9 | 65.7 | 68.1 | 0.25 | 0.20 | 4/5 |

Note: mean over five seeds (seeds 42, 0, 1, 2, 3); lambda_hat* is the mean closed-form Brier weight and lambda_cv the mean grid weight selected by F2R-CV; decisions = seeds with lambda_hat* > 0. Source: `outputs/e13_gilt_budget.json`.
