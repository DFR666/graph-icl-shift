# E23: plug-in fusion on Coauthor-CS (18,333 nodes, 6,805 features, 15 classes)

cells: 6 (k in 3/5 x seeds 42/0/1), out-of-fold context n_oof in [45, 75]

| arm | mean accuracy (%) | mean macro-F1 (%) | mean ECE |
|---|---|---|---|
| Ephris | 84.31 | 81.74 | 0.1941 |
| grid (trigger-free) | 84.47 | 81.8 | 0.2408 |
| plug-in | 84.51 | 82.0 | 0.2077 |
| mixture NLL | 68.91 | 65.72 | 0.2172 |

plug-in - Ephris: 0.2 pp (95% CI [0.0, 0.57], 3 wins / 0 losses, p = 0.25)
grid - Ephris: 0.15 pp (95% CI [-0.45, 0.74], 2 wins / 1 losses, p = 1.0)

lambda_hat*: [0.216, -0.07, 0.014, -0.152, 0.038, -0.188]; above 1 in 0 of 6 cells; plug-in decision in 3 of 6; Spearman(lambda_cv, lambda_hat*) = 0.679

| cell | n_oof | lambda_hat* | lambda_cv | Ephris | grid | plug-in | NLL |
|---|---|---|---|---|---|---|---|
| k3 seed 0 | 45 | 0.216 | 0.25 | 78.94 | 80.01 | 80.04 | 63.33 |
| k3 seed 1 | 45 | -0.0697 | 0.25 | 81.41 | 82.53 | 81.41 | 68.27 |
| k3 seed 42 | 45 | 0.0143 | 0.0 | 84.5 | 84.5 | 84.58 | 58.32 |
| k5 seed 0 | 75 | -0.1518 | 0.0 | 85.9 | 85.9 | 85.9 | 66.26 |
| k5 seed 1 | 75 | 0.0378 | 0.5 | 87.03 | 85.77 | 87.06 | 69.21 |
| k5 seed 42 | 75 | -0.1878 | 0.0 | 88.08 | 88.08 | 88.08 | 88.08 |
