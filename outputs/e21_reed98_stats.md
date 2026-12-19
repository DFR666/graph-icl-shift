# E21: plug-in fusion on Reed98 (seventh graph; C = 2, h = 0.45, alpha = -0.10)

cells: 6 (k in 3/5 x seeds 42/0/1), out-of-fold context n_oof in [6, 10]

| arm | mean accuracy (%) | mean ECE |
|---|---|---|
| Ephris | 50.78 | 0.1563 |
| grid (trigger-free) | 50.56 | 0.1174 |
| plug-in | 50.41 | 0.1234 |
| mixture NLL | 52.43 | 0.1202 |

plug-in - Ephris: -0.37 pp (95% CI [-5.14, 4.24], 4 wins / 2 losses, p = 1.0)
grid - Ephris: -0.21 pp (95% CI [-5.01, 4.47], 4 wins / 2 losses, p = 1.0)

lambda_hat*: [1.804, 2.363, 0.03, 1.175, 2.994, 0.517]; above 1 in 4 of 6 cells; plug-in decision in 6 of 6; Spearman(lambda_cv, lambda_hat*) = 0.845

| cell | n_oof | lambda_hat* | lambda_cv | Ephris | grid | plug-in | NLL |
|---|---|---|---|---|---|---|---|
| k3 seed 0 | 6 | 1.8042 | 1.0 | 56.46 | 47.61 | 47.61 | 47.61 |
| k3 seed 1 | 6 | 2.363 | 1.0 | 47.26 | 55.88 | 55.88 | 55.88 |
| k3 seed 42 | 6 | 0.0301 | 0.25 | 50.29 | 51.11 | 50.52 | 57.51 |
| k5 seed 0 | 10 | 1.1745 | 1.0 | 52.16 | 44.91 | 44.91 | 52.16 |
| k5 seed 1 | 10 | 2.9944 | 1.0 | 49.12 | 52.05 | 52.05 | 52.05 |
| k5 seed 42 | 10 | 0.5174 | 0.5 | 49.36 | 51.81 | 51.46 | 49.36 |
