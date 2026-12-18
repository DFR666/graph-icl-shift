## Table 3. Finite-context law: reference prediction vs observed structure gain on the CSBM grid (E11)

| k | n | Spearman | MAE (pp) | bias (pp) |
|---|---|---|---|---|
| 1 | 40 | -0.054 | 10.87 | +10.49 |
| 3 | 40 | 0.403 | 9.57 | +4.62 |
| 5 | 40 | 0.536 | 6.08 | -0.37 |
| 10 | 40 | 0.956 | 3.98 | -3.61 |
| 20 | 40 | 0.978 | 3.31 | -3.26 |
| 1-5 (pooled) | 120 | 0.251 | 8.84 | +4.91 |
| 10-20 (pooled) | 80 | 0.966 | 3.64 | -3.43 |

Note: observed gain = accuracy(Ephris) - accuracy(Ephris-noEdge); prediction = Delta_ref(alpha, k) of Proposition 3 with no free parameter; bias = prediction - observation. Grid: C in {2, 3, 5, 7} x h in {0.1, 0.3, 0.5, 0.7, 0.9} x s in {0.5, 1.0} x 3 seeds. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`.

## Table 4. In-context efficiency gap EG = A_C(m_feat(k)) - acc(no-edge) (pp) by C and k (E11)

| k | C = 2 | C = 3 | C = 5 | C = 7 |
|---|---|---|---|---|
| 1 | 8.12 | 8.15 | 5.21 | 7.94 |
| 3 | 21.07 | 16.44 | 7.02 | 7.80 |
| 5 | 16.40 | 11.90 | 6.00 | 4.31 |
| 10 | 5.32 | 2.29 | 5.40 | 1.45 |
| 20 | 3.89 | 1.28 | 1.73 | 1.06 |

Note: mean over h in {0.1, 0.3, 0.5, 0.7, 0.9}, s in {0.5, 1.0}, and 3 seeds. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`.
