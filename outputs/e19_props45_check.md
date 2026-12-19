# E19: numerical check of Propositions 4 and 5

cells (C, s, h, k, b): 480
accuracy simulation vs A_C(m_b(k)): MAE 2.77 pp, max 24.71 pp
sign agreement (simulated gain vs reference sign): 451/480
alpha < 0, b > 0: 90.6% of 160 cells have negative simulated gain

| k | MAE (pp) | sign agree |
|---|---|---|
| 1 | 5.16 | 104/120 |
| 3 | 2.56 | 114/120 |
| 5 | 1.94 | 116/120 |
| 10 | 1.42 | 117/120 |

Source: `outputs/e19_props45_check.json`.
