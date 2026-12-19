# E16: signed finite-context law (CSBM grid, 200 cells)

## Harm table

| region | n | mean gain (pp) | negative | predicted negative | sign agree |
|---|---|---|---|---|---|
| alpha_neg_low | 36 | -2.95 | 0.611 | 0 | 14 |
| alpha_neg_high | 24 | 3.97 | 0.042 | 0 | 23 |
| alpha_pos_low | 78 | 9.84 | 0.308 | 0 | 54 |
| alpha_pos_high | 52 | 17.24 | 0.0 | 0 | 52 |

## Linear sign boundary k* = k0 - slope * alpha

- best fit: k0 = 3.75, slope = 3.25
- sign accuracy: 173/200; on |gain| >= 2 pp: 125/132
- by s: {'0.5': {'n': 100, 'acc': 81}, '1.0': {'n': 100, 'acc': 92}}
- by C: {'2': {'n': 50, 'acc': 42}, '3': {'n': 50, 'acc': 44}, '5': {'n': 50, 'acc': 40}, '7': {'n': 50, 'acc': 47}}

### Transfer

| fit on | train acc | test acc | k0 | slope |
|---|---|---|---|---|
| fit_s05_test_s10 | 85/100 | 84/100 | 2.5 | 1.25 |
| fit_s10_test_s05 | 92/100 | 81/100 | 3.75 | 3.25 |
| fit_C23_test_C57 | 86/100 | 83/100 | 2.5 | 1.25 |
| fit_C57_test_C23 | 89/100 | 82/100 | 4.0 | 5.0 |

## Effective weight inversion

| region | k | n | mean b_hat | mean b* |
|---|---|---|---|---|
| alpha_neg | 1 | 12 | 0.71 | -1.68 |
| alpha_neg | 3 | 12 | 1.0 | -1.68 |
| alpha_neg | 5 | 12 | 0.79 | -1.68 |
| alpha_neg | 10 | 12 | 0.08 | -1.68 |
| alpha_neg | 20 | 12 | -0.17 | -1.68 |
| alpha_pos | 1 | 25 | -0.28 | 6.14 |
| alpha_pos | 3 | 21 | -0.36 | 6.36 |
| alpha_pos | 5 | 16 | 0.39 | 5.65 |
| alpha_pos | 10 | 7 | 0.42 | 3.45 |
| alpha_pos | 20 | 3 | 0.19 | 0.49 |
