# E20: old finite-context reference vs signed boundary on the independent grid (E17)

cells: 360, observed negative: 61

| predictor | predicted negative | sign acc | sign acc, |gain| >= 2 pp |
|---|---|---|---|
| old reference (Prop 3) | 12 | 298/360 | 228/247 |
| signed boundary (Prop 5) | 52 | 312/360 | 237/247 |

Old reference MAE 5.81 pp, bias -1.09 pp on E17.

## Harmful-cell detection (observed gain < 0)

| predictor | TP | FN | FP | TN | recall of harmful cells (%) | specificity (%) | balanced acc (%) | MCC |
|---|---|---|---|---|---|---|---|---|
| old reference | 6 | 55 | 6 | 292 | 9.8 | 98.0 | 53.9 | 0.163 |
| signed boundary | 33 | 28 | 19 | 279 | 54.1 | 93.6 | 73.9 | 0.509 |

## Wilson 95% CI for sign accuracy (%)

- e17_signed: 82.8 to 89.8
- e17_signed_big: 92.7 to 97.8
- e17_old: 78.5 to 86.3
- e11_signed: 81.1 to 90.6
- e11_signed_big: 89.5 to 97.4
