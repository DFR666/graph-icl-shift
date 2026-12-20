# E24: signed boundary on real graphs

Gain = accuracy(Ephris) - accuracy(Ephris-noEdge), mean over seeds (pp). alpha = (C h - 1)/(C - 1); k* = 3.75 - 3.25 alpha; boundary predicts negative iff k <= k*.

Sign agreement: 19/24 (79.2%), Wilson 95% CI [59.5, 90.8]. Predicted negative 9, observed negative 6. Recall 83.3%, balanced accuracy 80.6%, MCC 0.547.

| dataset | C | h | alpha | k* | k | seeds | pred | gain (pp) | sd | neg seeds | Ephris | noEdge | LP | agree |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| citeseer | 6 | 0.74 | +0.683 | 1.53 | 1 | 5 | neg | -0.69 | 2.292 | 0.60 | 25.0 | 25.6 | 26.8 | Y |
| citeseer | 6 | 0.74 | +0.683 | 1.53 | 3 | 5 | pos | +5.86 | 1.987 | 0.00 | 41.2 | 35.3 | 35.8 | Y |
| citeseer | 6 | 0.74 | +0.683 | 1.53 | 5 | 5 | pos | +7.54 | 2.029 | 0.00 | 46.9 | 39.4 | 37.9 | Y |
| cora | 7 | 0.81 | +0.778 | 1.22 | 1 | 5 | neg | +0.46 | 2.173 | 0.40 | 20.6 | 20.2 | 40.9 | N |
| cora | 7 | 0.81 | +0.778 | 1.22 | 3 | 5 | pos | +8.09 | 5.138 | 0.00 | 42.4 | 34.3 | 59.4 | Y |
| cora | 7 | 0.81 | +0.778 | 1.22 | 5 | 5 | pos | +15.76 | 2.668 | 0.00 | 56.2 | 40.5 | 63.1 | Y |
| cornell | 5 | 0.12 | -0.096 | 4.06 | 1 | 3 | neg | +0.94 | 8.186 | 0.67 | 43.3 | 42.3 | 22.5 | N |
| cornell | 5 | 0.12 | -0.096 | 4.06 | 3 | 3 | neg | -0.40 | 1.913 | 0.67 | 41.9 | 42.3 | 21.4 | Y |
| cornell | 5 | 0.12 | -0.096 | 4.06 | 5 | 3 | pos | +1.27 | 1.096 | 0.00 | 54.2 | 53.0 | 28.9 | Y |
| cornell | 5 | 0.12 | -0.096 | 4.06 | 10 | 3 | pos | +2.51 | 3.709 | 0.00 | 67.7 | 65.2 | 22.1 | Y |
| cornell | 5 | 0.12 | -0.096 | 4.06 | 20 | 3 | pos | +6.52 | 1.883 | 0.00 | 82.2 | 75.7 | 11.6 | Y |
| pubmed | 3 | 0.80 | +0.703 | 1.47 | 1 | 5 | neg | +0.51 | 1.32 | 0.20 | 42.1 | 41.6 | 45.3 | N |
| pubmed | 3 | 0.80 | +0.703 | 1.47 | 3 | 5 | pos | +0.01 | 1.994 | 0.80 | 52.4 | 52.4 | 61.6 | Y |
| pubmed | 3 | 0.80 | +0.703 | 1.47 | 5 | 5 | pos | -1.25 | 1.906 | 0.60 | 58.1 | 59.3 | 68.1 | N |
| texas | 5 | 0.06 | -0.174 | 4.32 | 1 | 3 | neg | -0.75 | 1.806 | 0.33 | 32.0 | 32.8 | 11.8 | Y |
| texas | 5 | 0.06 | -0.174 | 4.32 | 3 | 3 | neg | +2.75 | 1.891 | 0.00 | 49.8 | 47.1 | 25.7 | N |
| texas | 5 | 0.06 | -0.174 | 4.32 | 5 | 3 | pos | +9.26 | 9.093 | 0.33 | 68.7 | 59.5 | 26.5 | Y |
| texas | 5 | 0.06 | -0.174 | 4.32 | 10 | 3 | pos | +2.58 | 6.543 | 0.33 | 69.0 | 66.4 | 15.0 | Y |
| texas | 5 | 0.06 | -0.174 | 4.32 | 20 | 3 | pos | +7.62 | 3.434 | 0.00 | 83.5 | 75.9 | 27.3 | Y |
| wisconsin | 5 | 0.18 | -0.028 | 3.84 | 1 | 3 | neg | -1.90 | 8.76 | 0.33 | 45.0 | 46.9 | 16.9 | Y |
| wisconsin | 5 | 0.18 | -0.028 | 3.84 | 3 | 3 | neg | -0.56 | 3.845 | 0.67 | 62.1 | 62.7 | 23.3 | Y |
| wisconsin | 5 | 0.18 | -0.028 | 3.84 | 5 | 3 | pos | +0.44 | 2.902 | 0.33 | 61.4 | 60.9 | 21.1 | Y |
| wisconsin | 5 | 0.18 | -0.028 | 3.84 | 10 | 3 | pos | +0.49 | 5.513 | 0.67 | 71.8 | 71.3 | 25.4 | Y |
| wisconsin | 5 | 0.18 | -0.028 | 3.84 | 20 | 3 | pos | +2.88 | 3.772 | 0.33 | 85.6 | 82.7 | 23.7 | Y |
Contrast on alpha < 0: below boundary n = 6 mean +0.01 pp vs above n = 9 mean +3.73 pp (diff +3.72 pp, one-sided Mann-Whitney p = 0.0088).

## Regions

| region | n | mean gain (pp) | median | frac negative |
|---|---|---|---|---|
| alpha_neg_k_below_kstar | 6 | +0.01 | -0.48 | 0.67 |
| alpha_neg_k_above_kstar | 9 | +3.73 | +2.58 | 0.00 |
| alpha_pos_k_below_kstar | 3 | +0.09 | +0.46 | 0.33 |
| alpha_pos_k_above_kstar | 6 | +6.00 | +6.70 | 0.17 |

## By k

| k | n | mean gain (pp) | frac negative |
|---|---|---|---|
| 1 | 6 | -0.24 | 0.50 |
| 3 | 6 | +2.62 | 0.33 |
| 5 | 6 | +5.50 | 0.17 |
| 10 | 3 | +1.86 | 0.00 |
| 20 | 3 | +5.67 | 0.00 |

Spearman(h_feat, alpha) over cells: rho = 0.903, p = 0.0.

Gate: changes 9 of 24 cells; mean -0.01 pp/cell (total -0.35 pp, 5W/4L); oracle switch +5.55 pp.
Source: `outputs/e14_abstain.json` (k = 3, 5) and `outputs/e24_realgraph_boundary*.json` (k = 1, 10, 20); script `scripts/e24_realgraph_analyze.py`.
