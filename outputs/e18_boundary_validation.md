# E18: independent validation of the signed boundary (E17 grid)

cells: 360 (C in 2..7, k in 2/4/6/8/12/15, s in 0.5/1.0, h in 0.1..0.9, seeds 7/8)

## Fixed boundary from E11: k* = 3.75 - 3.25 alpha

- sign accuracy: 312/360
- |gain| >= 2 pp: 237/247

| group | sign acc |
|---|---|
| by_C=2 | 48/60 |
| by_C=3 | 53/60 |
| by_C=4 | 51/60 |
| by_C=5 | 52/60 |
| by_C=6 | 56/60 |
| by_C=7 | 52/60 |
| by_s=0.5 | 156/180 |
| by_s=1.0 | 156/180 |
| by_k=2 | 42/60 |
| by_k=4 | 52/60 |
| by_k=6 | 49/60 |
| by_k=8 | 54/60 |
| by_k=12 | 58/60 |
| by_k=15 | 57/60 |

## Refit on E17

k0 = 2.75, slope = 6.25, sign acc 314/360

## Harm table on E17

| region | n | mean gain (pp) | negative |
|---|---|---|---|
| alpha_neg_k_le_4 | 32 | -2.67 | 0.75 |
| alpha_neg_k_5_8 | 32 | 1.21 | 0.281 |
| alpha_neg_k_ge_12 | 32 | 3.44 | 0.062 |
| alpha_pos_k_le_4 | 84 | 11.3 | 0.179 |
| alpha_pos_k_5_8 | 84 | 18.58 | 0.048 |
| alpha_pos_k_ge_12 | 84 | 17.31 | 0.012 |
