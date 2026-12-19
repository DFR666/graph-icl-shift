# E22: per-query adaptive fusion weight (R2) vs the global plug-in rule

## citation_design (18 cells)

| arm | mean accuracy (%) | mean ECE | dAcc vs Ephris (pp) | dAcc vs plug-in (pp) |
|---|---|---|---|---|
| Ephris | 49.88 | 0.0952 | - | - |
| global plug-in | 58.61 | 0.0816 | 8.73 | - |
| per-query ridge | 59.19 | 0.0785 | 9.31 | 0.58 |
| per-query bin | 59.92 | 0.0795 | 10.05 | 1.31 |
| per-query oracle | 72.75 | 0.1277 | 22.87 | 14.14 |

paired vs Ephris: global plug-in 8.73 pp (CI [5.27, 12.73], 16/0, p=0.000438); per-query ridge 9.31 pp (CI [6.37, 12.59], 18/0, p=7.63e-06); per-query bin 10.05 pp (CI [7.02, 13.61], 18/0, p=7.63e-06); per-query oracle 22.87 pp (CI [19.33, 26.64], 18/0, p=7.63e-06)

mean lambda: global 0.485, ridge 0.519, bin 0.521, oracle 0.547; OOF per-node lambda at 0: 0.399, at 1: 0.418

## citation_heldout (12 cells)

| arm | mean accuracy (%) | mean ECE | dAcc vs Ephris (pp) | dAcc vs plug-in (pp) |
|---|---|---|---|---|
| Ephris | 48.89 | 0.0976 | - | - |
| global plug-in | 56.69 | 0.0734 | 7.8 | - |
| per-query ridge | 56.08 | 0.0889 | 7.18 | -0.62 |
| per-query bin | 56.99 | 0.0774 | 8.1 | 0.3 |
| per-query oracle | 68.77 | 0.1066 | 19.88 | 12.07 |

paired vs Ephris: global plug-in 7.8 pp (CI [4.88, 10.95], 12/0, p=0.000488); per-query ridge 7.18 pp (CI [3.93, 10.45], 11/1, p=0.00146); per-query bin 8.1 pp (CI [5.12, 11.06], 11/1, p=0.000977); per-query oracle 19.88 pp (CI [15.48, 23.92], 12/0, p=0.000488)

mean lambda: global 0.591, ridge 0.498, bin 0.538, oracle 0.531; OOF per-node lambda at 0: 0.335, at 1: 0.49

## webkb (18 cells)

| arm | mean accuracy (%) | mean ECE | dAcc vs Ephris (pp) | dAcc vs plug-in (pp) |
|---|---|---|---|---|
| Ephris | 56.64 | 0.1555 | - | - |
| global plug-in | 56.21 | 0.1554 | -0.43 | - |
| per-query ridge | 51.02 | 0.1698 | -5.62 | -5.19 |
| per-query bin | 53.61 | 0.1609 | -3.03 | -2.6 |
| per-query oracle | 65.74 | 0.1951 | 9.1 | 9.53 |

paired vs Ephris: global plug-in -0.43 pp (CI [-1.16, 0.0], 0/3, p=0.109); per-query ridge -5.62 pp (CI [-11.25, -2.0], 1/14, p=0.000987); per-query bin -3.03 pp (CI [-5.83, -1.08], 2/16, p=0.00137); per-query oracle 9.1 pp (CI [6.93, 11.88], 18/0, p=7.63e-06)

mean lambda: global 0.074, ridge 0.341, bin 0.288, oracle 0.281; OOF per-node lambda at 0: 0.636, at 1: 0.203

## all (48 cells)

| arm | mean accuracy (%) | mean ECE | dAcc vs Ephris (pp) | dAcc vs plug-in (pp) |
|---|---|---|---|---|
| Ephris | 52.17 | 0.1184 | - | - |
| global plug-in | 57.23 | 0.1072 | 5.06 | - |
| per-query ridge | 55.35 | 0.1153 | 3.18 | -1.88 |
| per-query bin | 56.82 | 0.1095 | 4.65 | -0.41 |
| per-query oracle | 69.13 | 0.1477 | 16.96 | 11.9 |

paired vs Ephris: global plug-in 5.06 pp (CI [3.12, 7.2], 28/3, p=1.04e-05); per-query ridge 3.18 pp (CI [0.03, 6.02], 30/15, p=0.00486); per-query bin 4.65 pp (CI [2.21, 7.07], 31/17, p=0.000372); per-query oracle 16.96 pp (CI [14.32, 19.63], 48/0, p=7.11e-15)

mean lambda: global 0.357, ridge 0.447, bin 0.438, oracle 0.443; OOF per-node lambda at 0: 0.472, at 1: 0.355

