# Holm-Bonferroni adjusted p values

## clean_accuracy (m = 16)

| test | raw p | Holm p |
|---|---|---|
| high/GCN | 0 | 0 |
| high/GAT | 0 | 0 |
| high/SAGE | 2e-06 | 1.8e-05 |
| high/APPNP | 1e-06 | 1.1e-05 |
| high/MLP | 0 | 0 |
| high/GPRGNN | 1e-06 | 1.1e-05 |
| high/H2GCN | 0 | 0 |
| high/LP | 0 | 0 |
| low/GCN | 0.273 | 1 |
| low/GAT | 0.222 | 1 |
| low/SAGE | 0.544 | 1 |
| low/APPNP | 0.195 | 1 |
| low/MLP | 0.0619 | 0.433 |
| low/GPRGNN | 0.295 | 1 |
| low/H2GCN | 0.238 | 1 |
| low/LP | 0.00267 | 0.0213 |

Crossings of 0.05: 0

## clean_ece (m = 16)

| test | raw p | Holm p |
|---|---|---|
| high/GCN | 3e-06 | 3e-05 |
| high/GAT | 0 | 0 |
| high/SAGE | 0 | 0 |
| high/APPNP | 0 | 0 |
| high/MLP | 0 | 0 |
| high/GPRGNN | 0.000635 | 0.00508 |
| high/H2GCN | 0 | 0 |
| high/LP | 0 | 0 |
| low/GCN | 0.013 | 0.0781 |
| low/GAT | 0.00184 | 0.0129 |
| low/SAGE | 0.14 | 0.313 |
| low/APPNP | 0.0782 | 0.313 |
| low/MLP | 0.0902 | 0.313 |
| low/GPRGNN | 0.000443 | 0.00399 |
| low/H2GCN | 0.0144 | 0.0781 |
| low/LP | 0.207 | 0.313 |

Crossings of 0.05: 2 (low/GCN, low/H2GCN)

## shift_accuracy (m = 8)

| test | raw p | Holm p |
|---|---|---|
| vs_best | 3e-06 | 3e-06 |
| GCN | 0 | 0 |
| SAGE | 0 | 0 |
| APPNP | 0 | 0 |
| MLP | 0 | 0 |
| GPRGNN | 0 | 0 |
| H2GCN | 0 | 0 |
| LP | 0 | 0 |

Crossings of 0.05: 0

## l2_rerun_accuracy (m = 7)

| test | raw p | Holm p |
|---|---|---|
| L2-L1/SAGE | 0 | 0 |
| L2-L1/APPNP | 0.00425 | 0.0085 |
| L2-L1/GPRGNN | 0 | 0 |
| L2-L1/H2GCN | 0 | 0 |
| L2-L1/MLP | 0 | 0 |
| gap/L1 | 3e-06 | 9e-06 |
| gap/L2 | 0.268 | 0.268 |

Crossings of 0.05: 0

## l2_rerun_ece (m = 2)

| test | raw p | Holm p |
|---|---|---|
| gap/L1 | 0 | 0 |
| gap/L2 | 0.959 | 0.959 |

Crossings of 0.05: 0

## fusion_accuracy (m = 12)

| test | raw p | Holm p |
|---|---|---|
| Citation graphs | Ephris+F2R-CV - Ephris | 0.000655 | 0.00524 |
| Citation graphs | Ephris+LPplug - Ephris | 0.000438 | 0.00438 |
| Citation graphs | LPplug - F2R-CV | 0.0356 | 0.214 |
| Citation graphs | Ephris+F2R-CV - Ephris | 0.00586 | 0.041 |
| Citation graphs | Ephris+LPplug - Ephris | 0.000488 | 0.00439 |
| Citation graphs | LPplug - F2R-CV | 0.365 | 1 |
| WebKB graphs | Ephris+F2R-CV - Ephris | 0.173 | 0.865 |
| WebKB graphs | Ephris+LPplug - Ephris | 0.285 | 1 |
| WebKB graphs | LPplug - F2R-CV | 0.273 | 1 |
| All six graphs | Ephris+F2R-CV - Ephris | 0.000133 | 0.00146 |
| All six graphs | Ephris+LPplug - Ephris | 8.65e-06 | 0.000104 |
| All six graphs | LPplug - F2R-CV | 0.6 | 1 |

Crossings of 0.05: 1 (Citation graphs | LPplug - F2R-CV)

## f2r_accuracy (m = 4)

| test | raw p | Holm p |
|---|---|---|
| Ephris-75 | 0.00566 | 0.0227 |
| Ephris+F2 | 0.741 | 0.741 |
| Ephris+F2R | 0.231 | 0.693 |
| Ephris+F2R+T | 0.231 | 0.693 |

Crossings of 0.05: 0
