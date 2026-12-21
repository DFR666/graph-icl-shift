**Background.** Graph in-context learning (graph ICL) predicts node labels from a few labeled context nodes without parameter updates, yet when graph structure helps or hurts is unresolved.

**Methods.** We analyze a finite-context CSBM, derive a semi-empirical signed boundary for a prior-locked positive propagator, and turn it into a Brier-optimal fusion rule whose out-of-fold weight abstains by sign.

**Results.** On an independent synthetic grid the boundary predicts the sign of the structure gain in 86.7% of cells against 83.1% for always predicting a gain (harmful-cell MCC 0.509), and in 19 of 24 cells on six real graphs against 75.0%. The fusion rule gains +8.70 pp on design seeds and +7.82 pp on held-out seeds, and abstains on 12 of 18 WebKB cells.

**Conclusions.** An L2 rerun of the full shift suite shows that the L1 protocol accounts for most of graph ICL's margin over tuned GNNs: the paired advantage falls from +1.79 to -0.78 pp, so the honest claim is parity with a clear edge only on context imbalance and degree shift.
