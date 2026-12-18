"""E3 analysis: does the E2 CSBM discriminant law hold on real graphs?

For every graph and every homophily target, compare the structure gain
Ephris - MLP with |C*h - 1| / (C - 1) (magnitude of the neighbour-mean class
discriminant; the sign flips below h = 1/C, and for binary graphs both sides
of h = 0.5 are informative). Writes outputs/e3_discriminant.json.
"""
import json
import os

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
DATASETS = ["cora", "cornell", "texas", "wisconsin", "reed98"]
LEVELS = ["h0.2", "h0.3", "h0.5", "h0.7"]


def main():
    rows = json.load(open(os.path.join(OUT, "e3_shift.json"), encoding="utf-8"))
    rows = [r for r in rows if "error" not in r]
    table = []
    for ds in DATASETS:
        mlp = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == "clean"
               and r["method"] == "MLP"]
        if not mlp:
            continue
        mlp_acc = float(np.mean(mlp))
        xs, ys = [], []
        for lv in LEVELS:
            sub = [r for r in rows if r["dataset"] == ds and r["shift"] == "homophily"
                   and r["level"] == lv and r["method"] == "Ephris"]
            if not sub:
                continue
            C = int(sub[0]["n_classes"])
            h = float(sub[0]["edge_homophily"])
            eph = float(np.mean([r["accuracy"] for r in sub]))
            disc = abs(C * h - 1.0) / (C - 1.0)
            gain = 100.0 * (eph - mlp_acc)
            table.append({"dataset": ds, "level": lv, "n_classes": C, "edge_homophily": round(h, 4),
                          "discriminant_abs": round(disc, 4), "ephris_acc": round(100 * eph, 2),
                          "mlp_acc": round(100 * mlp_acc, 2), "structure_gain_pp": round(gain, 2)})
            xs.append(disc)
            ys.append(gain)
        if len(xs) >= 3:
            rho, p = spearmanr(xs, ys)
            table_ds = {"dataset": ds, "within_spearman": round(float(rho), 3),
                        "within_p": round(float(p), 4)}
            print(table_ds)

    x = np.array([t["discriminant_abs"] for t in table])
    y = np.array([t["structure_gain_pp"] for t in table])
    xd, yd = [], []
    for ds in DATASETS:
        idx = [i for i, t in enumerate(table) if t["dataset"] == ds]
        if len(idx) >= 2:
            xd += list(x[idx] - x[idx].mean())
            yd += list(y[idx] - y[idx].mean())
    out = {
        "definition": "structure_gain_pp = 100*(Ephris - MLP) under homophily rewiring; "
                      "discriminant_abs = |C*h - 1|/(C - 1)",
        "table": table,
        "pooled_pearson": round(float(pearsonr(x, y)[0]), 3),
        "within_dataset_demeaned_pearson": round(float(pearsonr(xd, yd)[0]), 3),
        "within_dataset_demeaned_spearman": round(float(spearmanr(xd, yd)[0]), 3),
        "n_cells": len(table),
    }
    with open(os.path.join(OUT, "e3_discriminant.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("pooled pearson", out["pooled_pearson"], "within-demeaned pearson",
          out["within_dataset_demeaned_pearson"], "spearman",
          out["within_dataset_demeaned_spearman"])
    for t in table:
        print(t)


if __name__ == "__main__":
    main()
