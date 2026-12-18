"""Check the feature-homophily ratio h_feat = mean cos(edge) / mean cos(random pair).

This is a graph-observable quantity (no labels) used as the structural gate of F2R.
"""
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_baselines as e1  # noqa: E402
import shifts  # noqa: E402

RNG = np.random.default_rng(0)


def hfeat(x, ei, chunk=4096):
    x = x.detach().cpu().numpy().astype(np.float32)
    ei = ei.detach().cpu().numpy()
    m = ei[0] != ei[1]
    row, col = ei[0][m], ei[1][m]
    xn = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    ce = []
    for i in range(0, len(row), chunk):
        r, c = row[i:i + chunk], col[i:i + chunk]
        ce.append((xn[r] * xn[c]).sum(1))
    ce = np.concatenate(ce).mean()
    ri = RNG.integers(0, len(x), size=(len(row), 2))
    cr = []
    for i in range(0, len(row), chunk):
        r, c = ri[i:i + chunk, 0], ri[i:i + chunk, 1]
        cr.append((xn[r] * xn[c]).sum(1))
    cr = np.concatenate(cr).mean()
    return float(ce / max(cr, 1e-12)), float(ce), float(cr)


def main():
    for ds in ["cora", "citeseer", "pubmed", "coauthor-cs", "cornell", "texas", "wisconsin", "reed98"]:
        g = e1.load_graph(ds)
        r, ce, cr = hfeat(g["x"], g["edge_index"])
        print(ds, "ratio", round(r, 2), "cos_edge", round(ce, 3), "cos_rand", round(cr, 3), flush=True)
    g = e1.load_graph("cora")
    for t in [0.7, 0.5, 0.3, 0.2]:
        ei = shifts.rewire_to_homophily(g["edge_index"], g["y"], t, seed=42)
        r, _, _ = hfeat(g["x"], ei)
        print("cora rewired h", t, "ratio", round(r, 2), "actual_h", round(shifts.homophily(ei, g["y"]), 2), flush=True)
    for snr in [20, 10, 5, 2]:
        x = shifts.add_feature_noise(g["x"], snr, 42)
        r, _, _ = hfeat(x, g["edge_index"])
        print("cora noise snr", snr, "ratio", round(r, 2), flush=True)


if __name__ == "__main__":
    main()
