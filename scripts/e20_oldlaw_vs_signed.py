"""E20: old (v3) finite-context reference vs signed boundary on the independent grid.

The v3 reference (Proposition 3) predicts the graph-over-features gain from
A_C(m_graph(k)) - A_C(m_feat(k)) and, on the E11 grid, never predicts a negative
gain.  The signed boundary of Proposition 5 predicts a negative gain when
k <= k* = 3.75 - 3.25 alpha.  This script evaluates both predictors on the E17
independent grid (seeds 7/8, k in {2,4,6,8,12,15}, C in 2..7) with the same
sign metric, and reports Wilson 95% confidence intervals for the sign
accuracies of E11 and E17.
"""
import json
import math
import os

import numpy as np

import e11_theory as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
K0, SLOPE = 3.75, 3.25


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (centre - half), 1), round(100 * (centre + half), 1)]


def load_cells(path):
    d = [r for r in json.load(open(path, encoding="utf-8")) if "error" not in r]
    keys = sorted({(r["n_classes"], r["signal"], r["homophily"], r["k"]) for r in d})
    cells = []
    for C, s, h, k in keys:
        acc = {}
        for m in ("Ephris", "Ephris-noEdge"):
            v = [r["accuracy"] for r in d if (r["n_classes"], r["signal"], r["homophily"], r["k"]) == (C, s, h, k) and r["method"] == m]
            acc[m] = 100 * float(np.mean(v)) if v else None
        if acc["Ephris"] is None or acc["Ephris-noEdge"] is None:
            continue
        cells.append({"C": C, "s": s, "h": h, "k": k,
                      "alpha": (C * h - 1.0) / (C - 1.0),
                      "gain": acc["Ephris"] - acc["Ephris-noEdge"]})
    return cells


def main():
    e17 = load_cells(os.path.join(OUT, "e17_boundary_validation.json"))
    raw = [r for r in json.load(open(os.path.join(OUT, "e17_boundary_validation.json"), encoding="utf-8")) if "error" not in r]
    dbar = float(np.mean([r["n_edges"] / r["n_nodes"] - 1.0 for r in raw]))
    for c in e17:
        mf = math.sqrt(th.m2_feat(c["C"], c["s"], c["k"]))
        mg = math.sqrt(th.m2_graph(c["C"], c["s"], c["k"], c["h"], dbar))
        c["pred_old"] = 100.0 * (th.A(c["C"], mg) - th.A(c["C"], mf))
        c["pred_signed_neg"] = c["k"] <= K0 - SLOPE * c["alpha"]

    def old_acc(sel):
        return sum(1 for c in sel if (c["pred_old"] > 0) == (c["gain"] > 0)), len(sel)

    def signed_acc(sel, thr=0.0):
        sel = [c for c in sel if abs(c["gain"]) >= thr]
        return sum(1 for c in sel if (c["gain"] > 0) == (not c["pred_signed_neg"])), len(sel)

    big = [c for c in e17 if abs(c["gain"]) >= 2.0]

    def confusion(sel, pred_neg):
        tp = sum(1 for c in sel if pred_neg(c) and c["gain"] < 0)
        fn = sum(1 for c in sel if (not pred_neg(c)) and c["gain"] < 0)
        fp = sum(1 for c in sel if pred_neg(c) and c["gain"] > 0)
        tn = sum(1 for c in sel if (not pred_neg(c)) and c["gain"] > 0)
        rec = tp / (tp + fn) if tp + fn else None
        spec = tn / (tn + fp) if tn + fp else None
        mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = (tp * tn - fp * fn) / mcc_den if mcc_den else None
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn,
                "neg_recall": round(100 * rec, 1) if rec is not None else None,
                "pos_specificity": round(100 * spec, 1) if spec is not None else None,
                "balanced_acc": round(100 * (rec + spec) / 2, 1) if rec is not None and spec is not None else None,
                "mcc": round(mcc, 3) if mcc is not None else None}

    res = {
        "n_cells": len(e17),
        "old_reference": {
            "sign_acc": old_acc(e17),
            "sign_acc_big": old_acc(big),
            "predicted_negative": sum(1 for c in e17 if c["pred_old"] <= 0),
            "mae": round(float(np.mean([abs(c["pred_old"] - c["gain"]) for c in e17])), 2),
            "bias": round(float(np.mean([c["pred_old"] - c["gain"] for c in e17])), 2),
            "confusion": confusion(e17, lambda c: c["pred_old"] <= 0),
        },
        "signed_boundary": {
            "sign_acc": signed_acc(e17),
            "sign_acc_big": signed_acc(e17, 2.0),
            "predicted_negative": sum(1 for c in e17 if c["pred_signed_neg"]),
            "confusion": confusion(e17, lambda c: c["pred_signed_neg"]),
        },
        "observed_negative": sum(1 for c in e17 if c["gain"] < 0),
        "ci95": {
            "e17_signed": wilson(*signed_acc(e17)),
            "e17_signed_big": wilson(*signed_acc(e17, 2.0)),
            "e17_old": wilson(*old_acc(e17)),
            "e11_signed": wilson(173, 200),
            "e11_signed_big": wilson(125, 132),
        },
    }
    with open(os.path.join(OUT, "e20_law_comparison.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    o, s = res["old_reference"], res["signed_boundary"]
    lines = ["# E20: old finite-context reference vs signed boundary on the independent grid (E17)", "",
             f"cells: {res['n_cells']}, observed negative: {res['observed_negative']}", "",
             "| predictor | predicted negative | sign acc | sign acc, |gain| >= 2 pp |", "|---|---|---|---|",
             f"| old reference (Prop 3) | {o['predicted_negative']} | {o['sign_acc'][0]}/{o['sign_acc'][1]} | {o['sign_acc_big'][0]}/{o['sign_acc_big'][1]} |",
             f"| signed boundary (Prop 5) | {s['predicted_negative']} | {s['sign_acc'][0]}/{s['sign_acc'][1]} | {s['sign_acc_big'][0]}/{s['sign_acc_big'][1]} |",
             "", f"Old reference MAE {o['mae']} pp, bias {o['bias']} pp on E17.", "",
             "## Harmful-cell detection (observed gain < 0)", "",
             "| predictor | TP | FN | FP | TN | recall of harmful cells (%) | specificity (%) | balanced acc (%) | MCC |", "|---|---|---|---|---|---|---|---|---|"]
    for name, d in (("old reference", o), ("signed boundary", s)):
        c = d["confusion"]
        lines.append(f"| {name} | {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | {c['neg_recall']} | {c['pos_specificity']} | {c['balanced_acc']} | {c['mcc']} |")
    lines += ["", "## Wilson 95% CI for sign accuracy (%)", ""]
    for k, v in res["ci95"].items():
        lines.append(f"- {k}: {v[0]} to {v[1]}")
    with open(os.path.join(OUT, "e20_law_comparison.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
