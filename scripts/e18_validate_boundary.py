"""E18: independent validation of the signed boundary.

Reads outputs/e17_boundary_validation.json (new seeds 7, 8; new budgets
k in {2, 4, 6, 8, 12, 15}; new class counts C in {4, 6}; methods Ephris and
Ephris-noEdge) and evaluates the boundary k* = 3.75 - 3.25 alpha fitted on E11
without refitting.  Also reports a refit on E17 for comparison and the harm
table on the new grid.
"""
import json
import os
import statistics as st

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
K0, SLOPE = 3.75, 3.25


def load_cells(path):
    d = json.load(open(path, encoding="utf-8"))
    d = [r for r in d if "error" not in r]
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
                      "Ephris": acc["Ephris"], "noEdge": acc["Ephris-noEdge"],
                      "gain": acc["Ephris"] - acc["Ephris-noEdge"]})
    return cells


def sign(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)


def acc_of(cells, k0, slope, thr=0.0):
    sel = [c for c in cells if abs(c["gain"]) >= thr]
    ok = sum(1 for c in sel if sign(c["gain"]) == (1 if c["k"] > k0 - slope * c["alpha"] else -1))
    return ok, len(sel)


def fit(cells):
    best = None
    for k0 in np.arange(0.0, 10.01, 0.25):
        for sl in np.arange(-2.0, 8.01, 0.25):
            ok, n = acc_of(cells, k0, sl)
            if best is None or ok > best[0]:
                best = (ok, float(k0), float(sl), n)
    return best


def main():
    cells = load_cells(os.path.join(OUT, "e17_boundary_validation.json"))
    out = {"n_cells": len(cells), "fixed_boundary": {"k0": K0, "slope": SLOPE}}
    out["fixed_boundary"]["sign_acc"] = acc_of(cells, K0, SLOPE)
    out["fixed_boundary"]["sign_acc_big"] = acc_of(cells, K0, SLOPE, 2.0)
    out["by_C"] = {str(C): acc_of([c for c in cells if c["C"] == C], K0, SLOPE) for C in sorted({c["C"] for c in cells})}
    out["by_s"] = {str(s): acc_of([c for c in cells if c["s"] == s], K0, SLOPE) for s in sorted({c["s"] for c in cells})}
    out["by_k"] = {str(k): acc_of([c for c in cells if c["k"] == k], K0, SLOPE) for k in sorted({c["k"] for c in cells})}
    out["refit"] = fit(cells)
    # harm table on the new grid
    harm = {}
    for alab, asel in [("alpha_neg", lambda c: c["alpha"] < 0), ("alpha_pos", lambda c: c["alpha"] > 0)]:
        for klab, ksel in [("k_le_4", lambda c: c["k"] <= 4), ("k_5_8", lambda c: 5 <= c["k"] <= 8), ("k_ge_12", lambda c: c["k"] >= 12)]:
            g = [c for c in cells if asel(c) and ksel(c)]
            if g:
                harm[f"{alab}_{klab}"] = {"n": len(g),
                                          "mean_gain": round(float(np.mean([c["gain"] for c in g])), 2),
                                          "neg_frac": round(float(np.mean([c["gain"] < 0 for c in g])), 3)}
    out["harm"] = harm
    with open(os.path.join(OUT, "e18_boundary_validation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = ["# E18: independent validation of the signed boundary (E17 grid)", "",
             f"cells: {len(cells)} (C in 2..7, k in 2/4/6/8/12/15, s in 0.5/1.0, h in 0.1..0.9, seeds 7/8)", "",
             "## Fixed boundary from E11: k* = 3.75 - 3.25 alpha", "",
             f"- sign accuracy: {out['fixed_boundary']['sign_acc'][0]}/{out['fixed_boundary']['sign_acc'][1]}",
             f"- |gain| >= 2 pp: {out['fixed_boundary']['sign_acc_big'][0]}/{out['fixed_boundary']['sign_acc_big'][1]}",
             "", "| group | sign acc |", "|---|---|"]
    for key in ("by_C", "by_s", "by_k"):
        for g, v in out[key].items():
            lines.append(f"| {key}={g} | {v[0]}/{v[1]} |")
    lines += ["", "## Refit on E17", "", f"k0 = {out['refit'][1]}, slope = {out['refit'][2]}, sign acc {out['refit'][0]}/{out['refit'][3]}", "",
              "## Harm table on E17", "", "| region | n | mean gain (pp) | negative |", "|---|---|---|---|"]
    for k, v in harm.items():
        lines.append(f"| {k} | {v['n']} | {v['mean_gain']} | {v['neg_frac']} |")
    with open(os.path.join(OUT, "e18_boundary_validation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("n_cells", "fixed_boundary", "refit")}, indent=1))


if __name__ == "__main__":
    main()
