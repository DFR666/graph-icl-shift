"""E23 analysis: plug-in fusion on Coauthor-CS, the large graph (18,333 nodes,
6,805 features, 15 classes).

Reads outputs/e23_coauthor.json (written by e12_plugin_fusion.py with
--datasets coauthor-cs); summarises the four arms on its six cells
(k in {3, 5} x seeds 42/0/1), the plug-in weight, and the paired comparisons.
Writes outputs/e23_coauthor_stats.json/.md.
"""
import json
import os

import numpy as np
from scipy.stats import spearmanr, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
RNG = np.random.default_rng(2026)
ARMS = ["Ephris", "Ephris+F2R-CV", "Ephris+LPplug", "Ephris+LPplugNLL"]
LABEL = {"Ephris": "Ephris", "Ephris+F2R-CV": "grid (trigger-free)",
         "Ephris+LPplug": "plug-in", "Ephris+LPplugNLL": "mixture NLL"}


def paired(a, b, n_boot=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    boot = RNG.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = float(wilcoxon(d).pvalue)
    except ValueError:
        p = float("nan")
    return {"n": int(len(d)), "mean_pp": round(100 * float(d.mean()), 2),
            "ci95": [round(100 * float(lo), 2), round(100 * float(hi), 2)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "p": None if np.isnan(p) else float(f"{p:.3g}")}


def main():
    rows = [r for r in json.load(open(os.path.join(OUT, "e23_coauthor.json"), encoding="utf-8"))
            if "error" not in r]
    cells = {}
    for r in rows:
        cells.setdefault((r["level"], r["seed"]), {})[r["method"]] = r
    keys = sorted(cells)
    out = {"n_cells": len(keys), "cells": {}}
    for k in keys:
        c = cells[k]
        out["cells"][f"{k[0]}_s{k[1]}"] = {
            "n_context": c["Ephris"]["n_context"], "n_query": c["Ephris"]["n_query"],
            "n_oof": c["Ephris"]["n_oof"],
            "lambda_brier": c["Ephris"]["lambda_brier"], "lambda_nll": c["Ephris"]["lambda_nll"],
            "lambda_deploy": c["Ephris"]["lambda_deploy"], "lambda_cv": c["Ephris"]["lambda_cv"],
            "decision": c["Ephris"]["decision"], "trigger_old": c["Ephris"]["trigger_old"],
            "k_hat": c["Ephris"]["k_hat"], "h_feat": c["Ephris"]["h_feat"],
            "acc_oof": {m: round(100 * c["Ephris"][m], 2)
                        for m in ("acc_ephris", "acc_lp", "acc_cvlam", "acc_pluglam")},
            "accuracy": {m: round(100 * c[m]["accuracy"], 2) for m in ARMS},
            "macro_f1": {m: round(100 * c[m]["macro_f1"], 2) for m in ARMS},
            "ece": {m: round(c[m]["ece"], 4) for m in ARMS},
        }
    out["mean"] = {m: {"acc": round(100 * float(np.mean([cells[k][m]["accuracy"] for k in keys])), 2),
                       "macro_f1": round(100 * float(np.mean([cells[k][m]["macro_f1"] for k in keys])), 2),
                       "ece": round(float(np.mean([cells[k][m]["ece"] for k in keys])), 4)} for m in ARMS}
    out["plug_vs_ephris"] = paired([cells[k]["Ephris+LPplug"]["accuracy"] for k in keys],
                                   [cells[k]["Ephris"]["accuracy"] for k in keys])
    out["grid_vs_ephris"] = paired([cells[k]["Ephris+F2R-CV"]["accuracy"] for k in keys],
                                   [cells[k]["Ephris"]["accuracy"] for k in keys])
    out["plug_vs_grid"] = paired([cells[k]["Ephris+LPplug"]["accuracy"] for k in keys],
                                 [cells[k]["Ephris+F2R-CV"]["accuracy"] for k in keys])
    lam = [cells[k]["Ephris"]["lambda_brier"] for k in keys]
    lam_cv = [cells[k]["Ephris"]["lambda_cv"] for k in keys]
    out["lambda"] = {"values": [round(x, 3) for x in lam],
                     "above_one": int(sum(1 for x in lam if x > 1.0)),
                     "decisions": int(sum(1 for k in keys if cells[k]["Ephris"]["decision"])),
                     "spearman_cv": round(float(spearmanr(lam_cv, lam).correlation), 3),
                     "n_oof": sorted({cells[k]["Ephris"]["n_oof"] for k in keys})}
    with open(os.path.join(OUT, "e23_coauthor_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = ["# E23: plug-in fusion on Coauthor-CS (18,333 nodes, 6,805 features, 15 classes)", "",
             f"cells: {len(keys)} (k in 3/5 x seeds 42/0/1), out-of-fold context n_oof in {out['lambda']['n_oof']}", "",
             "| arm | mean accuracy (%) | mean macro-F1 (%) | mean ECE |", "|---|---|---|---|"]
    for m in ARMS:
        lines.append(f"| {LABEL[m]} | {out['mean'][m]['acc']} | {out['mean'][m]['macro_f1']} | {out['mean'][m]['ece']} |")
    p, g = out["plug_vs_ephris"], out["grid_vs_ephris"]
    lines += ["", f"plug-in - Ephris: {p['mean_pp']} pp (95% CI {p['ci95']}, {p['wins']} wins / {p['losses']} losses, p = {p['p']})",
              f"grid - Ephris: {g['mean_pp']} pp (95% CI {g['ci95']}, {g['wins']} wins / {g['losses']} losses, p = {g['p']})",
              "", f"lambda_hat*: {out['lambda']['values']}; above 1 in {out['lambda']['above_one']} of {len(keys)} cells; "
              f"plug-in decision in {out['lambda']['decisions']} of {len(keys)}; Spearman(lambda_cv, lambda_hat*) = {out['lambda']['spearman_cv']}", "",
              "| cell | n_oof | lambda_hat* | lambda_cv | Ephris | grid | plug-in | NLL |", "|---|---|---|---|---|---|---|---|"]
    for k in keys:
        c = out["cells"][f"{k[0]}_s{k[1]}"]
        a = c["accuracy"]
        lines.append(f"| {k[0]} seed {k[1]} | {c['n_oof']} | {c['lambda_brier']} | {c['lambda_cv']} | {a['Ephris']} | "
                     f"{a['Ephris+F2R-CV']} | {a['Ephris+LPplug']} | {a['Ephris+LPplugNLL']} |")
    with open(os.path.join(OUT, "e23_coauthor_stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
