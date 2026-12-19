"""E22 analysis: R2 per-query adaptive fusion weight vs the global plug-in rule.

Reads outputs/e22_perquery_lambda.json (48 cells: cora/citeseer/pubmed with
seeds 42/0/1/2/3, cornell/texas/wisconsin with seeds 42/0/1, k in {3, 5}).
Groups: citation design seeds (18), citation held-out seeds 2/3 (12), WebKB
(18), all (48).  Reports accuracy, ECE, paired bootstrap intervals and
Wilcoxon tests of every arm against Ephris and against the global plug-in
rule, plus the oracle per-query headroom.  Writes outputs/e22_stats.json,
outputs/e22_stats.md and outputs/figures/fig11_v4_perquery.pdf/.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
RNG = np.random.default_rng(2026)

CIT = ("cora", "citeseer", "pubmed")
WEBKB = ("cornell", "texas", "wisconsin")
ARMS = ["Ephris", "Ephris+LPplug", "Ephris+AdaptRidge", "Ephris+AdaptBin", "Ephris+AdaptOracle"]
LABEL = {"Ephris": "Ephris", "Ephris+LPplug": "global plug-in", "Ephris+AdaptRidge": "per-query ridge",
         "Ephris+AdaptBin": "per-query bin", "Ephris+AdaptOracle": "per-query oracle"}


def paired(a, b, n_boot=10000):
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) == 0:
        return None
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
    rows = [r for r in json.load(open(os.path.join(OUT, "e22_perquery_lambda.json"), encoding="utf-8")) if "error" not in r]
    cells = {(r["dataset"], r["level"], r["seed"]): r for r in rows}
    groups = {
        "citation_design": {k: v for k, v in cells.items() if k[0] in CIT and k[2] in (42, 0, 1)},
        "citation_heldout": {k: v for k, v in cells.items() if k[0] in CIT and k[2] in (2, 3)},
        "webkb": {k: v for k, v in cells.items() if k[0] in WEBKB},
        "all": cells,
    }
    out = {"n_cells": len(cells), "groups": {}}
    for gname, g in groups.items():
        if not g:
            continue
        rec = {"n": len(g), "arms": {}, "paired_vs_ephris": {}, "paired_vs_plug": {}}
        for arm in ARMS:
            rec["arms"][arm] = {
                "acc": round(100 * float(np.mean([c[arm]["accuracy"] for c in g.values()])), 2),
                "ece": round(float(np.mean([c[arm]["ece"] for c in g.values()])), 4),
            }
        for arm in ARMS[1:]:
            rec["paired_vs_ephris"][arm] = paired([c[arm]["accuracy"] for c in g.values()],
                                                  [c["Ephris"]["accuracy"] for c in g.values()])
        for arm in ("Ephris+AdaptRidge", "Ephris+AdaptBin", "Ephris+AdaptOracle"):
            rec["paired_vs_plug"][arm] = paired([c[arm]["accuracy"] for c in g.values()],
                                                [c["Ephris+LPplug"]["accuracy"] for c in g.values()])
        rec["lambda_means"] = {
            "global": round(float(np.mean([c["lambda_deploy"] for c in g.values()])), 3),
            "ridge": round(float(np.mean([c["lam_ridge_mean"] for c in g.values()])), 3),
            "bin": round(float(np.mean([c["lam_bin_mean"] for c in g.values()])), 3),
            "oracle": round(float(np.mean([c["lam_oracle_mean"] for c in g.values()])), 3),
            "oof_frac_zero": round(float(np.mean([c["lam_oof_frac_zero"] for c in g.values()])), 3),
            "oof_frac_one": round(float(np.mean([c["lam_oof_frac_one"] for c in g.values()])), 3),
        }
        out["groups"][gname] = rec
    with open(os.path.join(OUT, "e22_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = ["# E22: per-query adaptive fusion weight (R2) vs the global plug-in rule", ""]
    for gname in ("citation_design", "citation_heldout", "webkb", "all"):
        if gname not in out["groups"]:
            continue
        rec = out["groups"][gname]
        lines += [f"## {gname} ({rec['n']} cells)", "",
                  "| arm | mean accuracy (%) | mean ECE | dAcc vs Ephris (pp) | dAcc vs plug-in (pp) |", "|---|---|---|---|---|"]
        for arm in ARMS:
            a = rec["arms"][arm]
            de = rec["paired_vs_ephris"].get(arm)
            dp = rec["paired_vs_plug"].get(arm)
            lines.append(f"| {LABEL[arm]} | {a['acc']} | {a['ece']} | "
                         f"{de['mean_pp'] if de else '-'} | {dp['mean_pp'] if dp else '-'} |")
        lines += ["", f"paired vs Ephris: " + "; ".join(
            f"{LABEL[a]} {rec['paired_vs_ephris'][a]['mean_pp']} pp (CI {rec['paired_vs_ephris'][a]['ci95']}, "
            f"{rec['paired_vs_ephris'][a]['wins']}/{rec['paired_vs_ephris'][a]['losses']}, p={rec['paired_vs_ephris'][a]['p']})"
            for a in ARMS[1:]), ""]
        lines += [f"mean lambda: global {rec['lambda_means']['global']}, ridge {rec['lambda_means']['ridge']}, "
                  f"bin {rec['lambda_means']['bin']}, oracle {rec['lambda_means']['oracle']}; "
                  f"OOF per-node lambda at 0: {rec['lambda_means']['oof_frac_zero']}, at 1: {rec['lambda_means']['oof_frac_one']}", ""]
    with open(os.path.join(OUT, "e22_stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # figure: grouped bars by group
    gnames = [g for g in ("citation_design", "citation_heldout", "webkb") if g in out["groups"]]
    x = np.arange(len(gnames))
    w = 0.16
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, arm in enumerate(ARMS):
        vals = [out["groups"][g]["arms"][arm]["acc"] for g in gnames]
        ax.bar(x + (i - 2) * w, vals, width=w, label=LABEL[arm])
    ax.set_xticks(x)
    ax.set_xticklabels([g.replace("_", " ") for g in gnames])
    ax.set_ylabel("mean accuracy (%)")
    ax.legend(ncol=3, fontsize=7, frameon=False)
    ax.set_ylim(40, 70)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig11_v4_perquery.pdf"))
    fig.savefig(os.path.join(FIG, "fig11_v4_perquery.png"), dpi=160)
    print("\n".join(lines[:40]))


if __name__ == "__main__":
    main()
