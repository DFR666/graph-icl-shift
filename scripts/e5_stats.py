"""E5 statistics: paired bootstrap confidence intervals and Wilcoxon signed-rank tests.

All comparisons are paired at the (dataset, configuration, seed) level, so every
pair shares the same split and graph. Writes outputs/e5_stats.json and e5_stats.md.
"""
import json
import os

import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
RNG = np.random.default_rng(2026)


def load(name):
    return [r for r in json.load(open(os.path.join(OUT, name), encoding="utf-8")) if "error" not in r]


def paired(a, b, n_boot=10000):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    if len(d) == 0:
        return None
    boot = RNG.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        p = float(wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
    except ValueError:
        p = float("nan")
    return {"n": int(len(d)), "mean_diff": round(float(d.mean()), 4),
            "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "wilcoxon_p": None if np.isnan(p) else round(p, 6)}


def main():
    out = {}
    lines = ["# E5 paired statistics", "",
             "Paired by (dataset, configuration, seed). Bootstrap 95% CI (10,000 resamples) "
             "of the mean difference; two-sided Wilcoxon signed-rank p. Accuracy differences are in percentage points (pp); "
             "ECE differences are absolute.", ""]

    # ---------- E1 ----------
    e1 = load("e1_baselines.json")
    methods = sorted({r["method"] for r in e1})
    lines.append("## E1 real-graph baselines: Ephris - baseline (accuracy pp)")
    lines.append("")
    lines.append("| Regime | Baseline | n | mean diff pp | 95% CI | wins/losses | p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    out["e1"] = {}
    for regime in ["high", "low", "all"]:
        sub = e1 if regime == "all" else [r for r in e1 if r["regime"] == regime]
        for m in methods:
            if m == "Ephris":
                continue
            keys = sorted({(r["dataset"], r["regime"], r["seed"]) for r in sub})
            a, b = [], []
            for k in keys:
                va = [r["accuracy"] for r in sub if (r["dataset"], r["regime"], r["seed"]) == k and r["method"] == "Ephris"]
                vb = [r["accuracy"] for r in sub if (r["dataset"], r["regime"], r["seed"]) == k and r["method"] == m]
                if va and vb:
                    a.append(va[0])
                    b.append(vb[0])
            st = paired(a, b)
            if st:
                out["e1"].setdefault(regime, {})[m] = st
                lines.append(f"| {regime} | {m} | {st['n']} | {100 * st['mean_diff']:+.2f} | "
                             f"[{100 * st['ci95'][0]:+.2f}, {100 * st['ci95'][1]:+.2f}] | "
                             f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} |")
    lines.append("")

    # ---------- E2 ----------
    e2 = load("e2_synthetic.json")
    lines.append("## E2 CSBM: structure gain (Ephris - Ephris-noEdge, accuracy pp), s=0.5, high")
    lines.append("")
    lines.append("| h | n | gain pp | 95% CI | wins/losses | p |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    out["e2"] = {}
    sub = [r for r in e2 if abs(r["signal"] - 0.5) < 1e-9 and r["regime"] == "high"]
    for h in sorted({r["homophily"] for r in sub}):
        hs = [r for r in sub if r["homophily"] == h]
        seeds = sorted({r["seed"] for r in hs})
        a = [np.mean([r["accuracy"] for r in hs if r["seed"] == s and r["method"] == "Ephris"]) for s in seeds]
        b = [np.mean([r["accuracy"] for r in hs if r["seed"] == s and r["method"] == "Ephris-noEdge"]) for s in seeds]
        st = paired(a, b)
        out["e2"][str(h)] = st
        lines.append(f"| {h} | {st['n']} | {100 * st['mean_diff']:+.1f} | "
                     f"[{100 * st['ci95'][0]:+.1f}, {100 * st['ci95'][1]:+.1f}] | "
                     f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} |")
    lines.append("")

    # ---------- E3 ----------
    e3 = load("e3_shift.json") + load("e3_gilt.json")
    lines.append("## E3 distribution shifts: Ephris - method (accuracy pp)")
    lines.append("")
    lines.append("| Subset | Method | n | mean diff pp | 95% CI | wins/losses | p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    out["e3"] = {}
    dist_shifts = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree"]
    subsets = {"distribution_shifts": dist_shifts, "budget": ["budget"]}
    for sname, shifts in subsets.items():
        for m in ["GILT", "GCN", "SAGE", "APPNP", "LP", "MLP"]:
            keys = sorted({(r["dataset"], r["shift"], r["level"], r["seed"]) for r in e3
                           if r["shift"] in shifts and r["method"] == m})
            a, b = [], []
            for k in keys:
                va = [r["accuracy"] for r in e3 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris"]
                vb = [r["accuracy"] for r in e3 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == m]
                if va and vb:
                    a.append(va[0])
                    b.append(vb[0])
            st = paired(a, b)
            if st:
                out["e3"].setdefault(sname, {})[m] = st
                lines.append(f"| {sname} | {m} | {st['n']} | {100 * st['mean_diff']:+.2f} | "
                             f"[{100 * st['ci95'][0]:+.2f}, {100 * st['ci95'][1]:+.2f}] | "
                             f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} |")
    lines.append("")

    # E3 ECE comparison
    lines.append("## E3 distribution shifts: Ephris - method (ECE; negative = Ephris lower ECE; "
                 "wins/losses = pairs where Ephris ECE is higher/lower)")
    lines.append("")
    lines.append("| Method | n | mean diff | 95% CI | Ephris higher/lower | p |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    out["e3_ece"] = {}
    for m in ["GILT", "GCN", "SAGE", "APPNP", "LP", "MLP"]:
        keys = sorted({(r["dataset"], r["shift"], r["level"], r["seed"]) for r in e3
                       if r["shift"] in dist_shifts and r["method"] == m})
        a, b = [], []
        for k in keys:
            va = [r["ece"] for r in e3 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris"]
            vb = [r["ece"] for r in e3 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == m]
            if va and vb:
                a.append(va[0])
                b.append(vb[0])
        st = paired(a, b)
        if st:
            out["e3_ece"][m] = st
            lines.append(f"| {m} | {st['n']} | {st['mean_diff']:+.4f} | "
                         f"[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}] | "
                         f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} |")
    lines.append("")

    # ---------- E4 fixes ----------
    e4 = load("e4_fixes.json")
    lines.append("## E4 fixes vs full-context Ephris (accuracy pp / ECE)")
    lines.append("")
    lines.append("| Fix | n | dAcc pp | 95% CI | dECE | 95% CI | p(acc) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    out["e4_vs_full"] = {}
    keys = sorted({(r["dataset"], r["shift"], r["level"], r["seed"]) for r in e4 if r["shift"] != "clean"})
    for m in ["Ephris-75", "Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]:
        a, b, ea, eb = [], [], [], []
        for k in keys:
            va = [r["accuracy"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == m]
            vb = [r["accuracy"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris"]
            xa = [r["ece"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == m]
            xb = [r["ece"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris"]
            if va and vb:
                a.append(va[0]); b.append(vb[0]); ea.append(xa[0]); eb.append(xb[0])
        sa = paired(a, b)
        se = paired(ea, eb)
        out["e4_vs_full"][m] = {"acc": sa, "ece": se}
        lines.append(f"| {m} | {sa['n']} | {100 * sa['mean_diff']:+.2f} | "
                     f"[{100 * sa['ci95'][0]:+.2f}, {100 * sa['ci95'][1]:+.2f}] | "
                     f"{se['mean_diff']:+.4f} | [{se['ci95'][0]:+.4f}, {se['ci95'][1]:+.4f}] | {sa['wilcoxon_p']} |")
    lines.append("")

    lines.append("## E4 fixes vs matched control Ephris-75")
    lines.append("")
    lines.append("| Fix | n | dAcc pp | 95% CI | dECE | 95% CI | p(acc) | p(ECE) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    out["e4_vs_75"] = {}
    for m in ["Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]:
        a, b, ea, eb = [], [], [], []
        for k in keys:
            va = [r["accuracy"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == m]
            vb = [r["accuracy"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris-75"]
            xa = [r["ece"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == m]
            xb = [r["ece"] for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris-75"]
            if va and vb:
                a.append(va[0]); b.append(vb[0]); ea.append(xa[0]); eb.append(xb[0])
        sa = paired(a, b)
        se = paired(ea, eb)
        out["e4_vs_75"][m] = {"acc": sa, "ece": se}
        lines.append(f"| {m} | {sa['n']} | {100 * sa['mean_diff']:+.2f} | "
                     f"[{100 * sa['ci95'][0]:+.2f}, {100 * sa['ci95'][1]:+.2f}] | "
                     f"{se['mean_diff']:+.4f} | [{se['ci95'][0]:+.4f}, {se['ci95'][1]:+.4f}] | "
                     f"{sa['wilcoxon_p']} | {se['wilcoxon_p']} |")
    lines.append("")

    # Cora low-budget cells
    lines.append("## E4 F2 in the Cora low-budget failure regime (vs full-context Ephris)")
    lines.append("")
    lines.append("| Level | n | Ephris acc | Ephris-75 acc | F2 acc | F2+F3 acc | F2 dAcc pp | F2 ECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    out["e4_cora_budget"] = {}
    for level in ["k3", "k5", "k10"]:
        vals = {}
        for m in ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2+F3"]:
            rs = [r for r in e4 if r["dataset"] == "cora" and r["shift"] == "budget" and r["level"] == level and r["method"] == m]
            vals[m] = (100 * np.mean([r["accuracy"] for r in rs]), float(np.mean([r["ece"] for r in rs])))
        d = vals["Ephris+F2"][0] - vals["Ephris"][0]
        out["e4_cora_budget"][level] = {"dAcc_vs_full": round(float(d), 2), "vals": vals}
        lines.append(f"| {level} | 2 | {vals['Ephris'][0]:.1f} | {vals['Ephris-75'][0]:.1f} | "
                     f"{vals['Ephris+F2'][0]:.1f} | {vals['Ephris+F2+F3'][0]:.1f} | {d:+.1f} | {vals['Ephris+F2'][1]:.3f} |")
    lines.append("")

    # ---------- F1 ----------
    f1 = load("e4_f1.json")
    lines.append("## E4 F1: PPR - random context selection (accuracy pp)")
    lines.append("")
    keys = sorted({(r["dataset"], r["shift"], r["level"], r["seed"]) for r in f1})
    a, b = [], []
    for k in keys:
        va = [r["accuracy"] for r in f1 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["strategy"] == "ppr"]
        vb = [r["accuracy"] for r in f1 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["strategy"] == "random"]
        if va and vb:
            a.append(va[0]); b.append(vb[0])
    st = paired(a, b)
    out["e4_f1"] = st
    lines.append(f"- n={st['n']}, mean diff {100 * st['mean_diff']:+.2f} pp, 95% CI "
                 f"[{100 * st['ci95'][0]:+.2f}, {100 * st['ci95'][1]:+.2f}], wins/losses "
                 f"{st['wins']}/{st['losses']}, Wilcoxon p={st['wilcoxon_p']}")
    lines.append("")

    with open(os.path.join(OUT, "e5_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "e5_stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved e5_stats.json / e5_stats.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
