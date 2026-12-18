"""E12 analysis: plug-in Brier-optimal fusion vs the grid rule F2R-CV and Ephris.

Groups of cells are analysed separately:
  - citation graphs (cora, citeseer, pubmed), design seeds 42/0/1 and
    independent seeds 2/3/4;
  - WebKB graphs (cornell, texas, wisconsin), seeds 42/0/1, where the old
    grid trigger never fires;
  - all seven graphs pooled.

For every group we report the accuracy of four rules: the plug-in rule
(lam* > 0), the same rule with an out-of-fold guard (fuse only if the OOF
plug-in accuracy exceeds the OOF backbone accuracy), the grid rule F2R-CV, and
a grid rule with the same guard. Paired bootstrap intervals and Wilcoxon tests
are computed against Ephris and between rules.

Reads outputs/e12_plugin_fusion.json; writes outputs/e12_stats.json,
outputs/e12_stats.md and outputs/figures/fig9_v3_fusion.pdf/.png.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
RNG = np.random.default_rng(2026)

CIT = ("cora", "citeseer", "pubmed")
WEBKB = ("cornell", "texas", "wisconsin")
METHODS = ["Ephris", "Ephris+F2R-CV", "Ephris+LPplug", "Ephris+LPplugNLL"]


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    return [r for r in json.load(open(p, encoding="utf-8")) if "error" not in r]


def paired(a, b, n_boot=10000):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a - b
    if len(d) == 0:
        return None
    boot = RNG.choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue)
    except ValueError:
        p = float("nan")
    return {"n": int(len(d)), "mean_pp": round(100 * float(d.mean()), 2),
            "ci95": [round(100 * float(lo), 2), round(100 * float(hi), 2)],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "p": None if np.isnan(p) else float(f"{p:.3g}")}


def group_cells(e12, datasets, seeds, levels=("k3", "k5")):
    cells = {}
    for r in e12:
        if r["dataset"] in datasets and r["seed"] in seeds and r["level"] in levels:
            cells.setdefault((r["dataset"], r["level"], r["seed"]), {})[r["method"]] = r
    return {k: v for k, v in cells.items() if "Ephris" in v}


def rule_accuracy(cell, rule):
    """Accuracy of a deployment rule on one cell."""
    e = cell["Ephris"]
    p = cell.get("Ephris+LPplug", e)
    g = cell.get("Ephris+F2R-CV", e)
    dec_plug = bool(p.get("decision"))
    dec_grid = p.get("lambda_cv", 0.0) > 0
    guard_plug = dec_plug and p.get("acc_pluglam", 0.0) > p.get("acc_ephris", 0.0)
    guard_grid = dec_grid and p.get("acc_cvlam", 0.0) > p.get("acc_ephris", 0.0)
    if rule == "plug":
        return p["accuracy"], dec_plug
    if rule == "plug_guard":
        return (p["accuracy"] if guard_plug else e["accuracy"]), guard_plug
    if rule == "grid":
        return g["accuracy"], dec_grid
    if rule == "grid_guard":
        return (g["accuracy"] if guard_grid else e["accuracy"]), guard_grid
    raise ValueError(rule)


def summarise(name, cells, out, lines, show_table=True):
    if not cells:
        return None
    keys = sorted(cells)
    res = {"n": len(keys)}
    means = {}
    for m in METHODS:
        v = [cells[k][m]["accuracy"] for k in keys if m in cells[k]]
        if len(v) == len(keys):
            means[m] = round(100 * float(np.mean(v)), 2)
    res["means"] = means

    e = [cells[k]["Ephris"]["accuracy"] for k in keys]
    for m in METHODS[1:]:
        v = [cells[k][m]["accuracy"] for k in keys if m in cells[k]]
        if len(v) == len(keys):
            res[m + " - Ephris"] = paired(v, e)
    p = [cells[k]["Ephris+LPplug"]["accuracy"] for k in keys]
    g = [cells[k]["Ephris+F2R-CV"]["accuracy"] for k in keys]
    res["LPplug - F2R-CV"] = paired(p, g)

    # rules
    rules = {}
    for rule in ("plug", "plug_guard", "grid", "grid_guard"):
        accs, decs = [], []
        for k in keys:
            a, d = rule_accuracy(cells[k], rule)
            accs.append(a); decs.append(bool(d))
        rules[rule] = {"mean": round(100 * float(np.mean(accs)), 2),
                       "decisions": int(sum(decs)),
                       "vs_ephris": paired(accs, e)}
    rules["plug"]["vs_grid"] = paired([rule_accuracy(cells[k], "plug")[0] for k in keys], g)
    rules["plug_guard"]["vs_grid"] = paired([rule_accuracy(cells[k], "plug_guard")[0] for k in keys], g)
    rules["plug_guard"]["vs_plug"] = paired(
        [rule_accuracy(cells[k], "plug_guard")[0] for k in keys],
        [rule_accuracy(cells[k], "plug")[0] for k in keys])
    res["rules"] = rules

    lams = [(cells[k]["Ephris"]["lambda_cv"], cells[k]["Ephris"]["lambda_brier"]) for k in keys]
    rho = spearmanr([x[0] for x in lams], [x[1] for x in lams]).correlation
    res["spearman_lam"] = round(float(rho), 3)
    pos = [(x[0], x[1]) for x in lams if x[1] > 0]
    res["spearman_lam_pos"] = round(float(spearmanr([x[0] for x in pos], [x[1] for x in pos]).correlation), 3) if len(pos) >= 3 else None
    res["n_pos"] = len(pos)

    eces = {}
    for m in METHODS:
        v = [cells[k][m]["ece"] for k in keys if m in cells[k] and cells[k][m].get("ece") is not None]
        if len(v) == len(keys):
            eces[m] = round(float(np.mean(v)), 4)
    res["ece"] = eces
    out[name] = res

    if show_table:
        lines.append(f"## {name}")
        lines.append("")
        lines.append("| cell | seed | Ephris | F2R-CV | LPplug | LPplugNLL | lam_cv | lam_brier | decision | guard |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for k in keys:
            d = cells[k]
            ee = d["Ephris"]
            f = d.get("Ephris+F2R-CV", ee); pp = d.get("Ephris+LPplug", ee); pn = d.get("Ephris+LPplugNLL", ee)
            gd = int(bool(pp.get("decision")) and pp.get("acc_pluglam", 0) > pp.get("acc_ephris", 0))
            lines.append(f"| {k[0]} {k[1]} | {k[2]} | {100*ee['accuracy']:.1f} | {100*f['accuracy']:.1f} | "
                         f"{100*pp['accuracy']:.1f} | {100*pn['accuracy']:.1f} | {ee['lambda_cv']:.2f} | "
                         f"{ee['lambda_brier']:.2f} | {int(bool(ee['decision']))} | {gd} |")
        lines.append("")
        lines.append("Means: " + ", ".join(f"{m} {v:.2f}" for m, v in means.items()))
        lines.append(f"- LPplug - Ephris: {res['Ephris+LPplug - Ephris']}")
        lines.append(f"- F2R-CV - Ephris: {res['Ephris+F2R-CV - Ephris']}")
        lines.append(f"- LPplug - F2R-CV: {res['LPplug - F2R-CV']}")
        lines.append(f"- LPplugNLL - Ephris: {res['Ephris+LPplugNLL - Ephris']}")
        lines.append(f"- Spearman(lam_cv, lam_brier) = {res['spearman_lam']:.3f} (all {len(keys)} cells); "
                     f"{res['spearman_lam_pos']} on {res['n_pos']} cells with lam_brier > 0")
        for rule, st in rules.items():
            lines.append(f"- rule {rule}: mean {st['mean']:.2f}, decisions {st['decisions']}/{len(keys)}, "
                         f"vs Ephris {st['vs_ephris']}")
        lines.append(f"- ECE: {eces}")
        lines.append("")
    return res


def main():
    e12 = load("e12_plugin_fusion.json")
    out = {}
    lines = ["# E12: plug-in Brier-optimal fusion vs the grid rule", ""]

    design = group_cells(e12, CIT, (42, 0, 1))
    indep = group_cells(e12, CIT, (2, 3))
    webkb = group_cells(e12, WEBKB, (42, 0, 1))
    allc = group_cells(e12, CIT + WEBKB, (42, 0, 1, 2, 3))

    summarise("Citation graphs, design seeds 42/0/1", design, out, lines)
    summarise("Citation graphs, independent seeds 2/3", indep, out, lines)
    summarise("WebKB graphs, seeds 42/0/1 (old grid trigger never fires)", webkb, out, lines)
    summarise("All six graphs, all seeds (pooled)", allc, out, lines, show_table=False)

    # per dataset-level means for the paper table
    lines.append("## Per dataset-level means (all seeds)")
    lines.append("")
    lines.append("| dataset | level | n seeds | lam_brier | lam_cv | decisions | guard | Ephris | F2R-CV | LPplug | plug+guard |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    per = {}
    for ds in CIT + WEBKB:
        for lv in ("k3", "k5"):
            sel = [r for r in e12 if r["dataset"] == ds and r["level"] == lv and r["method"] == "Ephris"]
            if not sel:
                continue
            keys = [k for k in allc if k[0] == ds and k[1] == lv]
            def am(m):
                return 100 * float(np.mean([allc[k][m]["accuracy"] for k in keys if m in allc[k]]))
            dec = sum(bool(allc[k]["Ephris"]["decision"]) for k in keys)
            grd = sum(1 for k in keys if rule_accuracy(allc[k], "plug_guard")[1])
            per[f"{ds} {lv}"] = {
                "n": len(keys),
                "lam_brier": round(float(np.mean([allc[k]["Ephris"]["lambda_brier"] for k in keys])), 2),
                "lam_cv": round(float(np.mean([allc[k]["Ephris"]["lambda_cv"] for k in keys])), 2),
                "decisions": dec, "guard": grd,
                "Ephris": round(am("Ephris"), 1), "F2R-CV": round(am("Ephris+F2R-CV"), 1),
                "LPplug": round(am("Ephris+LPplug"), 1),
                "plug_guard": round(100 * float(np.mean([rule_accuracy(allc[k], "plug_guard")[0] for k in keys])), 1),
            }
            r = per[f"{ds} {lv}"]
            lines.append(f"| {ds} | {lv} | {r['n']} | {r['lam_brier']:.2f} | {r['lam_cv']:.2f} | "
                         f"{r['decisions']}/{r['n']} | {r['guard']}/{r['n']} | {r['Ephris']:.1f} | "
                         f"{r['F2R-CV']:.1f} | {r['LPplug']:.1f} | {r['plug_guard']:.1f} |")
    lines.append("")
    out["per_dataset_level"] = per

    with open(os.path.join(OUT, "e12_stats.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "e12_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # ---------------- figure ----------------
    if allc:
        fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))
        ax = axes[0]
        ds_colors = {"cora": "#1f77b4", "citeseer": "#2ca02c", "pubmed": "#d62728",
                     "cornell": "#ff7f0e", "texas": "#9467bd", "wisconsin": "#8c564b"}
        for ds in CIT + WEBKB:
            sel = [k for k in allc if k[0] == ds]
            if not sel:
                continue
            ax.scatter([allc[k]["Ephris"]["lambda_cv"] for k in sel],
                       [allc[k]["Ephris"]["lambda_brier"] for k in sel],
                       s=22, alpha=0.8, color=ds_colors[ds], label=ds)
        ax.axhline(0, color="k", lw=0.7); ax.axvline(0, color="k", lw=0.7)
        lim = [-0.75, 1.25]
        ax.plot(lim, lim, "k--", lw=0.6, alpha=0.5)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("grid weight lambda (F2R-CV)"); ax.set_ylabel("closed-form lambda* (Brier)")
        ax.set_title("Plug-in weight vs grid selection")
        ax.legend(fontsize=5.5, ncol=2, frameon=False, loc="upper left")
        ax = axes[1]
        groups = [(ds, lv) for ds in CIT for lv in ("k3", "k5")]
        show = ["Ephris", "Ephris+F2R-CV", "Ephris+LPplug"]
        labels = ["Ephris", "F2R-CV", "plug-in"]
        w = 0.26
        x = np.arange(len(groups))
        for i, (m, lab) in enumerate(zip(show, labels)):
            vals = []
            for ds, lv in groups:
                keys = [k for k in allc if k[0] == ds and k[1] == lv]
                vals.append(100 * np.mean([allc[k][m]["accuracy"] for k in keys]) if keys else np.nan)
            ax.bar(x + (i - 1) * w, vals, w, label=lab)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d[:4]} {l}" for d, l in groups], rotation=15, fontsize=7)
        ax.set_ylabel("Accuracy (%)"); ax.set_title("Citation budget cells (5 seeds)")
        ax.set_ylim(30, 75)
        ax.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=3)
        fig.subplots_adjust(wspace=0.28, bottom=0.22, left=0.08, right=0.99, top=0.9)
        fig.savefig(os.path.join(FIG, "fig9_v3_fusion.pdf"))
        fig.savefig(os.path.join(FIG, "fig9_v3_fusion.png"), dpi=200)
        plt.close(fig)
    print("wrote e12_stats.md/.json")
    for k, v in out.items():
        if k == "per_dataset_level":
            continue
        print(k, "| n", v["n"], "| means", v["means"])
        print("   rules", {r: (s["mean"], s["decisions"]) for r, s in v["rules"].items()})
        print("   spearman", v["spearman_lam"], "pos", v["spearman_lam_pos"], "n_pos", v["n_pos"])


if __name__ == "__main__":
    main()
