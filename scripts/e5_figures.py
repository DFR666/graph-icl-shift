"""E5 figures: regenerate all paper figures from the saved JSON results."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
})
COLORS = {"Ephris": "#1f77b4", "GILT": "#9467bd", "GCN": "#d62728", "SAGE": "#2ca02c",
          "APPNP": "#ff7f0e", "LP": "#8c564b", "MLP": "#7f7f7f"}
MARKERS = {"Ephris": "o", "GILT": "P", "GCN": "s", "SAGE": "^", "APPNP": "v", "LP": "D", "MLP": "x"}


def load(name):
    return [r for r in json.load(open(os.path.join(OUT, name), encoding="utf-8")) if "error" not in r]


def mean(v):
    return float(np.mean(v)) if v else float("nan")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)
    print("saved", name)


def fig_e1():
    rows = load("e1_baselines.json") + load("e1b_gilt.json")
    ds_list = ["cora", "cornell", "texas", "wisconsin", "reed98"]
    methods = ["Ephris", "GILT", "GCN", "SAGE", "APPNP", "MLP"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    for ax, regime in zip(axes, ["high", "low"]):
        x = np.arange(len(ds_list))
        width = 0.8 / len(methods)
        for i, m in enumerate(methods):
            vals = []
            for ds in ds_list:
                v = [r["accuracy"] for r in rows if r["dataset"] == ds and r["regime"] == regime and r["method"] == m]
                vals.append(100 * mean(v) if v else np.nan)
            ax.bar(x + (i - (len(methods) - 1) / 2) * width, vals, width, label=m,
                   color=COLORS[m], edgecolor="white", linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(ds_list)
        ax.set_title(f"{regime} label budget", pad=6)
        ax.set_ylabel("Accuracy (%)" if regime == "high" else "")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.10, wspace=0.10)
    save(fig, "fig1_e1_baselines")


def fig_e2():
    e2 = load("e2_synthetic.json")
    sub = [r for r in e2 if abs(r["signal"] - 0.5) < 1e-9 and r["regime"] == "high"]
    hs = sorted({r["homophily"] for r in sub})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    ax = axes[0]
    for m in ["Ephris", "Ephris-noEdge", "SAGE", "MLP"]:
        ys = [100 * mean([r["accuracy"] for r in sub if r["homophily"] == h and r["method"] == m]) for h in hs]
        ax.plot(hs, ys, marker=MARKERS.get(m, "o"), label=m, color=COLORS.get(m, "#444444"))
    ax.axvline(1 / 3, color="gray", ls=":", lw=1)
    ax.text(1 / 3 + 0.012, 99.0, "h = 1/C", color="gray", fontsize=8, va="top")
    ax.set_xlabel("Edge homophily h")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("CSBM (C=3, s=0.5, high budget)", pad=22)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=4,
              borderaxespad=0.3, fontsize=7.5)

    ax = axes[1]
    pts = []
    for c, fname, marker in [(3, "e2_synthetic.json", "o"), (2, "e2c_c2.json", "s"), (5, "e2c_c5.json", "^")]:
        rows = load(fname)
        rows = [r for r in rows if abs(r["signal"] - 0.5) < 1e-9 and r["regime"] == "high"]
        for h in sorted({r["homophily"] for r in rows}):
            e = [r["accuracy"] for r in rows if r["homophily"] == h and r["method"] == "Ephris"]
            ne = [r["accuracy"] for r in rows if r["homophily"] == h and r["method"] == "Ephris-noEdge"]
            if e and ne:
                disc = abs(c * h - 1) / (c - 1)
                pts.append((disc, 100 * (mean(e) - mean(ne)), c))
                ax.scatter(disc, 100 * (mean(e) - mean(ne)), marker=marker, s=28,
                           color={2: "#2ca02c", 3: "#1f77b4", 5: "#d62728"}[c],
                           label=f"C={c}" if (disc, c) not in [(p[0], p[2]) for p in pts[:-1]] else None)
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    k, b = np.polyfit(xs, ys, 1)
    grid = np.linspace(0, 1, 50)
    ax.plot(grid, k * grid + b, color="black", ls="--", lw=1, label="linear fit")
    ax.set_xlabel("|C h - 1| / (C - 1)")
    ax.set_ylabel("Structure gain (pp)")
    ax.set_title("Structure gain vs discriminant magnitude")
    ax.grid(alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), frameon=False, loc="upper left")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.17, wspace=0.28)
    save(fig, "fig2_e2_mechanism")


def fig_e3_homophily():
    e3 = load("e3_shift.json") + load("e3_gilt.json")
    ds_list = ["cora", "cornell", "texas", "wisconsin", "reed98"]
    methods = ["Ephris", "GILT", "GCN", "SAGE", "MLP"]
    fig, axes = plt.subplots(1, len(ds_list), figsize=(13.0, 2.8), sharey=False)
    for ax, ds in zip(axes, ds_list):
        clean = {m: mean([r["accuracy"] for r in e3 if r["dataset"] == ds and r["shift"] == "clean" and r["method"] == m])
                 for m in methods}
        for m in methods:
            xs, ys = [], []
            for lv in ["h0.2", "h0.3", "h0.5", "h0.7"]:
                v = [r["accuracy"] for r in e3 if r["dataset"] == ds and r["shift"] == "homophily"
                     and r["level"] == lv and r["method"] == m]
                if v:
                    xs.append(float(np.mean([r["edge_homophily"] for r in e3 if r["dataset"] == ds
                                             and r["shift"] == "homophily" and r["level"] == lv
                                             and r["method"] == m])))
                    ys.append(100 * mean(v))
            if xs:
                ax.plot(xs, ys, marker=MARKERS[m], ms=4, color=COLORS[m], label=m)
                ax.axhline(100 * clean[m], color=COLORS[m], ls=":", lw=0.8, alpha=0.6)
        ax.set_title(ds, pad=4)
        ax.set_xlabel("target h")
        ax.grid(alpha=0.25)
        ax.set_xlim(0.15, 0.75)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(left=0.045, right=0.995, top=0.84, bottom=0.15, wspace=0.26)
    save(fig, "fig3_e3_homophily_sweep")


def fig_e3_robustness():
    e3 = load("e3_shift.json") + load("e3_gilt.json")
    core = ["cora", "cornell", "texas", "wisconsin"]
    fams = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]
    methods = ["Ephris", "GILT", "SAGE", "GCN", "APPNP", "MLP", "LP"]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    x = np.arange(len(fams))
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        gaps = []
        for fam in fams:
            levels = sorted({r["level"] for r in e3 if r["shift"] == fam})
            gs = []
            for ds in core:
                clean = mean([r["accuracy"] for r in e3 if r["dataset"] == ds and r["shift"] == "clean" and r["method"] == m])
                for lv in levels:
                    v = [r["accuracy"] for r in e3 if r["dataset"] == ds and r["shift"] == fam
                         and r["level"] == lv and r["method"] == m]
                    if v:
                        gs.append(100 * (clean - mean(v)))
            gaps.append(mean(gs))
        ax.bar(x + (i - (len(methods) - 1) / 2) * width, gaps, width, label=m,
               color=COLORS[m], edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", "\n") for f in fams])
    ax.set_ylabel("Mean OOD gap (pp)")
    ax.set_title("Structure-shift degradation (Cora + WebKB, positive = worse)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncol=4, frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig4_e3_robustness")


def fig_e3c_noise():
    e3 = load("e3_shift.json")
    gilt = load("e3_gilt.json")
    ctrl = load("e3c_noise_control.json")
    levels = ["clean", "snr20", "snr10", "snr5", "snr2"]
    labels = ["clean", "20", "10", "5", "2"]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    series = [("Ephris", "Ephris (raw)", "#1f77b4", "o", e3, None),
              ("GILT", "GILT (PCA+BN)", "#9467bd", "P", gilt, None),
              ("GCN", "GCN-L1", "#d62728", "s", e3, None),
              ("GCN-l2", "GCN-L2", "#d62728", "^", ctrl, None),
              ("SAGE", "SAGE-L1", "#2ca02c", "s", e3, None),
              ("SAGE-l2", "SAGE-L2", "#2ca02c", "^", ctrl, None)]
    for m, label, color, marker, src, _ in series:
        ys = []
        for lv in levels:
            if src is ctrl:
                v = [r["accuracy"] for r in src if r["dataset"] == "cora" and r["level"] == lv and r["method"] == m]
            else:
                key = ("clean", "none") if lv == "clean" else ("feature_noise", lv)
                v = [r["accuracy"] for r in src if r["dataset"] == "cora" and r["shift"] == key[0]
                     and r["level"] == key[1] and r["method"] == m]
            ys.append(100 * mean(v))
        ax.plot(range(len(levels)), ys, marker=marker, ms=4, color=color, label=label,
                ls="-" if "L2" not in label else "--")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Feature noise SNR (dB)")
    ax.set_ylabel("Cora accuracy (%)")
    ax.set_title("Feature noise: input normalization control")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, "fig5_e3c_noise_control")


def fig_e4():
    e4 = load("e4_fixes.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.4))
    ax = axes[0]
    levels = ["k3", "k5", "k10"]
    methods = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2+F3"]
    x = np.arange(len(levels))
    width = 0.8 / len(methods)
    colors = ["#1f77b4", "#9ecae1", "#d62728", "#ff9896"]
    for i, (m, c) in enumerate(zip(methods, colors)):
        vals = [100 * mean([r["accuracy"] for r in e4 if r["dataset"] == "cora" and r["shift"] == "budget"
                            and r["level"] == lv and r["method"] == m]) for lv in levels]
        ax.bar(x + (i - 1.5) * width, vals, width, label=m, color=c, edgecolor="white", linewidth=0.3)
    ax.set_xticks(x)
    ax.set_xticklabels(["k=3", "k=5", "k=10"])
    ax.set_ylabel("Cora accuracy (%)")
    ax.set_title("Low-budget failure regime")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    keys = sorted({(r["dataset"], r["shift"], r["level"]) for r in e4 if r["shift"] != "clean"})
    rel = []
    for ds, sh, lv in keys:
        a = mean([r["ece"] for r in e4 if r["dataset"] == ds and r["shift"] == sh and r["level"] == lv and r["method"] == "Ephris+F3"])
        b = mean([r["ece"] for r in e4 if r["dataset"] == ds and r["shift"] == sh and r["level"] == lv and r["method"] == "Ephris-75"])
        rel.append(100 * (a - b) / b)
    rel = np.array(rel)
    lo, hi = -60.0, 60.0
    off = int((rel > hi).sum())
    in_range = rel[rel <= hi]
    ax.hist(in_range, bins=np.linspace(lo, hi, 21), color="#6baed6", edgecolor="white")
    ax.axvline(-20, color="#d62728", ls="--", lw=1, label="-20% threshold")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(lo, hi)
    n_drop = int((rel <= -20).sum())
    title = f"F3 calibration effect ({n_drop}/{len(rel)} cells <= -20%)"
    if off:
        title += f"\n+{off} cell at +{rel.max():.0f}% (WebKB k=3) off-scale"
    ax.set_xlabel("ECE change of F3 vs Ephris-75 (%, clipped to [-60, 60])")
    ax.set_ylabel("Number of graph x config cells")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "fig6_e4_fixes")


if __name__ == "__main__":
    fig_e1()
    fig_e2()
    fig_e3_homophily()
    fig_e3_robustness()
    fig_e3c_noise()
    fig_e4()
