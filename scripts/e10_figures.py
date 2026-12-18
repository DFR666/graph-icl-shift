"""E10 figures for the v2 manuscript (hardened baselines, seven graphs, F2R/F2R-CV)."""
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
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False})

GRAPHS7 = ["cora", "citeseer", "pubmed", "cornell", "texas", "wisconsin", "reed98"]
CORE4 = ["cora", "cornell", "texas", "wisconsin"]
COLORS = {"Ephris": "#1f77b4", "MLP": "#ff7f0e", "H2GCN": "#2ca02c", "GPRGNN": "#d62728",
          "SAGE": "#9467bd", "APPNP": "#8c564b", "GCN": "#e377c2", "GAT": "#7f7f7f",
          "LP": "#bcbd22", "GILT": "#17becf", "Ephris-75": "#aec7e8", "Ephris+F2": "#ffbb78",
          "Ephris+F2R": "#98df8a", "Ephris+F2R-CV": "#1f77b4"}


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def clean_acc(rows, ds, reg, m):
    v = [r["accuracy"] for r in rows if r["dataset"] == ds and r["regime"] == reg and r["method"] == m]
    return 100 * np.mean(v) if v else None


def fig1():
    e1, e6, e7 = load("e1_baselines.json"), load("e6_hardened_baselines.json"), load("e7_new_graphs.json")
    methods = ["Ephris", "MLP", "H2GCN", "GPRGNN", "SAGE", "APPNP"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7), sharey=True)
    x = np.arange(len(GRAPHS7))
    w = 0.13
    for ax, reg in zip(axes, ["high", "low"]):
        for i, m in enumerate(methods):
            vals = []
            for g in GRAPHS7:
                if g in ("citeseer", "pubmed"):
                    v = clean_acc(e7, g, reg, m)
                elif m == "Ephris":
                    v = clean_acc(e1, g, reg, m)
                else:
                    v = clean_acc(e6, g, reg, m)
                vals.append(v if v is not None else np.nan)
            ax.bar(x + (i - (len(methods) - 1) / 2) * w, vals, w, label=m, color=COLORS.get(m))
        ax.set_xticks(x)
        ax.set_xticklabels(GRAPHS7, rotation=20)
        ax.set_title(f"{reg} label budget")
        ax.set_ylim(20, 100)
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(wspace=0.08, top=0.80)
    save(fig, "fig1_v2_baselines")


def fig2():
    e2, e2c2, e2c5 = load("e2_synthetic.json"), load("e2c_c2.json"), load("e2c_c5.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axes[0]
    hs = [0.1, 0.3, 0.5, 0.7, 0.9]
    for m, mk in [("Ephris", "o"), ("Ephris-noEdge", "s"), ("MLP", "^"), ("SAGE", "d")]:
        v = [100 * np.mean([r["accuracy"] for r in e2 if r["n_classes"] == 3 and r["signal"] == 0.5
                            and r["regime"] == "high" and r["homophily"] == h and r["method"] == m])
             for h in hs]
        ax.plot(hs, v, marker=mk, label=m, color=COLORS.get(m))
    ax.axvline(1 / 3, color="k", ls=":", lw=1)
    ax.text(0.335, 78, "h = 1/C", fontsize=7)
    ax.set_xlabel("Homophily h")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("CSBM, C = 3, s = 0.5, high budget")
    ax.legend(fontsize=7, frameon=False)
    ax = axes[1]
    for rows, C, mk in [(e2, 3, "o"), (e2c2, 2, "s"), (e2c5, 5, "^")]:
        hs2 = sorted({r["homophily"] for r in rows if r.get("signal", 0.5) == 0.5 and r.get("regime", "high") == "high"})
        xs, ys = [], []
        for h in hs2:
            a = 100 * np.mean([r["accuracy"] for r in rows if r.get("signal", 0.5) == 0.5 and r.get("regime", "high") == "high"
                               and r["homophily"] == h and r["method"] == "Ephris"])
            b = 100 * np.mean([r["accuracy"] for r in rows if r.get("signal", 0.5) == 0.5 and r.get("regime", "high") == "high"
                               and r["homophily"] == h and r["method"] == "Ephris-noEdge"])
            xs.append(abs((C * h - 1) / (C - 1)))
            ys.append(a - b)
        ax.scatter(xs, ys, marker=mk, label=f"C = {C}", color=COLORS.get("Ephris") if C == 3 else None)
    ax.set_xlabel("|C h - 1| / (C - 1)")
    ax.set_ylabel("Structure gain (pp)")
    ax.set_title("Gain vs discriminant")
    ax.legend(fontsize=7, frameon=False)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig2_v2_csbm")


def fig3():
    e3 = load("e3_shift.json")
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.1), sharey=True)
    hs = [0.7, 0.5, 0.3, 0.2]
    for ax, g in zip(axes, ["cora", "cornell", "texas", "wisconsin", "reed98"]):
        for m in ["Ephris", "SAGE", "GCN", "MLP"]:
            v = []
            for h in hs:
                lv = f"h{h}"
                x = [r["accuracy"] for r in e3 if r["dataset"] == g and r["shift"] == "homophily"
                     and r["level"] == lv and r["method"] == m]
                v.append(100 * np.mean(x))
            ax.plot(hs, v, marker="o", label=m, color=COLORS.get(m))
        ax.invert_xaxis()
        ax.set_title(g)
        ax.set_xlabel("target h")
    axes[0].set_ylabel("Accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(wspace=0.15, top=0.80, bottom=0.22)
    save(fig, "fig3_v2_homophily")


def fig4():
    e3, e6b = load("e3_shift.json"), load("e6b_shift_baselines.json")
    fams = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]
    methods = ["Ephris", "H2GCN", "GPRGNN", "SAGE", "MLP", "APPNP"]
    clean = {g: np.mean([r["accuracy"] for r in e3 if r["dataset"] == g and r["shift"] == "clean"
                         and r["method"] == "Ephris"]) for g in CORE4}
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = np.arange(len(fams))
    w = 0.13
    for i, m in enumerate(methods):
        src = e3 if m == "Ephris" else e6b
        gaps = []
        for f in fams:
            cells = sorted({(r["dataset"], r["shift"], r["level"]) for r in e6b if r["shift"] == f})
            vals = []
            for c in cells:
                a = [r["accuracy"] for r in src if (r["dataset"], r["shift"], r["level"]) == c and r["method"] == m]
                if a:
                    vals.append(100 * (clean[c[0]] - np.mean(a)))
            gaps.append(np.mean(vals))
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, gaps, w, label=m, color=COLORS.get(m))
    ax.set_xticks(x)
    ax.set_xticklabels(["homophily", "feature noise", "query prior", "context imbalance", "degree", "budget"],
                       rotation=12, ha="right")
    ax.set_ylabel("Mean OOD gap (pp)")
    ax.axhline(0, color="k", lw=0.8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.995))
    fig.subplots_adjust(top=0.80, bottom=0.22)
    save(fig, "fig4_v2_shift_families")


def fig5():
    e3, nc, e3g = load("e3_shift.json"), load("e3c_noise_control.json"), load("e3_gilt.json")
    levels = ["none", "snr20", "snr10", "snr5", "snr2"]
    xs = [0, 1, 2, 3, 4]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for kind in ["GCN", "SAGE", "MLP"]:
        for tr, ls in [("L1", "-"), ("l2", "--"), ("zscore", ":"), ("pca", "-.")]:
            vals = []
            for lv in levels:
                if tr == "L1":
                    if lv == "none":
                        v = [r["accuracy"] for r in e3 if r["dataset"] == "cora" and r["shift"] == "clean" and r["method"] == kind]
                    else:
                        v = [r["accuracy"] for r in e3 if r["dataset"] == "cora" and r["shift"] == "feature_noise"
                             and r["level"] == lv and r["method"] == kind]
                else:
                    m = f"{kind}-{tr}"
                    v = [r["accuracy"] for r in nc if r["dataset"] == "cora" and r["method"] == m
                         and ((r["level"] == lv) if lv != "none" else r["shift"] == "clean")]
                vals.append(100 * np.mean(v))
            ax.plot(xs, vals, ls, marker="o", ms=3, label=f"{kind}-{tr}", color=COLORS.get(kind), alpha=0.85)
    for m, src, c in [("Ephris", e3, "k"), ("GILT", e3g, "gray")]:
        vals = []
        for lv in levels:
            if lv == "none":
                v = [r["accuracy"] for r in src if r["dataset"] == "cora" and r["shift"] == "clean" and r["method"] == m]
            else:
                v = [r["accuracy"] for r in src if r["dataset"] == "cora" and r["shift"] == "feature_noise"
                     and r["level"] == lv and r["method"] == m]
            vals.append(100 * np.mean(v))
        ax.plot(xs, vals, "-", marker="s", ms=4, lw=2, label=m, color=c)
    ax.set_xticks(xs)
    ax.set_xticklabels(["clean", "20 dB", "10 dB", "5 dB", "2 dB"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cora: input normalization and feature noise")
    ax.legend(ncol=2, fontsize=6.5, frameon=False)
    save(fig, "fig5_v2_noise_control")


def fig6():
    e4, e8, e8b = load("e4_fixes.json"), load("e8_f2r.json"), load("e8b_f2rcv.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axes[0]
    levels = ["k3", "k5"]
    methods = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R-CV"]
    x = np.arange(len(levels))
    w = 0.16
    for i, m in enumerate(methods):
        vals = []
        for lv in levels:
            rows = e8 + e8b
            v = [r["accuracy"] for r in rows if r["dataset"] == "cora" and r["shift"] == "budget"
                 and r["level"] == lv and r["method"] == m]
            vals.append(100 * np.mean(v))
        ax.bar(x + (i - 2) * w, vals, w, label=m, color=COLORS.get(m))
    ax.set_xticks(x)
    ax.set_xticklabels(["k = 3", "k = 5"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Cora low-budget regime")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    ax = axes[1]
    # F3 relative ECE change vs matched control Ephris-75 across shifted cells
    keys = sorted({(r["dataset"], r["shift"], r["level"], r["seed"]) for r in e4 if r["shift"] != "clean"})
    rel = []
    for k in keys:
        a = [r for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris+F3"]
        b = [r for r in e4 if (r["dataset"], r["shift"], r["level"], r["seed"]) == k and r["method"] == "Ephris-75"]
        if a and b and b[0]["ece"] > 1e-9:
            rel.append(100 * (a[0]["ece"] - b[0]["ece"]) / b[0]["ece"])
    rel = np.clip(np.array(rel), -60, 60)
    axes[1].hist(rel, bins=20, color="#9467bd")
    axes[1].axvline(0, color="k", lw=0.8)
    axes[1].set_xlabel("F3 ECE change vs matched control (%)")
    axes[1].set_ylabel("Cells")
    axes[1].set_title("F3 calibration effect (clipped at ±60%)")
    fig.subplots_adjust(wspace=0.3)
    save(fig, "fig6_v2_fixes")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
    print("figures written to", FIG)
