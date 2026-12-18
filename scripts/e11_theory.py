"""E11 analysis: finite-context reference vs observed structure gain on the CSBM
grid, efficiency gap, and the two-regime boundary.

Reads outputs/e11_csbm_grid.json (plus E2/E2c/E2b for the high-context anchor)
and writes outputs/e11_theory_v3.json, outputs/e11_theory_v3.md and the v3
figures fig7_v3_phase / fig8_v3_efficiency.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.stats import norm, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
D = 10.0


def A(C, m, rho=0.5):
    f = lambda z: norm.pdf(z) * norm.cdf((m - np.sqrt(rho) * z) / np.sqrt(1 - rho)) ** (C - 1)
    return quad(f, -12, 12, limit=300)[0]


def m2_feat(C, s, k):
    mu2 = s * s * D
    return mu2 ** 2 / (2 * mu2 + 2 * mu2 / k + 2 * D / k + D / k ** 2)


def m2_graph(C, s, k, h, dbar):
    mu2 = s * s * D
    alpha = (C * h - 1) / (C - 1)
    ae = (1 + dbar * alpha) / (1 + dbar)
    c = 1.0 / (1 + dbar)
    tau2 = (1.0 + dbar * (mu2 * (1 - alpha ** 2) + 1.0)) / (1 + dbar) ** 2
    M = np.array([[1.0, c], [c, tau2]])
    v = np.array([1.0, ae])
    D2 = 2 * mu2 * (v @ np.linalg.solve(M, v))
    phi = (2 * mu2) / (2 * mu2 + 2 * mu2 / k + 2 * D / k + D / k ** 2)
    return (D2 / 4.0) * phi


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    return [r for r in json.load(open(p, encoding="utf-8")) if "error" not in r]


def main():
    grid = load("e11_csbm_grid.json")
    dbar = grid[0]["n_edges"] / grid[0]["n_nodes"] - 1
    keys = sorted({(r["n_classes"], r["signal"], r["homophily"], r["k"]) for r in grid})
    recs = []
    for C, s, h, k in keys:
        def acc(m):
            v = [r["accuracy"] for r in grid if (r["n_classes"], r["signal"], r["homophily"], r["k"]) == (C, s, h, k) and r["method"] == m]
            return 100 * float(np.mean(v)) if v else None
        a, a0, mlp, lp = acc("Ephris"), acc("Ephris-noEdge"), acc("MLP"), acc("LP")
        if a is None or a0 is None:
            continue
        mf = np.sqrt(m2_feat(C, s, k))
        mg = np.sqrt(m2_graph(C, s, k, h, dbar))
        ref0, ref1 = 100 * A(C, mf), 100 * A(C, mg)
        rec = {"C": C, "s": s, "h": h, "k": k, "Ephris": round(a, 2), "noEdge": round(a0, 2),
               "MLP": None if mlp is None else round(mlp, 2), "LP": None if lp is None else round(lp, 2),
               "gain_obs": round(a - a0, 2), "gain_pred": round(ref1 - ref0, 2),
               "ref_feat": round(ref0, 2), "ref_graph": round(ref1, 2),
               "eg_feat": round(ref0 - a0, 2)}
        recs.append(rec)

    def stats(sel, y="gain_obs", p="gain_pred"):
        o = np.array([r[y] for r in sel]); q = np.array([r[p] for r in sel])
        if len(o) < 3:
            return None
        return {"n": int(len(o)), "spearman": round(float(spearmanr(o, q).correlation), 3),
                "mae": round(float(np.mean(np.abs(o - q))), 2),
                "bias": round(float(np.mean(q - o)), 2)}

    by_k = {}
    for k in sorted({r["k"] for r in recs}):
        by_k[str(k)] = stats([r for r in recs if r["k"] == k])
    by_C = {str(C): stats([r for r in recs if r["C"] == C]) for C in sorted({r["C"] for r in recs})}
    high = stats([r for r in recs if r["k"] >= 10])
    low = stats([r for r in recs if r["k"] <= 5])

    # efficiency gap vs k: EG_feat = ref_feat - noEdge, averaged over (C, h, s)
    eg = {}
    for k in sorted({r["k"] for r in recs}):
        eg[str(k)] = {str(C): round(float(np.mean([r["eg_feat"] for r in recs if r["k"] == k and r["C"] == C])), 2)
                      for C in sorted({r["C"] for r in recs})}
    # equivalent sample size: k_eff such that ref_feat(k_eff) = observed noEdge accuracy (mean over h,s)
    def keff(C, s, obs):
        f = lambda lk: 100 * A(C, np.sqrt(m2_feat(C, s, np.exp(lk)))) - obs
        try:
            from scipy.optimize import brentq
            return float(np.exp(brentq(f, np.log(1e-3), np.log(1e4), xtol=1e-3)))
        except Exception:
            return None
    eff = []
    for C in sorted({r["C"] for r in recs}):
        for sv in sorted({r["s"] for r in recs}):
            for k in sorted({r["k"] for r in recs}):
                sel = [r for r in recs if r["C"] == C and r["k"] == k and r["s"] == sv]
                if not sel:
                    continue
                obs = float(np.mean([r["noEdge"] for r in sel]))
                ke = keff(C, sv, obs)
                if ke is not None:
                    eff.append({"C": C, "s": sv, "k": k, "k_eff": round(ke, 2), "ratio": round(ke / k, 3)})
    out = {"dbar": round(dbar, 2), "records": recs, "by_k": by_k, "by_C": by_C,
           "high_k": high, "low_k": low, "eg_feat": eg, "efficiency": eff}
    with open(os.path.join(OUT, "e11_theory_v3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    lines = ["# E11: finite-context reference vs observed structure gain (CSBM grid)", "",
             f"dbar = {dbar:.2f} (mean neighbours excluding self-loops, incl. self-loop in the mean)", "",
             "## Gain prediction by k", "", "| k | n | Spearman | MAE (pp) | bias (pp) |", "|---|---|---|---|---|"]
    for k, st in by_k.items():
        lines.append(f"| {k} | {st['n']} | {st['spearman']} | {st['mae']} | {st['bias']} |")
    lines += ["", f"- high context (k>=10): {high}", f"- low context (k<=5): {low}", "",
              "## Efficiency gap EG = ref_feat - Ephris-noEdge (pp), by C and k", "",
              "| k | " + " | ".join(f"C={C}" for C in sorted({r['C'] for r in recs})) + " |",
              "|---|" + "---|" * len({r["C"] for r in recs})]
    for k, row in eg.items():
        lines.append(f"| {k} | " + " | ".join(str(row[C]) for C in sorted(row)) + " |")
    lines += ["", "## Equivalent sample size k_eff (feature-only, per C and s)", "",
              "| C | s | k | k_eff | k_eff/k |", "|---|---|---|---|---|"]
    for e in eff:
        lines.append(f"| {e['C']} | {e['s']} | {e['k']} | {e['k_eff']} | {e['ratio']} |")
    # high-k stats by C and by s
    lines += ["", "## High-context gain prediction (k>=10) by C and by s", "",
              "| group | n | Spearman | MAE (pp) | bias (pp) |", "|---|---|---|---|---|"]
    for C in sorted({r["C"] for r in recs}):
        st = stats([r for r in recs if r["k"] >= 10 and r["C"] == C])
        if st:
            lines.append(f"| C={C} | {st['n']} | {st['spearman']} | {st['mae']} | {st['bias']} |")
    for sv in sorted({r["s"] for r in recs}):
        st = stats([r for r in recs if r["k"] >= 10 and r["s"] == sv])
        if st:
            lines.append(f"| s={sv} | {st['n']} | {st['spearman']} | {st['mae']} | {st['bias']} |")
    out["high_by_C"] = {str(C): stats([r for r in recs if r["k"] >= 10 and r["C"] == C]) for C in sorted({r["C"] for r in recs})}
    out["high_by_s"] = {str(sv): stats([r for r in recs if r["k"] >= 10 and r["s"] == sv]) for sv in sorted({r["s"] for r in recs})}
    with open(os.path.join(OUT, "e11_theory_v3.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT, "e11_theory_v3.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # ---- figures ----
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    # fig7: phase diagram at C=7, s=0.5 (observed vs predicted)
    for C_show, s_show, name in [(7, 0.5, "fig7_v3_phase"), (5, 0.5, "fig7b_v3_phase_c5")]:
        sel = [r for r in recs if r["C"] == C_show and r["s"] == s_show]
        if not sel:
            continue
        hs = sorted({r["h"] for r in sel}); ks = sorted({r["k"] for r in sel})
        G = np.full((len(ks), len(hs)), np.nan); P = np.full_like(G, np.nan)
        for r in sel:
            i, j = ks.index(r["k"]), hs.index(r["h"])
            G[i, j] = r["gain_obs"]; P[i, j] = r["gain_pred"]
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
        for ax, M, ttl in [(axes[0], G, "Observed gain (pp)"), (axes[1], P, "Reference prediction (pp)")]:
            im = ax.imshow(M, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=60)
            ax.set_xticks(range(len(hs))); ax.set_xticklabels(hs)
            ax.set_yticks(range(len(ks))); ax.set_yticklabels(ks)
            ax.set_xlabel("homophily h"); ax.set_title(ttl)
            for i in range(len(ks)):
                for j in range(len(hs)):
                    if np.isfinite(M[i, j]):
                        ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6,
                                color="white" if M[i, j] < 35 else "black")
        axes[0].set_ylabel("context k (labels per class)")
        fig.subplots_adjust(left=0.09, right=0.85, wspace=0.08, top=0.9, bottom=0.18)
        cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
        cb.set_label("structure gain (pp)")
        fig.savefig(os.path.join(FIG, name + ".pdf")); fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
        plt.close(fig)

    # fig8: left predicted vs observed scatter; right efficiency gap vs k
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    ax = axes[0]
    for C_show, mk in zip(sorted({r["C"] for r in recs}), ["o", "s", "^", "d"]):
        sel = [r for r in recs if r["C"] == C_show]
        ax.scatter([r["gain_pred"] for r in sel], [r["gain_obs"] for r in sel],
                   s=[8 + 3 * r["k"] for r in sel], marker=mk, alpha=0.7, label=f"C = {C_show}")
    lim = [min(0, min(r["gain_pred"] for r in recs)) - 2, max(r["gain_obs"] for r in recs) + 3]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlabel("reference prediction (pp)"); ax.set_ylabel("observed gain (pp)")
    ax.set_title("Structure gain: prediction vs observation")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    ax = axes[1]
    for C_show, mk in zip(sorted({r["C"] for r in recs}), ["o", "s", "^", "d"]):
        ks = sorted({r["k"] for r in recs if r["C"] == C_show})
        vals = [np.mean([r["eg_feat"] for r in recs if r["C"] == C_show and r["k"] == k]) for k in ks]
        ax.plot(ks, vals, marker=mk, label=f"C = {C_show}")
    ax.set_xscale("log"); ax.set_xticks([1, 3, 5, 10, 20]); ax.set_xticklabels(["1", "3", "5", "10", "20"])
    ax.set_xlabel("context k (labels per class)"); ax.set_ylabel("efficiency gap (pp)")
    ax.set_title("In-context efficiency gap (ref - observed)")
    ax.legend(fontsize=6.5, frameon=False)
    fig.subplots_adjust(wspace=0.3, bottom=0.18)
    fig.savefig(os.path.join(FIG, "fig8_v3_efficiency.pdf")); fig.savefig(os.path.join(FIG, "fig8_v3_efficiency.png"), dpi=200)
    plt.close(fig)

    print("records", len(recs), "| high", high, "| low", low)
    print("by_k", json.dumps(by_k))


if __name__ == "__main__":
    main()
