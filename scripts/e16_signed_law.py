"""E16: signed finite-context law on the E11 CSBM grid.

Inputs: outputs/e11_theory_v3.json (200 design cells, means over three seeds).
Outputs:
  outputs/e16_signed_law.json / .md
  outputs/figures/fig10_v4_boundary.pdf / .png

Contents
  1. Harm table: gain sign by sign(alpha) and context regime (k <= 5, k >= 10).
  2. Linear sign boundary k* = k0 - slope * alpha fitted by maximizing sign
     agreement; sign accuracy overall and on non-trivial cells (|gain| >= 2 pp);
     transfer across signal scale and across C.
  3. Effective-weight inversion: for each cell, the propagation weight b_hat
     that reproduces the observed Ephris accuracy under the plug-in reference
     with representation x + b * x_bar; compared with the sign-adaptive optimum
     b* = (alpha - c) / (tau^2 - alpha c).
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
D = 10.0
DBAR = 20.05

_zq, _wq = hermegauss(80)
_wq = _wq / np.sqrt(2 * np.pi)
_MGRID = np.linspace(0.0, 10.0, 2001)
_TAB = {}
for _C in (2, 3, 5, 7):
    _t = (_MGRID[:, None] - np.sqrt(0.5) * _zq[None, :]) / np.sqrt(0.5)
    _TAB[_C] = (_wq[None, :] * (norm.cdf(_t) ** (_C - 1))).sum(1) * 100.0


def A(C, m):
    return float(np.interp(m, _MGRID, _TAB[C], left=0.0, right=100.0))


def pars(C, s, h):
    mu2 = s * s * D
    a = (C * h - 1.0) / (C - 1.0)
    c = 1.0 / (1.0 + DBAR)
    tau2 = (1.0 + DBAR * (mu2 * (1.0 - a * a) + 1.0)) / (1.0 + DBAR) ** 2
    return mu2, a, c, tau2


def m_of(C, s, k, h, b):
    mu2, a, c, tau2 = pars(C, s, h)
    g = 1.0 + b * a
    s2 = 1.0 + b * b * tau2 + 2.0 * b * c
    V = 2 * g * g * s2 * mu2 * (1.0 + 1.0 / k) + 2 * D * s2 * s2 / k + D * s2 * s2 / k ** 2
    return math.sqrt(g ** 4 * mu2 ** 2 / V)


def bstar(C, s, h):
    mu2, a, c, tau2 = pars(C, s, h)
    return (a - c) / (tau2 - a * c)


def sgn(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)


def main():
    grid = [r for r in json.load(open(os.path.join(OUT, "e11_theory_v3.json"), encoding="utf-8"))["records"]]
    for r in grid:
        r["alpha"] = (r["C"] * r["h"] - 1.0) / (r["C"] - 1.0)

    # 1. harm table
    def cell(sel):
        g = [r for r in grid if sel(r)]
        o = np.array([r["gain_obs"] for r in g])
        p = np.array([r["gain_pred"] for r in g])
        return {"n": int(len(g)), "mean_obs": round(float(o.mean()), 2),
                "neg_frac": round(float((o < 0).mean()), 3),
                "pred_neg": int((p < 0).sum()),
                "sign_agree": int((np.sign(o) == np.sign(p)).sum())}

    harm = {}
    for a_lab, a_sel in [("alpha_neg", lambda r: r["alpha"] < 0), ("alpha_pos", lambda r: r["alpha"] > 0)]:
        for k_lab, k_sel in [("low", lambda r: r["k"] <= 5), ("high", lambda r: r["k"] >= 10)]:
            harm[f"{a_lab}_{k_lab}"] = cell(lambda r, a_sel=a_sel, k_sel=k_sel: a_sel(r) and k_sel(r))

    # 2. linear sign boundary
    obs = np.array([r["gain_obs"] for r in grid])
    alpha = np.array([r["alpha"] for r in grid])
    k = np.array([r["k"] for r in grid], float)
    s = np.array([r["s"] for r in grid])
    C = np.array([r["C"] for r in grid])
    mask_big = np.abs(obs) >= 2.0

    def sign_acc(k0, slope, mask):
        ps = np.where(k > k0 - slope * alpha, 1, -1)
        return int((np.sign(obs[mask]) == ps[mask]).sum())

    best = None
    for k0 in np.arange(2.0, 6.01, 0.25):
        for slope in np.arange(0.0, 5.01, 0.25):
            a = sign_acc(k0, slope, np.ones(len(grid), bool))
            if best is None or a > best[0]:
                best = (a, float(k0), float(slope))
    acc_all, k0, slope = best
    pred_sign = np.where(k > k0 - slope * alpha, 1, -1)
    boundary = {
        "k0": k0, "slope": slope,
        "sign_accuracy": int(acc_all), "n": int(len(grid)),
        "sign_accuracy_big": int((np.sign(obs[mask_big]) == pred_sign[mask_big]).sum()),
        "n_big": int(mask_big.sum()),
        "by_s": {}, "by_C": {},
    }
    for sv in (0.5, 1.0):
        m = s == sv
        boundary["by_s"][str(sv)] = {"n": int(m.sum()),
                                     "acc": int((np.sign(obs[m]) == pred_sign[m]).sum())}
    for cv in (2, 3, 5, 7):
        m = C == cv
        boundary["by_C"][str(cv)] = {"n": int(m.sum()),
                                     "acc": int((np.sign(obs[m]) == pred_sign[m]).sum())}

    def fit_subset(mask):
        bb = None
        for kk in np.arange(2.0, 6.01, 0.25):
            for ss in np.arange(0.0, 5.01, 0.25):
                a = sign_acc(kk, ss, mask)
                if bb is None or a > bb[0]:
                    bb = (a, float(kk), float(ss))
        return {"n": int(mask.sum()), "acc": int(bb[0]), "k0": bb[1], "slope": bb[2],
                "test_acc": int(sign_acc(bb[1], bb[2], ~mask)), "test_n": int((~mask).sum())}

    transfer = {"fit_s05_test_s10": fit_subset(s == 0.5),
                "fit_s10_test_s05": fit_subset(s == 1.0),
                "fit_C23_test_C57": fit_subset((C == 2) | (C == 3)),
                "fit_C57_test_C23": fit_subset((C == 5) | (C == 7))}

    # 3. effective-weight inversion
    bs = np.linspace(-30.0, 30.0, 601)
    inv = []
    for r in grid:
        Cv, sv, kv, hv = r["C"], r["s"], r["k"], r["h"]
        bstar_v = bstar(Cv, sv, hv)
        acc_grid = np.array([A(Cv, m_of(Cv, sv, kv, hv, b)) for b in bs])
        f = acc_grid - r["Ephris"]
        roots = []
        for i in range(len(bs) - 1):
            if f[i] == 0:
                roots.append(float(bs[i]))
            elif f[i] * f[i + 1] < 0:
                try:
                    roots.append(float(brentq(lambda b: A(Cv, m_of(Cv, sv, kv, hv, b)) - r["Ephris"], bs[i], bs[i + 1])))
                except Exception:
                    pass
        bhat = min(roots, key=lambda x: abs(x - bstar_v)) if roots else None
        inv.append({"C": Cv, "s": sv, "k": kv, "h": hv, "alpha": round(r["alpha"], 4),
                    "bstar": round(float(bstar_v), 3),
                    "bhat": None if bhat is None else round(bhat, 3)})

    inv_summary = {}
    for lab, sel in [("alpha_neg", lambda r: r["alpha"] < 0), ("alpha_pos", lambda r: r["alpha"] > 0)]:
        inv_summary[lab] = {}
        for kv in (1, 3, 5, 10, 20):
            v = [x for x in inv if sel(x) and x["k"] == kv and x["bhat"] is not None]
            if v:
                inv_summary[lab][str(kv)] = {
                    "n": len(v),
                    "mean_bhat": round(float(np.mean([x["bhat"] for x in v])), 2),
                    "mean_bstar": round(float(np.mean([x["bstar"] for x in v])), 2),
                }

    out = {"harm": harm, "boundary": boundary, "transfer": transfer,
           "inversion": inv, "inversion_summary": inv_summary}
    with open(os.path.join(OUT, "e16_signed_law.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # markdown summary
    lines = ["# E16: signed finite-context law (CSBM grid, 200 cells)", "",
             "## Harm table", "", "| region | n | mean gain (pp) | negative | predicted negative | sign agree |",
             "|---|---|---|---|---|---|"]
    for key, v in harm.items():
        lines.append(f"| {key} | {v['n']} | {v['mean_obs']} | {v['neg_frac']} | {v['pred_neg']} | {v['sign_agree']} |")
    lines += ["", "## Linear sign boundary k* = k0 - slope * alpha", "",
              f"- best fit: k0 = {k0}, slope = {slope}",
              f"- sign accuracy: {acc_all}/{len(grid)}; on |gain| >= 2 pp: {boundary['sign_accuracy_big']}/{boundary['n_big']}",
              f"- by s: {boundary['by_s']}", f"- by C: {boundary['by_C']}",
              "", "### Transfer", "", "| fit on | train acc | test acc | k0 | slope |", "|---|---|---|---|---|"]
    for key, v in transfer.items():
        lines.append(f"| {key} | {v['acc']}/{v['n']} | {v['test_acc']}/{v['test_n']} | {v['k0']} | {v['slope']} |")
    lines += ["", "## Effective weight inversion", "", "| region | k | n | mean b_hat | mean b* |", "|---|---|---|---|---|"]
    for lab, rows in inv_summary.items():
        for kv, v in rows.items():
            lines.append(f"| {lab} | {kv} | {v['n']} | {v['mean_bhat']} | {v['mean_bstar']} |")
    with open(os.path.join(OUT, "e16_signed_law.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # figure: phase diagram + inversion
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.0))
    ax = axes[0]
    pos = obs > 0
    ax.scatter(alpha[pos], k[pos], s=34, marker="o", facecolors="#d62728", edgecolors="k", linewidths=0.4, label="gain > 0")
    ax.scatter(alpha[~pos], k[~pos], s=34, marker="s", facecolors="#1f77b4", edgecolors="k", linewidths=0.4, label="gain < 0")
    xs = np.linspace(-1.0, 1.0, 100)
    ax.plot(xs, k0 - slope * xs, "k--", lw=1.2, label=f"k = {k0:g} - {slope:g} alpha")
    ax.axvline(0.0, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("discriminant alpha = (C h - 1)/(C - 1)")
    ax.set_ylabel("context k (labels per class)")
    ax.set_yscale("log")
    ax.set_yticks([1, 3, 5, 10, 20])
    ax.set_yticklabels(["1", "3", "5", "10", "20"])
    ax.set_title("(a) sign of the observed structure gain")
    ax.legend(fontsize=6.3, frameon=False, loc="center", bbox_to_anchor=(0.5, 0.865), ncol=3, handletextpad=0.3, columnspacing=0.7)
    ax = axes[1]
    for lab, col, mk in [("alpha_neg", "#1f77b4", "s"), ("alpha_pos", "#d62728", "o")]:
        ks = [1, 3, 5, 10, 20]
        bh = [inv_summary[lab].get(str(kk), {}).get("mean_bhat", np.nan) for kk in ks]
        bs_ = [inv_summary[lab].get(str(kk), {}).get("mean_bstar", np.nan) for kk in ks]
        ax.plot(ks, bh, mk + "-", color=col, label=f"inferred b_hat, {lab.replace('_', ' ')}")
        ax.plot(ks, bs_, "--", color=col, lw=1.0, label=f"optimum b*, {lab.replace('_', ' ')}")
    ax.axhline(0.0, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 10, 20])
    ax.set_xticklabels(["1", "3", "5", "10", "20"])
    ax.set_xlabel("context k (labels per class)")
    ax.set_ylabel("effective neighbour weight b")
    ax.set_title("(b) inferred weight vs sign-adaptive optimum")
    ax.legend(fontsize=6.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig10_v4_boundary.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIG, "fig10_v4_boundary.png"), dpi=200, bbox_inches="tight")
    print("wrote e16_signed_law.json/.md and fig10_v4_boundary")
    print(json.dumps({"harm": harm, "boundary": {kk: boundary[kk] for kk in ("k0", "slope", "sign_accuracy", "sign_accuracy_big", "n_big")}}, indent=1))


if __name__ == "__main__":
    main()
