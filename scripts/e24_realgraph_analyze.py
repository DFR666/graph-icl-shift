"""E24: signed-boundary test on real graphs.

Question: does the finite-context boundary of Proposition 5, k* = 3.75 - 3.25 alpha
(Eq. 3 of THEORY_V4.md), predict the sign of the graph-context gain on real graphs?

Design: six real graphs (cora, citeseer, pubmed, cornell, texas, wisconsin) at five
context budgets k in {1, 3, 5, 10, 20} per class.  The gain of a cell is

    gain = accuracy(Ephris, edges) - accuracy(Ephris, noEdge),

i.e. the value of the graph structure to the prior-locked in-context predictor,
which is the quantity the boundary is about.  The boundary predicts gain < 0 iff
k <= k*(alpha) with alpha = (C h - 1) / (C - 1) from the graph's class count and
edge homophily.  Cells at k = 3, 5 come from E14 (`outputs/e14_abstain.json`),
cells at k = 1, 10, 20 from `outputs/e24_realgraph_boundary.json`.

Outputs: outputs/e24_realgraph_boundary_stats.json and .md.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
K0, S = 3.75, 3.25
LEVEL_K = {"k1": 1, "k3": 3, "k5": 5, "k10": 10, "k20": 20}


def main():
    import glob
    rows = []
    files = [os.path.join(OUT, "e14_abstain.json")]
    files += sorted(p for p in glob.glob(os.path.join(OUT, "e24_realgraph_boundary*.json"))
                    if not p.endswith("_stats.json"))
    for p in files:
        if os.path.exists(p):
            rows.extend(e1.load_results(p))
    rows = [r for r in rows if "error" not in r and r.get("method") in ("Ephris", "Ephris-noEdge", "LP")]
    stats = json.load(open(os.path.join(OUT, "dataset_stats.json")))

    datasets = sorted({r["dataset"] for r in rows})
    cells = []
    for name in datasets:
        C = stats[name]["classes"]
        h = stats[name]["homophily"]
        alpha = (C * h - 1.0) / (C - 1.0)
        k_star = K0 - S * alpha
        levels = sorted({r["level"] for r in rows if r["dataset"] == name},
                        key=lambda s: LEVEL_K[s])
        for level in levels:
            k = LEVEL_K[level]
            sub = [r for r in rows if r["dataset"] == name and r["level"] == level]
            seeds = sorted({r["seed"] for r in sub})
            acc = {}
            for m in ("Ephris", "Ephris-noEdge", "LP"):
                v = [r["accuracy"] for r in sub if r["method"] == m]
                acc[m] = float(np.mean(v)) * 100 if v else None
            gs = []
            for s in seeds:
                a = [r["accuracy"] for r in sub if r["method"] == "Ephris" and r["seed"] == s]
                b = [r["accuracy"] for r in sub if r["method"] == "Ephris-noEdge" and r["seed"] == s]
                if a and b:
                    gs.append((a[0] - b[0]) * 100)
            gain = float(np.mean(gs)) if gs else None
            pred_neg = bool(k <= k_star)
            cells.append({
                "dataset": name, "level": level, "k": k, "n_seeds": len(seeds),
                "classes": C, "homophily": round(float(h), 4),
                "alpha": round(alpha, 4), "k_star": round(k_star, 3),
                "pred_neg": pred_neg, "gain_pp": round(gain, 3) if gain is not None else None,
                "gain_seed_sd": round(float(np.std(gs, ddof=1)), 3) if len(gs) > 1 else None,
                "seed_neg_frac": round(float(np.mean([g < 0 for g in gs])), 3),
                "seeds": [round(g, 3) for g in gs],
                "acc_Ephris": round(acc["Ephris"], 3) if acc["Ephris"] is not None else None,
                "acc_noEdge": round(acc["Ephris-noEdge"], 3) if acc["Ephris-noEdge"] is not None else None,
                "acc_LP": round(acc["LP"], 3) if acc["LP"] is not None else None,
                "h_feat": round(float(np.mean([r.get("h_feat", np.nan) for r in sub])), 3),
            })

    def conf(pred, obs):
        tp = sum(p and o for p, o in zip(pred, obs))
        fn = sum((not p) and o for p, o in zip(pred, obs))
        fp = sum(p and (not o) for p, o in zip(pred, obs))
        tn = sum((not p) and (not o) for p, o in zip(pred, obs))
        rec = tp / (tp + fn) if tp + fn else None
        spec = tn / (tn + fp) if tn + fp else None
        bal = 0.5 * (rec + spec) if rec is not None and spec is not None else None
        den = ((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        mcc = ((tp * tn - fp * fn) / den) if den else None
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "neg_recall": round(rec * 100, 1) if rec is not None else None,
                "pos_specificity": round(spec * 100, 1) if spec is not None else None,
                "balanced_acc": round(bal * 100, 1) if bal is not None else None,
                "mcc": round(mcc, 3) if mcc is not None else None}

    def wilson(k, n, z=1.96):
        if n == 0:
            return [None, None]
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        hw = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
        return [round(100 * (c - hw), 1), round(100 * (c + hw), 1)]

    pred = [c["pred_neg"] for c in cells]
    obs = [c["gain_pp"] < 0 for c in cells]
    agree = sum(p == o for p, o in zip(pred, obs))

    def region(sel):
        g = [c["gain_pp"] for c in cells if sel(c)]
        return {"n": len(g), "mean_gain_pp": round(float(np.mean(g)), 3) if g else None,
                "median_gain_pp": round(float(np.median(g)), 3) if g else None,
                "frac_negative": round(float(np.mean([x < 0 for x in g])), 3) if g else None,
                "min": round(float(np.min(g)), 3) if g else None,
                "max": round(float(np.max(g)), 3) if g else None}

    regions = {
        "alpha_neg_k_below_kstar": region(lambda c: c["alpha"] < 0 and c["k"] <= c["k_star"]),
        "alpha_neg_k_above_kstar": region(lambda c: c["alpha"] < 0 and c["k"] > c["k_star"]),
        "alpha_pos_k_below_kstar": region(lambda c: c["alpha"] >= 0 and c["k"] <= c["k_star"]),
        "alpha_pos_k_above_kstar": region(lambda c: c["alpha"] >= 0 and c["k"] > c["k_star"]),
    }

    by_k = {}
    for k in sorted({c["k"] for c in cells}):
        by_k[str(k)] = region(lambda c, k=k: c["k"] == k)

    hf = [(c["h_feat"], c["alpha"]) for c in cells if c["h_feat"] == c["h_feat"]]
    rho, pv = spearmanr([a for a, _ in hf], [b for _, b in hf]) if hf else (None, None)

    gated_diff = []
    changed = 0
    for c in cells:
        if c["pred_neg"]:
            gated_diff.append(c["acc_noEdge"] - c["acc_Ephris"])
            changed += 1
        else:
            gated_diff.append(0.0)
    gate = {
        "cells_changed": changed,
        "mean_gain_over_ephris_pp": round(float(np.mean(gated_diff)), 3),
        "total_gain_over_ephris_pp": round(float(np.sum(gated_diff)), 3),
        "wins": sum(1 for d in gated_diff if d > 0),
        "losses": sum(1 for d in gated_diff if d < 0),
        "oracle_gain_pp": round(float(sum(max(0.0, -c["gain_pp"]) for c in cells)), 3),
    }

    from scipy.stats import mannwhitneyu
    below = [c["gain_pp"] for c in cells if c["alpha"] < 0 and c["k"] <= c["k_star"]]
    above = [c["gain_pp"] for c in cells if c["alpha"] < 0 and c["k"] > c["k_star"]]
    contrast = {
        "n_below": len(below), "n_above": len(above),
        "mean_below_pp": round(float(np.mean(below)), 3),
        "mean_above_pp": round(float(np.mean(above)), 3),
        "diff_pp": round(float(np.mean(above) - np.mean(below)), 3),
        "mwu_p_one_sided": round(float(mannwhitneyu(below, above, alternative="less").pvalue), 4),
    }

    out = {
        "n_cells": len(cells),
        "boundary": {"k0": K0, "slope": S},
        "sign_agree": [agree, len(cells)],
        "sign_agree_pct": round(100 * agree / len(cells), 1),
        "sign_agree_ci95": wilson(agree, len(cells)),
        "confusion": conf(pred, obs),
        "predicted_negative": sum(pred),
        "observed_negative": sum(obs),
        "regions": regions,
        "by_k": by_k,
        "spearman_hfeat_alpha": {"rho": round(float(rho), 3) if rho is not None else None,
                                 "p": round(float(pv), 4) if pv is not None else None},
        "gate": gate,
        "contrast_alpha_neg": contrast,
        "cells": cells,
    }
    with open(os.path.join(OUT, "e24_realgraph_boundary_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    L = []
    L.append("# E24: signed boundary on real graphs\n")
    L.append("Gain = accuracy(Ephris) - accuracy(Ephris-noEdge), mean over seeds (pp). "
             "alpha = (C h - 1)/(C - 1); k* = 3.75 - 3.25 alpha; boundary predicts "
             "negative iff k <= k*.\n")
    L.append(f"Sign agreement: {agree}/{len(cells)} ({out['sign_agree_pct']}%), "
             f"Wilson 95% CI {out['sign_agree_ci95']}. "
             f"Predicted negative {sum(pred)}, observed negative {sum(obs)}. "
             f"Recall {out['confusion']['neg_recall']}%, balanced accuracy "
             f"{out['confusion']['balanced_acc']}%, MCC {out['confusion']['mcc']}.\n")
    L.append("| dataset | C | h | alpha | k* | k | seeds | pred | gain (pp) | sd | neg seeds | Ephris | noEdge | LP | agree |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        L.append(f"| {c['dataset']} | {c['classes']} | {c['homophily']:.2f} | {c['alpha']:+.3f} | {c['k_star']:.2f} | "
                 f"{c['k']} | {c['n_seeds']} | {'neg' if c['pred_neg'] else 'pos'} | {c['gain_pp']:+.2f} | "
                 f"{c['gain_seed_sd'] if c['gain_seed_sd'] is not None else '-'} | {c['seed_neg_frac']:.2f} | "
                 f"{c['acc_Ephris']:.1f} | {c['acc_noEdge']:.1f} | {c['acc_LP']:.1f} | "
                 f"{'Y' if c['pred_neg'] == (c['gain_pp'] < 0) else 'N'} |")
    L.append(f"Contrast on alpha < 0: below boundary n = {contrast['n_below']} mean "
             f"{contrast['mean_below_pp']:+.2f} pp vs above n = {contrast['n_above']} mean "
             f"{contrast['mean_above_pp']:+.2f} pp (diff {contrast['diff_pp']:+.2f} pp, "
             f"one-sided Mann-Whitney p = {contrast['mwu_p_one_sided']}).")
    L.append("\n## Regions\n")
    L.append("| region | n | mean gain (pp) | median | frac negative |")
    L.append("|---|---|---|---|---|")
    for name, r in regions.items():
        if r["n"] == 0:
            L.append(f"| {name} | 0 | - | - | - |")
        else:
            L.append(f"| {name} | {r['n']} | {r['mean_gain_pp']:+.2f} | {r['median_gain_pp']:+.2f} | {r['frac_negative']:.2f} |")
    L.append("\n## By k\n")
    L.append("| k | n | mean gain (pp) | frac negative |")
    L.append("|---|---|---|---|")
    for k, r in by_k.items():
        L.append(f"| {k} | {r['n']} | {r['mean_gain_pp']:+.2f} | {r['frac_negative']:.2f} |")
    L.append(f"\nSpearman(h_feat, alpha) over cells: rho = {out['spearman_hfeat_alpha']['rho']}, "
             f"p = {out['spearman_hfeat_alpha']['p']}.\n")
    L.append(f"Gate: changes {gate['cells_changed']} of {len(cells)} cells; mean "
             f"{gate['mean_gain_over_ephris_pp']:+.2f} pp/cell (total {gate['total_gain_over_ephris_pp']:+.2f} pp, "
             f"{gate['wins']}W/{gate['losses']}L); oracle switch {gate['oracle_gain_pp']:+.2f} pp.")
    L.append("Source: `outputs/e14_abstain.json` (k = 3, 5) and "
             "`outputs/e24_realgraph_boundary*.json` (k = 1, 10, 20); "
             "script `scripts/e24_realgraph_analyze.py`.\n")
    with open(os.path.join(OUT, "e24_realgraph_boundary_stats.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
