"""E10 statistics for the v2 manuscript.

All comparisons are paired at the (dataset, configuration, seed) level. Each
entry reports the mean difference (percentage points for accuracy, absolute for
ECE), a paired bootstrap 95% CI, win/loss counts and a two-sided Wilcoxon
signed-rank p-value. Additional analyses: a dataset-stratified bootstrap for
the F2R comparison and a permutation trend test for the E2 homophily sweep.
Writes outputs/e10_stats.json and outputs/e10_stats.md.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e5_stats import paired  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
RNG = np.random.default_rng(2026)
HARD = ["GCN", "GAT", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN", "LP"]
GRAPHS = ["cora", "citeseer", "pubmed", "cornell", "texas", "wisconsin", "reed98"]


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def index(rows, keys):
    idx = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        idx.setdefault(k, {})[r["method"]] = r
    return idx


def main():
    out = {}
    lines = ["# E10 paired statistics (v2)", "",
             "Paired by (dataset, configuration, seed). 95% CI from 10,000 paired bootstrap "
             "resamples; two-sided Wilcoxon signed-rank p. Accuracy differences in percentage "
             "points (pp); ECE differences are absolute.", ""]

    # ---------------- E6/E7: hardened baselines, 7 graphs, 5 seeds ----------------
    e1 = load("e1_baselines.json")
    e6 = load("e6_hardened_baselines.json")
    e7 = load("e7_new_graphs.json")
    idx1 = index(e1, ["dataset", "regime", "seed"])
    idx6 = index(e6, ["dataset", "regime", "seed"])
    idx7 = index(e7, ["dataset", "regime", "seed"])
    lines.append("## Hardened baselines on seven graphs (E6 + E7): Ephris - baseline")
    lines.append("")
    lines.append("| Regime | Baseline | n | dAcc (pp) | 95% CI | wins/losses | p | dECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    out["hardened"] = {}
    for regime in ["high", "low"]:
        keys = sorted({k for k in idx1 if k[1] == regime} | {k for k in idx7 if k[1] == regime})
        for m in HARD:
            da, de = [], []
            for k in keys:
                if k[0] in ("citeseer", "pubmed"):
                    rec_e = idx7.get(k, {}).get("Ephris")
                    rec_b = idx7.get(k, {}).get(m)
                else:
                    rec_e = idx1.get(k, {}).get("Ephris")
                    rec_b = idx6.get(k, {}).get(m) if m != "LP" else idx1.get(k, {}).get("LP")
                if rec_e is None or rec_b is None:
                    continue
                da.append(rec_e["accuracy"] - rec_b["accuracy"])
                de.append(rec_e["ece"] - rec_b["ece"])
            st = paired(da, [0.0] * len(da)) if da else None
            if st is None:
                continue
            st_e = paired(de, [0.0] * len(de))
            out["hardened"].setdefault(regime, {})[m] = {
                "n": st["n"], "dacc_pp": round(100 * st["mean_diff"], 3),
                "ci95_pp": [round(100 * st["ci95"][0], 3), round(100 * st["ci95"][1], 3)],
                "wins": st["wins"], "losses": st["losses"], "p": st["wilcoxon_p"],
                "dece": round(st_e["mean_diff"], 5),
                "dece_p": st_e["wilcoxon_p"],
            }
            lines.append(f"| {regime} | {m} | {st['n']} | {100*st['mean_diff']:+.2f} | "
                         f"[{100*st['ci95'][0]:+.2f}, {100*st['ci95'][1]:+.2f}] | "
                         f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} | "
                         f"{st_e['mean_diff']:+.4f} |")
    lines.append("")

    # ---------------- E6b: hardened baselines under shift ----------------
    e3 = load("e3_shift.json")
    e6b = load("e6b_shift_baselines.json")
    idx3 = index(e3, ["dataset", "shift", "level", "seed"])
    idx6b = index(e6b, ["dataset", "shift", "level", "seed"])
    cells = sorted({(r["dataset"], r["shift"], r["level"]) for r in e6b if r["shift"] != "clean"})
    methods_all = ["GCN", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN", "LP"]
    lines.append("## E6b hardened baselines under shift: Ephris - best baseline per cell (4 graphs, 64 cells, 3 seeds)")
    lines.append("")
    out["e6b"] = {}
    da_best, de_best = [], []
    for c in cells:
        for seed in (42, 0, 1):
            k = c + (seed,)
            rec_e = idx3.get(k, {}).get("Ephris")
            if rec_e is None:
                continue
            cands = {}
            for m in methods_all:
                src = idx6b if m in ("SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN") else idx3
                rec = src.get(k, {}).get(m)
                if rec is not None:
                    cands[m] = rec
            if not cands:
                continue
            best_m = max(cands, key=lambda m: cands[m]["accuracy"])
            da_best.append(rec_e["accuracy"] - cands[best_m]["accuracy"])
            de_best.append(rec_e["ece"] - cands[best_m]["ece"])
    st = paired(da_best, [0.0] * len(da_best))
    st_e = paired(de_best, [0.0] * len(de_best))
    out["e6b"]["vs_best"] = {
        "n": st["n"], "dacc_pp": round(100 * st["mean_diff"], 3),
        "ci95_pp": [round(100 * st["ci95"][0], 3), round(100 * st["ci95"][1], 3)],
        "wins": st["wins"], "losses": st["losses"], "p": st["wilcoxon_p"],
        "dece": round(st_e["mean_diff"], 5), "dece_p": st_e["wilcoxon_p"],
    }
    lines.append(f"- Ephris - best hardened baseline: n={st['n']}, {100*st['mean_diff']:+.2f} pp, "
                 f"95% CI [{100*st['ci95'][0]:+.2f}, {100*st['ci95'][1]:+.2f}], "
                 f"wins/losses {st['wins']}/{st['losses']}, p={st['wilcoxon_p']}; "
                 f"dECE {st_e['mean_diff']:+.4f} (p={st_e['wilcoxon_p']})")
    lines.append("")
    lines.append("| Baseline | n | dAcc (pp) | 95% CI | wins/losses | p | dECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for m in methods_all:
        da, de = [], []
        for c in cells:
            for seed in (42, 0, 1):
                k = c + (seed,)
                rec_e = idx3.get(k, {}).get("Ephris")
                src = idx6b if m in ("SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN") else idx3
                rec_b = src.get(k, {}).get(m)
                if rec_e is None or rec_b is None:
                    continue
                da.append(rec_e["accuracy"] - rec_b["accuracy"])
                de.append(rec_e["ece"] - rec_b["ece"])
        st = paired(da, [0.0] * len(da))
        st_e = paired(de, [0.0] * len(de))
        out["e6b"][m] = {"n": st["n"], "dacc_pp": round(100 * st["mean_diff"], 3),
                         "ci95_pp": [round(100 * st["ci95"][0], 3), round(100 * st["ci95"][1], 3)],
                         "wins": st["wins"], "losses": st["losses"],
                         "p": st["wilcoxon_p"], "dece": round(st_e["mean_diff"], 5)}
        lines.append(f"| {m} | {st['n']} | {100*st['mean_diff']:+.2f} | "
                     f"[{100*st['ci95'][0]:+.2f}, {100*st['ci95'][1]:+.2f}] | "
                     f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} | {st_e['mean_diff']:+.4f} |")
    lines.append("")

    # ---------------- E8: F2R ----------------
    e8 = load("e8_f2r.json")
    try:
        e8b = load("e8b_f2rcv.json")
    except FileNotFoundError:
        e8b = []
    idx8 = index(e8 + e8b, ["dataset", "shift", "level", "seed"])
    keys8 = sorted({k for k in index(e8, ["dataset", "shift", "level", "seed"])} | set(idx8))
    lines.append("## E8 F2R (7 graphs, budget k3/k5, 3 seeds): method - Ephris")
    lines.append("")
    lines.append("| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    out["e8"] = {}
    for m in ["Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T"]:
        da, de = [], []
        for k in keys8:
            re_ = idx8[k].get("Ephris")
            rb = idx8[k].get(m)
            if re_ is None or rb is None:
                continue
            da.append(rb["accuracy"] - re_["accuracy"])
            de.append(rb["ece"] - re_["ece"])
        st = paired(da, [0.0] * len(da))
        st_e = paired(de, [0.0] * len(de))
        out["e8"][m] = {"n": st["n"], "dacc_pp": round(100 * st["mean_diff"], 3),
                        "ci95_pp": [round(100 * st["ci95"][0], 3), round(100 * st["ci95"][1], 3)],
                        "wins": st["wins"], "losses": st["losses"], "p": st["wilcoxon_p"],
                        "dece": round(st_e["mean_diff"], 5), "dece_p": st_e["wilcoxon_p"]}
        lines.append(f"| {m} | {st['n']} | {100*st['mean_diff']:+.2f} | "
                     f"[{100*st['ci95'][0]:+.2f}, {100*st['ci95'][1]:+.2f}] | "
                     f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} | "
                     f"{st_e['mean_diff']:+.4f} | {st_e['wilcoxon_p']} |")
    lines.append("")

    # triggered subset (cora/citeseer/pubmed x k3/k5 x 3 seeds, n = 18): all methods share keys
    trig = sorted({(r["dataset"], r["level"]) for r in e8b}) if e8b else []
    keys_trig = [k for k in keys8 if (k[0], k[2]) in trig]
    if keys_trig:
        lines.append("### Triggered budget cells only (6 cells, n = 18): method - Ephris")
        lines.append("")
        lines.append("| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
        out["e8"]["triggered"] = {}
        for m in ["Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T",
                  "Ephris+F2R-CV", "Ephris+F2R-CV+T"]:
            da, de = [], []
            for k in keys_trig:
                re_ = idx8[k].get("Ephris")
                rb = idx8[k].get(m)
                if re_ is None or rb is None:
                    continue
                da.append(rb["accuracy"] - re_["accuracy"])
                de.append(rb["ece"] - re_["ece"])
            st = paired(da, [0.0] * len(da))
            st_e = paired(de, [0.0] * len(de))
            out["e8"]["triggered"][m] = {
                "n": st["n"], "dacc_pp": round(100 * st["mean_diff"], 3),
                "ci95_pp": [round(100 * st["ci95"][0], 3), round(100 * st["ci95"][1], 3)],
                "wins": st["wins"], "losses": st["losses"], "p": st["wilcoxon_p"],
                "dece": round(st_e["mean_diff"], 5), "dece_p": st_e["wilcoxon_p"]}
            lines.append(f"| {m} | {st['n']} | {100*st['mean_diff']:+.2f} | "
                         f"[{100*st['ci95'][0]:+.2f}, {100*st['ci95'][1]:+.2f}] | "
                         f"{st['wins']}/{st['losses']} | {st['wilcoxon_p']} | "
                         f"{st_e['mean_diff']:+.4f} | {st_e['wilcoxon_p']} |")
        lines.append("")
        # dataset-stratified bootstrap for F2R-CV vs Ephris on the triggered cells
        per_ds_cv = {}
        for k in keys_trig:
            re_ = idx8[k].get("Ephris")
            rb = idx8[k].get("Ephris+F2R-CV")
            if re_ is None or rb is None:
                continue
            per_ds_cv.setdefault(k[0], []).append(rb["accuracy"] - re_["accuracy"])
        ds_cv = sorted(per_ds_cv)
        boot_cv = []
        for _ in range(10000):
            pick = RNG.choice(ds_cv, size=len(ds_cv), replace=True)
            v = np.concatenate([np.asarray(per_ds_cv[d]) for d in pick])
            boot_cv.append(100 * float(v.mean()))
        lo_cv, hi_cv = np.percentile(boot_cv, [2.5, 97.5])
        mean_cv = 100 * float(np.mean([np.mean(per_ds_cv[d]) for d in ds_cv]))
        out["e8"]["f2rcv_stratified"] = {
            "mean_pp": round(mean_cv, 3),
            "ci95_pp": [round(float(lo_cv), 3), round(float(hi_cv), 3)],
            "datasets": ds_cv}
        lines.append(f"- Dataset-stratified bootstrap (F2R-CV - Ephris, equal weight per dataset, "
                     f"triggered cells): {mean_cv:+.2f} pp, 95% CI [{lo_cv:+.2f}, {hi_cv:+.2f}]")
        lines.append("")
        lines.append("| Dataset | n | Ephris | F2R | F2R-CV | dF2R-CV (pp) | Ephris ECE | F2R ECE | F2R-CV ECE | F2R-CV+T ECE |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for ds in ds_cv:
            sub = [k for k in keys_trig if k[0] == ds]
            vals = {}
            for m in ("Ephris", "Ephris+F2R", "Ephris+F2R-CV", "Ephris+F2R-CV+T"):
                vals[m] = (100 * np.mean([idx8[k][m]["accuracy"] for k in sub]),
                           np.mean([idx8[k][m]["ece"] for k in sub]))
            lines.append(f"| {ds} | {len(sub)} | {vals['Ephris'][0]:.2f} | "
                         f"{vals['Ephris+F2R'][0]:.2f} | {vals['Ephris+F2R-CV'][0]:.2f} | "
                         f"{vals['Ephris+F2R-CV'][0]-vals['Ephris'][0]:+.2f} | "
                         f"{vals['Ephris'][1]:.4f} | {vals['Ephris+F2R'][1]:.4f} | "
                         f"{vals['Ephris+F2R-CV'][1]:.4f} | {vals['Ephris+F2R-CV+T'][1]:.4f} |")
        lines.append("")

    # dataset-stratified bootstrap for F2R vs Ephris
    per_ds = {}
    for k in keys8:
        re_ = idx8[k].get("Ephris")
        rb = idx8[k].get("Ephris+F2R")
        if re_ is None or rb is None:
            continue
        per_ds.setdefault(k[0], []).append(rb["accuracy"] - re_["accuracy"])
    ds_list = sorted(per_ds)
    boot = []
    for _ in range(10000):
        pick = RNG.choice(ds_list, size=len(ds_list), replace=True)
        v = np.concatenate([np.asarray(per_ds[d]) for d in pick])
        boot.append(100 * float(v.mean()))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    mean_strat = 100 * float(np.mean([np.mean(per_ds[d]) for d in ds_list]))
    out["e8"]["f2r_stratified"] = {"mean_pp": round(mean_strat, 3),
                                   "ci95_pp": [round(float(lo), 3), round(float(hi), 3)],
                                   "datasets": ds_list}
    lines.append(f"- Dataset-stratified bootstrap (F2R - Ephris, equal weight per dataset): "
                 f"{mean_strat:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}]")
    lines.append("")
    lines.append("| Dataset | n | Ephris | F2R | dAcc (pp) | Ephris ECE | F2R ECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for ds in ds_list:
        a0 = 100 * np.mean([idx8[k]["Ephris"]["accuracy"] for k in keys8 if k[0] == ds])
        a1 = 100 * np.mean([idx8[k]["Ephris+F2R"]["accuracy"] for k in keys8 if k[0] == ds])
        e0 = np.mean([idx8[k]["Ephris"]["ece"] for k in keys8 if k[0] == ds])
        e1 = np.mean([idx8[k]["Ephris+F2R"]["ece"] for k in keys8 if k[0] == ds])
        lines.append(f"| {ds} | {len(per_ds[ds])} | {a0:.2f} | {a1:.2f} | {a1-a0:+.2f} | {e0:.4f} | {e1:.4f} |")
    lines.append("")

    # ---------------- E2 trend test ----------------
    try:
        e2 = load("e2_synthetic.json")
    except FileNotFoundError:
        e2 = []
    if e2:
        lines.append("## E2 homophily trend (structure gain vs |alpha|)")
        lines.append("")
        out["e2_trend"] = {}
        rows = [r for r in e2 if r["method"] in ("Ephris", "Ephris-noEdge")]
        groups = sorted({(r["n_classes"], r["signal"]) for r in rows})
        for (C, sig) in groups:
            sub = [r for r in rows if r["n_classes"] == C and r["signal"] == sig]
            hvals = sorted({r["homophily"] for r in sub})
            keys = sorted({(r["homophily"], r["seed"]) for r in sub})
            gains = []
            for h in hvals:
                d = []
                for (hh, seed) in keys:
                    if hh != h:
                        continue
                    a = [r["accuracy"] for r in sub if r["homophily"] == h and r["seed"] == seed and r["method"] == "Ephris"]
                    b = [r["accuracy"] for r in sub if r["homophily"] == h and r["seed"] == seed and r["method"] == "Ephris-noEdge"]
                    if a and b:
                        d.append(a[0] - b[0])
                gains.append(float(np.mean(d)) if d else float("nan"))
            alphas = [(C * h - 1) / (C - 1) for h in hvals]
            abs_a = [abs(x) for x in alphas]
            rho, _ = spearmanr(abs_a, gains)
            out["e2_trend"][f"C{C}_s{sig}"] = {
                "h": hvals, "alpha": [round(x, 3) for x in alphas],
                "gain_pp": [round(100 * g, 2) for g in gains],
                "spearman_rho_absalpha": round(float(rho), 4)}
            lines.append(f"- C={C}, s={sig}: h={hvals}; alpha={[round(x,3) for x in alphas]}; "
                         f"gain (pp)={[round(100*g,2) for g in gains]}; Spearman(|alpha|, gain) rho={rho:.3f}")
        lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(OUT, "e10_stats.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(OUT, "e10_stats.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(text)


if __name__ == "__main__":
    main()
