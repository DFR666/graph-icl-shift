"""E10 tables: regenerate the manuscript tables from the result JSON files.

Every number in paper/TABLES_V2.md is computed from outputs/*.json so that the
manuscript and the result files cannot drift apart.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
PAPER = os.path.join(ROOT, "paper")

GRAPHS7 = ["cora", "citeseer", "pubmed", "cornell", "texas", "wisconsin", "reed98"]
CORE4 = ["cora", "cornell", "texas", "wisconsin"]
HARD = ["GCN", "GAT", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN", "LP"]
SHIFTS = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def fmt(x, nd=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    e1 = load("e1_baselines.json")
    e6 = load("e6_hardened_baselines.json")
    e7 = load("e7_new_graphs.json")
    e3 = load("e3_shift.json")
    e6b = load("e6b_shift_baselines.json")
    e4 = load("e4_fixes.json")
    e8 = load("e8_f2r.json")
    e8b = load("e8b_f2rcv.json")
    e2 = load("e2_synthetic.json")
    stats = json.load(open(os.path.join(OUT, "e10_stats.json"), encoding="utf-8")) if os.path.exists(
        os.path.join(OUT, "e10_stats.json")) else {}
    ds_stats = json.load(open(os.path.join(OUT, "dataset_stats.json"), encoding="utf-8"))

    L = ["# Tables for the v2 manuscript (generated from outputs/*.json)", ""]

    # Table 1
    L += ["## Table 1. Dataset statistics", "",
          "| Dataset | Nodes | Edges | Features | Classes | Homophily | Mean degree |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for g in GRAPHS7:
        s = ds_stats[g]
        L.append(f"| {g} | {s['nodes']} | {s['edges']} | {s['features']} | {s['classes']} | "
                 f"{s['homophily']:.3f} | {s['mean_degree']:.2f} |")
    L.append("")

    # Table 2: clean accuracy 7 graphs
    def cell_val(rows, ds, reg, m, key="accuracy"):
        if ds in ("citeseer", "pubmed"):
            src = e7
        elif m in ("GCN", "GAT", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN"):
            src = e6
        else:
            src = e1
        v = [r[key] for r in src if r["dataset"] == ds and r["regime"] == reg and r["method"] == m]
        return (100 * np.mean(v), 100 * np.std(v)) if v else None

    for reg in ("high", "low"):
        L += [f"## Table 2 ({reg}). Clean accuracy (%) on seven graphs, mean ± std over five seeds", "",
              "| Dataset | " + " | ".join(["Ephris"] + HARD) + " |",
              "| --- | " + " | ".join(["---"] * (1 + len(HARD))) + " |"]
        for g in GRAPHS7:
            cells = []
            for m in ["Ephris"] + HARD:
                s = cell_val(None, g, reg, m)
                cells.append("—" if s is None else f"{s[0]:.2f} ± {s[1]:.2f}")
            L.append(f"| {g} | " + " | ".join(cells) + " |")
        L.append("")

    # Table 3: CSBM
    L += ["## Table 3. CSBM structure gain (C = 3, s = 0.5, high budget)", "",
          "| h | alpha | Ephris | Ephris-noEdge | MLP | Gain (pp) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for h in [0.1, 0.3, 0.5, 0.7, 0.9]:
        def mv(m):
            v = [r["accuracy"] for r in e2 if r["n_classes"] == 3 and r["signal"] == 0.5
                 and r["regime"] == "high" and r["homophily"] == h and r["method"] == m]
            return 100 * np.mean(v) if v else float("nan")
        a = mv("Ephris")
        b = mv("Ephris-noEdge")
        c = mv("MLP")
        alpha = (3 * h - 1) / 2
        L.append(f"| {h:.1f} | {alpha:+.2f} | {a:.1f} | {b:.1f} | {c:.1f} | {a - b:+.1f} |")
    L.append("")
    for fname, C in (("e2c_c2.json", 2), ("e2c_c5.json", 5)):
        rows = load(fname)
        if not rows:
            continue
        L += [f"**C = {C}, s = 0.5, high**", "", "| h | alpha | Ephris | Ephris-noEdge | Gain (pp) |",
              "| --- | --- | --- | --- | --- |"]
        hs = sorted({r["homophily"] for r in rows if r.get("signal") == 0.5 and r.get("regime") == "high"})
        for h in hs:
            def mv2(m):
                v = [r["accuracy"] for r in rows if r.get("signal") == 0.5 and r.get("regime") == "high"
                     and r["homophily"] == h and r["method"] == m]
                return 100 * np.mean(v) if v else float("nan")
            a, b = mv2("Ephris"), mv2("Ephris-noEdge")
            alpha = (C * h - 1) / (C - 1)
            L.append(f"| {h:.1f} | {alpha:+.2f} | {a:.1f} | {b:.1f} | {a - b:+.1f} |")
        L.append("")

    # Table 3b: CSBM budget sweep
    e2b = load("e2b_budget.json")
    if e2b:
        L += ["## Table 3b. CSBM accuracy (%) vs context budget k (C = 3, s = 1.0, high budget)", ""]
        for h in sorted({r["homophily"] for r in e2b}):
            L += [f"**h = {h:.1f} (alpha = {(3 * h - 1) / 2:+.2f})**", "",
                  "| k | Ephris | GCN | SAGE | APPNP | LP | MLP |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
            for k in sorted({r["k"] for r in e2b}):
                vals = []
                for m in ("Ephris", "GCN", "SAGE", "APPNP", "LP", "MLP"):
                    v = [r["accuracy"] for r in e2b if r["homophily"] == h and r["k"] == k and r["method"] == m]
                    vals.append("—" if not v else f"{100*np.mean(v):.1f} ± {100*np.std(v):.1f}")
                L.append(f"| {k} | " + " | ".join(vals) + " |")
            L.append("")

    # Table 4: clean reference E3
    L += ["## Table 4. Clean reference on the five core graphs (E3 protocol, seeds 42/0/1), accuracy % / ECE", "",
          "| Dataset | Ephris | GILT | GCN | SAGE | APPNP | LP | MLP |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    e3g = load("e3_gilt.json")
    for g in ["cora", "cornell", "texas", "wisconsin", "reed98"]:
        cells = []
        for m in ["Ephris", "GILT", "GCN", "SAGE", "APPNP", "LP", "MLP"]:
            src4 = e3g if m == "GILT" else e3
            v = [r for r in src4 if r["dataset"] == g and r["shift"] == "clean" and r["method"] == m]
            cells.append("—" if not v else f"{100*np.mean([r['accuracy'] for r in v]):.2f} / "
                                          f"{np.mean([r['ece'] for r in v]):.3f}")
        L.append(f"| {g} | " + " | ".join(cells) + " |")
    L.append("")

    # Table 5: shift families, 4 graphs, hardened
    def get(rows, ds, sh, lv, m, key):
        v = [r[key] for r in rows if r["dataset"] == ds and r["shift"] == sh and r["level"] == lv
             and r["method"] == m]
        return float(np.mean(v)) if v else None

    cells = sorted({(r["dataset"], r["shift"], r["level"]) for r in e6b if r["shift"] != "clean"})
    L += ["## Table 5. Accuracy by shift family over four graphs (hardened baselines, 3 seeds)", "",
          "| Shift | Ephris | Best hardened baseline | Gap (pp) | Ephris ECE | Best baseline ECE |",
          "| --- | --- | --- | --- | --- | --- |"]
    for sh in SHIFTS:
        cs = [c for c in cells if c[1] == sh]
        ea, ee, bb, be = [], [], [], []
        for c in cs:
            a = get(e3, *c, "Ephris", "accuracy")
            e = get(e3, *c, "Ephris", "ece")
            cands = {}
            for m in ["SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]:
                v = get(e6b, *c, m, "accuracy")
                if v is not None:
                    cands[m] = (v, get(e6b, *c, m, "ece"))
            v = get(e3, *c, "LP", "accuracy")
            if v is not None:
                cands["LP"] = (v, get(e3, *c, "LP", "ece"))
            bm = max(cands, key=lambda k: cands[k][0])
            ea.append(a)
            ee.append(e)
            bb.append(cands[bm][0])
            be.append(cands[bm][1])
        L.append(f"| {sh} | {100*np.mean(ea):.2f} | {100*np.mean(bb):.2f} | "
                 f"{100*(np.mean(ea)-np.mean(bb)):+.2f} | {np.mean(ee):.4f} | {np.mean(be):.4f} |")
    L.append("")
    L += ["**Table 5b. Per-method mean accuracy over the 64 shifted cells (%)**", "",
          "| Method | Acc (%) | ECE | Source |", "| --- | --- | --- | --- |"]
    for m in ["Ephris", "GCN", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN", "LP"]:
        if m == "GCN":
            src, rows = "E3 (fixed protocol)", e3
        elif m == "Ephris":
            src, rows = "E3", e3
        elif m == "LP":
            src, rows = "E3", e3
        else:
            src, rows = "E6b (hardened)", e6b
        a = [get(rows, *c, m, "accuracy") for c in cells]
        e = [get(rows, *c, m, "ece") for c in cells]
        L.append(f"| {m} | {100*np.mean(a):.2f} | {np.mean(e):.4f} | {src} |")
    L.append("")

    # Table 6: 64-cell summary
    L += ["## Table 6. Robustness summary over the 64 shifted cells (hardened comparison)", "",
          "| Method | Mean shifted acc (%) | Mean OOD gap (pp) | Worst OOD gap (pp) | Best/tied cells | Mean ECE |",
          "| --- | --- | --- | --- | --- | --- |"]
    clean = {g: get(e3, g, "clean", "none", "Ephris", "accuracy") for g in CORE4}
    methods6 = [("Ephris", e3), ("GCN", e3), ("SAGE", e6b), ("APPNP", e6b),
                ("GPRGNN", e6b), ("H2GCN", e6b), ("MLP", e6b), ("LP", e3)]
    acc_table = {}
    for m, rows in methods6:
        acc_table[m] = {c: get(rows, *c, m, "accuracy") for c in cells}
    for m, rows in methods6:
        a = [acc_table[m][c] for c in cells]
        gap = [100 * (clean[c[0]] - acc_table[m][c]) for c in cells]
        best = 0
        for c in cells:
            vals = {k: acc_table[k][c] for k, _ in methods6}
            if acc_table[m][c] >= max(vals.values()) - 1e-12:
                best += 1
        e = [get(rows, *c, m, "ece") for c in cells]
        L.append(f"| {m} | {100*np.mean(a):.2f} | {np.mean(gap):+.2f} | {np.max(gap):+.2f} | {best}/64 | {np.mean(e):.4f} |")
    L.append("")
    L.append("Note: GCN uses the fixed-protocol baseline run (E3); SAGE, APPNP, MLP, GPRGNN, "
             "H2GCN use the hardened E6b run; Ephris and LP are shared.")
    L.append("")

    # Table 7: normalization control (Cora)
    nc = load("e3c_noise_control.json")
    L += ["## Table 7. Normalization control on Cora: accuracy (%) by input normalization", "",
          "| Method | Norm | Clean | snr20 | snr10 | snr5 | snr2 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    levels = ["none", "snr20", "snr10", "snr5", "snr2"]
    for kind in ["GCN", "SAGE", "MLP"]:
        for tr in ["L1 (official)", "l2", "zscore", "pca"]:
            vals = []
            for lv in levels:
                if tr == "L1 (official)":
                    v = [r["accuracy"] for r in e3 if r["dataset"] == "cora" and r["shift"] == "feature_noise"
                         and r["level"] == lv and r["method"] == kind]
                    if lv == "none":
                        v = [r["accuracy"] for r in e3 if r["dataset"] == "cora" and r["shift"] == "clean"
                             and r["method"] == kind]
                else:
                    m = f"{kind}-{tr}"
                    v = [r["accuracy"] for r in nc if r["dataset"] == "cora" and r["method"] == m
                         and ((r["level"] == lv) if lv != "none" else r["shift"] == "clean")]
                vals.append(100 * np.mean(v) if v else float("nan"))
            L.append(f"| {kind} | {tr} | " + " | ".join(f"{x:.2f}" for x in vals) + " |")
    e3g2 = load("e3_gilt.json")
    for m in ["Ephris", "GILT"]:
        vals = []
        src7 = e3g2 if m == "GILT" else e3
        for lv in levels:
            if lv == "none":
                v = [r["accuracy"] for r in src7 if r["dataset"] == "cora" and r["shift"] == "clean" and r["method"] == m]
            else:
                v = [r["accuracy"] for r in src7 if r["dataset"] == "cora" and r["shift"] == "feature_noise"
                     and r["level"] == lv and r["method"] == m]
            vals.append(100 * np.mean(v) if v else float("nan"))
        L.append(f"| {m} | native | " + " | ".join(f"{x:.2f}" for x in vals) + " |")
    L.append("")

    # Table 8: E4 overall
    L += ["## Table 8. Training-free fixes over 104 shifted cells (E4: 13 shifted configs x 4 graphs x 2 seeds)", "",
          "| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris | dAcc vs Ephris-75 (pp) | dECE vs Ephris-75 |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    e4cells = sorted({(r["dataset"], r["shift"], r["level"], r["seed"]) for r in e4 if r["shift"] != "clean"})
    def m4(m, key):
        vals = {}
        for r in e4:
            if r["method"] == m:
                vals[(r["dataset"], r["shift"], r["level"], r["seed"])] = r[key]
        return vals
    base_a, base_e = m4("Ephris", "accuracy"), m4("Ephris", "ece")
    ctl_a, ctl_e = m4("Ephris-75", "accuracy"), m4("Ephris-75", "ece")
    all_keys = set(e4cells)
    for m in ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]:
        all_keys &= set(m4(m, "accuracy"))
    for m in ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]:
        va, ve = m4(m, "accuracy"), m4(m, "ece")
        ks = [k for k in e4cells if k in va and k in all_keys]
        acc = 100 * np.mean([va[k] for k in ks])
        ece = np.mean([ve[k] for k in ks])
        da = 100 * np.mean([va[k] - base_a[k] for k in ks])
        de = np.mean([ve[k] - base_e[k] for k in ks])
        da2 = 100 * np.mean([va[k] - ctl_a[k] for k in ks])
        de2 = np.mean([ve[k] - ctl_e[k] for k in ks])
        L.append(f"| {m} | {acc:.2f} | {ece:.4f} | {da:+.2f} | {de:+.4f} | {da2:+.2f} | {de2:+.4f} |")
    L.append("")

    # Table 9: E8 / E8b
    if e8b:
        L += ["## Table 9. Regime-aware fusion on the budget grid (7 graphs, k in {3, 5}, 3 seeds)", "",
              "| Dataset | Level | Ephris | Ephris-75 | F2 (always) | F2R | F2R+T | F2R-CV | F2R-CV+T |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        rows = e8 + e8b
        for ds in GRAPHS7:
            for lv in ("k3", "k5"):
                cellsv = []
                for m in ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T",
                          "Ephris+F2R-CV", "Ephris+F2R-CV+T"]:
                    v = [r["accuracy"] for r in rows if r["dataset"] == ds and r["level"] == lv
                         and r["method"] == m]
                    cellsv.append("—" if not v else f"{100*np.mean(v):.2f}")
                L.append(f"| {ds} | {lv} | " + " | ".join(cellsv) + " |")
        L.append("")
        L += ["**ECE on the same cells**", "",
              "| Dataset | Level | Ephris | F2R | F2R-CV | F2R-CV+T |", "| --- | --- | --- | --- | --- | --- |"]
        for ds in ["cora", "citeseer", "pubmed"]:
            for lv in ("k3", "k5"):
                cellsv = []
                for m in ["Ephris", "Ephris+F2R", "Ephris+F2R-CV", "Ephris+F2R-CV+T"]:
                    v = [r["ece"] for r in rows if r["dataset"] == ds and r["level"] == lv and r["method"] == m]
                    cellsv.append("—" if not v else f"{np.mean(v):.3f}")
                L.append(f"| {ds} | {lv} | " + " | ".join(cellsv) + " |")
        L.append("")

    # Appendix A1
    if stats.get("hardened"):
        L += ["## Table A1. Paired statistics on seven graphs (E6 + E7): Ephris - baseline", "",
              "| Regime | Baseline | n | dAcc (pp) | 95% CI | wins/losses | p | dECE |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for reg in ("high", "low"):
            for m in HARD:
                s = stats["hardened"].get(reg, {}).get(m)
                if not s:
                    continue
                L.append(f"| {reg} | {m} | {s['n']} | {s['dacc_pp']:+.2f} | "
                         f"[{s['ci95_pp'][0]:+.2f}, {s['ci95_pp'][1]:+.2f}] | {s['wins']}/{s['losses']} | "
                         f"{s['p']} | {s['dece']:+.4f} |")
        L.append("")
    if stats.get("e6b"):
        L += ["## Table A2. Paired statistics under shift (E6b, 64 cells x 3 seeds): Ephris - baseline", "",
              "| Baseline | n | dAcc (pp) | 95% CI | wins/losses | p | dECE |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for m in ["GCN", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN", "LP"]:
            s = stats["e6b"].get(m)
            if not s:
                continue
            L.append(f"| {m} | {s['n']} | {s['dacc_pp']:+.2f} | "
                     f"[{s['ci95_pp'][0]:+.2f}, {s['ci95_pp'][1]:+.2f}] | {s['wins']}/{s['losses']} | "
                     f"{s['p']} | {s['dece']:+.4f} |")
        b = stats["e6b"].get("vs_best")
        if b:
            L.append(f"| best per cell | {b['n']} | {b['dacc_pp']:+.2f} | "
                     f"[{b['ci95_pp'][0]:+.2f}, {b['ci95_pp'][1]:+.2f}] | {b['wins']}/{b['losses']} | "
                     f"{b['p']} | {b['dece']:+.4f} |")
        L.append("")
    if stats.get("e8"):
        L += ["## Table A3. Paired statistics for F2R and F2R-CV (method - Ephris)", "",
              "| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for m, s in stats["e8"].items():
            if not isinstance(s, dict) or "dacc_pp" not in s:
                continue
            L.append(f"| {m} | {s['n']} | {s['dacc_pp']:+.2f} | "
                     f"[{s['ci95_pp'][0]:+.2f}, {s['ci95_pp'][1]:+.2f}] | {s['wins']}/{s['losses']} | "
                     f"{s['p']} | {s['dece']:+.4f} | {s['dece_p']} |")
        L.append("")
        trig = stats["e8"].get("triggered")
        if trig:
            L += ["**Table A3b. Triggered budget cells only (Cora/Citeseer/PubMed, k3/k5, 3 seeds; n = 18)**", "",
                  "| Method | n | dAcc (pp) | 95% CI | wins/losses | p | dECE | ECE p |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for m, s in trig.items():
                L.append(f"| {m} | {s['n']} | {s['dacc_pp']:+.2f} | "
                         f"[{s['ci95_pp'][0]:+.2f}, {s['ci95_pp'][1]:+.2f}] | {s['wins']}/{s['losses']} | "
                         f"{s['p']} | {s['dece']:+.4f} | {s['dece_p']} |")
            L.append("")

    text = "\n".join(L)
    with open(os.path.join(PAPER, "TABLES_V2.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("wrote", os.path.join(PAPER, "TABLES_V2.md"), len(text), "chars")


if __name__ == "__main__":
    main()
