"""E25 analysis: L2-normalized hardened baselines on the 64-cell shift suite.

Reads outputs/e3_shift.json (Ephris, LP, GCN fixed-protocol L1),
outputs/e6b_shift_baselines.json (hardened L1: SAGE, APPNP, GPRGNN, H2GCN, MLP)
and outputs/e25_l2_stress.json (hardened L2, seven methods), and reports
(1) per-method mean accuracy and ECE over the 64 shifted cells under L1 and L2,
(2) the Ephris gap to the best baseline under each normalization,
(3) the per-family decomposition and the noise / non-noise split.
Writes outputs/e25_l2_stats.json and outputs/e25_l2_stats.md.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from e5_stats import paired  # noqa: E402

OUT = os.path.join(ROOT, "outputs")
SEEDS = (42, 0, 1)
FAMILIES = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]
L1_METHODS = ["SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]
L2_METHODS = ["GCN", "SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]
L1_GCN_NOTE = "GCN L1 is the E3 fixed-protocol row (no hardened L1 run under shift)"


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def index(rows):
    d = {}
    for r in rows:
        d[(r["dataset"], r["shift"], r["level"], r["seed"], r["method"])] = r
    return d


def main():
    e3, e6b, e25 = load("e3_shift.json"), load("e6b_shift_baselines.json"), load("e25_l2_stress.json")
    i3, i6, i25 = index(e3), index(e6b), index(e25)
    cells = sorted({(r["dataset"], r["shift"], r["level"]) for r in e6b if r["shift"] != "clean"})
    out = {"n_cells": len(cells), "seeds": list(SEEDS)}

    # ---- per-method means over the 64 shifted cells ----
    per_method = {}
    for m in ["Ephris", "LP"] + L1_METHODS:
        src = i3 if m in ("Ephris", "LP") else i6
        acc = 100 * np.mean([src[(c[0], c[1], c[2], s, m)]["accuracy"] for c in cells for s in SEEDS])
        ece = np.mean([src[(c[0], c[1], c[2], s, m)]["ece"] for c in cells for s in SEEDS])
        per_method[m] = {"l1_acc": round(float(acc), 2), "l1_ece": round(float(ece), 4)}
    for m in L2_METHODS:
        per_method.setdefault(m, {})
        acc = 100 * np.mean([i25[(c[0], c[1], c[2], s, m)]["accuracy"] for c in cells for s in SEEDS])
        ece = np.mean([i25[(c[0], c[1], c[2], s, m)]["ece"] for c in cells for s in SEEDS])
        per_method[m]["l2_acc"] = round(float(acc), 2)
        per_method[m]["l2_ece"] = round(float(ece), 4)
    # GCN: L1 from E3 fixed protocol
    g1 = 100 * np.mean([i3[(c[0], c[1], c[2], s, "GCN")]["accuracy"] for c in cells for s in SEEDS])
    g1e = np.mean([i3[(c[0], c[1], c[2], s, "GCN")]["ece"] for c in cells for s in SEEDS])
    per_method["GCN"]["l1_acc"] = round(float(g1), 2)
    per_method["GCN"]["l1_ece"] = round(float(g1e), 4)
    # paired L2 - L1 per method (192 records)
    deltas = {}
    for m in L1_METHODS:
        a = [i25[(c[0], c[1], c[2], s, m)]["accuracy"] for c in cells for s in SEEDS]
        b = [i6[(c[0], c[1], c[2], s, m)]["accuracy"] for c in cells for s in SEEDS]
        st = paired(a, b)
        ea = [i25[(c[0], c[1], c[2], s, m)]["ece"] for c in cells for s in SEEDS]
        eb = [i6[(c[0], c[1], c[2], s, m)]["ece"] for c in cells for s in SEEDS]
        ste = paired(ea, eb)
        deltas[m] = {"dacc_pp": round(100 * st["mean_diff"], 2),
                     "ci95_pp": [round(100 * st["ci95"][0], 2), round(100 * st["ci95"][1], 2)],
                     "wins": st["wins"], "losses": st["losses"], "p": st["wilcoxon_p"],
                     "dece": round(ste["mean_diff"], 4)}
    out["per_method"] = per_method
    out["l2_minus_l1"] = deltas
    out["gcn_l1_note"] = L1_GCN_NOTE

    # ---- gap to the best baseline ----
    def gap_tables(kind):
        cell_gap, paired_gap, paired_ece = [], [], []
        fam = {f: [] for f in FAMILIES}
        for c in cells:
            eph = np.mean([i3[(c[0], c[1], c[2], s, "Ephris")]["accuracy"] for s in SEEDS])
            if kind == "L1":
                cands = {m: np.mean([i6[(c[0], c[1], c[2], s, m)]["accuracy"] for s in SEEDS])
                         for m in L1_METHODS}
                cands["GCN"] = np.mean([i3[(c[0], c[1], c[2], s, "GCN")]["accuracy"] for s in SEEDS])
            else:
                cands = {m: np.mean([i25[(c[0], c[1], c[2], s, m)]["accuracy"] for s in SEEDS])
                         for m in L2_METHODS}
            cands["LP"] = np.mean([i3[(c[0], c[1], c[2], s, "LP")]["accuracy"] for s in SEEDS])
            b = max(cands, key=cands.get)
            cell_gap.append(100 * (eph - cands[b]))
            fam[c[1]].append(100 * (eph - cands[b]))
            for s in SEEDS:
                er = i3[(c[0], c[1], c[2], s, "Ephris")]
                if kind == "L1":
                    cands_s = {m: i6[(c[0], c[1], c[2], s, m)]["accuracy"] for m in L1_METHODS}
                    cands_s["GCN"] = i3[(c[0], c[1], c[2], s, "GCN")]["accuracy"]
                else:
                    cands_s = {m: i25[(c[0], c[1], c[2], s, m)]["accuracy"] for m in L2_METHODS}
                cands_s["LP"] = i3[(c[0], c[1], c[2], s, "LP")]["accuracy"]
                bs = max(cands_s, key=cands_s.get)
                if kind == "L1":
                    src = i6 if bs in L1_METHODS else i3
                    br = src[(c[0], c[1], c[2], s, bs)]
                else:
                    src = i25 if bs in L2_METHODS else i3
                    br = src[(c[0], c[1], c[2], s, bs)]
                paired_gap.append(er["accuracy"] - br["accuracy"])
                paired_ece.append(er["ece"] - br["ece"])
        st = paired(paired_gap, [0.0] * len(paired_gap))
        ste = paired(paired_ece, [0.0] * len(paired_ece))
        cg = np.array(cell_gap)
        return {
            "cell_mean_gap_pp": round(float(cg.mean()), 2),
            "cell_median_gap_pp": round(float(np.median(cg)), 2),
            "cells_best_or_tied": int((cg >= -1e-9).sum()),
            "paired_n": st["n"], "paired_gap_pp": round(100 * st["mean_diff"], 2),
            "paired_ci95_pp": [round(100 * st["ci95"][0], 2), round(100 * st["ci95"][1], 2)],
            "wins": st["wins"], "losses": st["losses"], "p": st["wilcoxon_p"],
            "dece": round(ste["mean_diff"], 4), "dece_p": ste["wilcoxon_p"],
            "families": {f: {"n": len(fam[f]), "mean_gap_pp": round(float(np.mean(fam[f])), 2)}
                         for f in FAMILIES},
            "non_noise_mean_gap_pp": round(float(np.mean(
                [v for f in FAMILIES if f != "feature_noise" for v in fam[f]])), 2),
        }

    out["gap_l1"] = gap_tables("L1")
    out["gap_l2"] = gap_tables("L2")

    # ---- per-family table: Ephris, best L1 baseline, best L2 baseline, ECE ----
    fam_tbl = {}
    for f in FAMILIES:
        cs = [c for c in cells if c[1] == f]
        eph = 100 * np.mean([i3[(c[0], c[1], c[2], s, "Ephris")]["accuracy"] for c in cs for s in SEEDS])
        eph_e = np.mean([i3[(c[0], c[1], c[2], s, "Ephris")]["ece"] for c in cs for s in SEEDS])
        b1, b2, b1e, b2e = [], [], [], []
        for c in cs:
            c1 = {m: np.mean([i6[(c[0], c[1], c[2], s, m)]["accuracy"] for s in SEEDS]) for m in L1_METHODS}
            c1["GCN"] = np.mean([i3[(c[0], c[1], c[2], s, "GCN")]["accuracy"] for s in SEEDS])
            c1["LP"] = np.mean([i3[(c[0], c[1], c[2], s, "LP")]["accuracy"] for s in SEEDS])
            c2 = {m: np.mean([i25[(c[0], c[1], c[2], s, m)]["accuracy"] for s in SEEDS]) for m in L2_METHODS}
            c2["LP"] = np.mean([i3[(c[0], c[1], c[2], s, "LP")]["accuracy"] for s in SEEDS])
            m1 = max(c1, key=c1.get)
            m2 = max(c2, key=c2.get)
            b1.append(c1[m1])
            b2.append(c2[m2])
            src1 = i6 if m1 in L1_METHODS else i3
            src2 = i25 if m2 in L2_METHODS else i3
            b1e.append(np.mean([src1[(c[0], c[1], c[2], s, m1)]["ece"] for s in SEEDS]))
            b2e.append(np.mean([src2[(c[0], c[1], c[2], s, m2)]["ece"] for s in SEEDS]))
        fam_tbl[f] = {
            "n_cells": len(cs), "ephris_acc": round(float(eph), 2),
            "best_l1_acc": round(float(100 * np.mean(b1)), 2),
            "gap_l1_pp": round(float(eph - 100 * np.mean(b1)), 2),
            "best_l2_acc": round(float(100 * np.mean(b2)), 2),
            "gap_l2_pp": round(float(eph - 100 * np.mean(b2)), 2),
            "ephris_ece": round(float(eph_e), 4),
            "best_l1_ece": round(float(np.mean(b1e)), 4),
            "best_l2_ece": round(float(np.mean(b2e)), 4),
        }
    out["families"] = fam_tbl

    with open(os.path.join(OUT, "e25_l2_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    L = ["# E25: L2-normalized hardened baselines on the 64-cell shift suite", "",
         f"cells: {len(cells)} (4 graphs x 16 shifts), seeds 42/0/1; " + L1_GCN_NOTE, "",
         "| method | L1 acc (%) | L2 acc (%) | L2 - L1 (pp) | 95% CI | L1 ECE | L2 ECE |",
         "|---|---|---|---|---|---|---|"]
    for m in ["Ephris", "LP"] + L2_METHODS:
        pm = per_method[m]
        if m in ("Ephris", "LP"):
            L.append(f"| {m} | {pm['l1_acc']:.2f} | - | - | - | {pm['l1_ece']:.4f} | - |")
        elif m == "GCN":
            L.append(f"| GCN | {pm['l1_acc']:.2f} | {pm['l2_acc']:.2f} | - | - | {pm['l1_ece']:.4f} | {pm['l2_ece']:.4f} |")
        else:
            d = deltas[m]
            L.append(f"| {m} | {pm['l1_acc']:.2f} | {pm['l2_acc']:.2f} | {d['dacc_pp']:+.2f} | "
                     f"[{d['ci95_pp'][0]:+.2f}, {d['ci95_pp'][1]:+.2f}] | {pm['l1_ece']:.4f} | {pm['l2_ece']:.4f} |")
    L.append("")
    for tag, key in (("L1 inputs", "gap_l1"), ("L2 inputs", "gap_l2")):
        g = out[key]
        L.append(f"Ephris - best baseline ({tag}): cell mean {g['cell_mean_gap_pp']:+.2f} pp, median "
                 f"{g['cell_median_gap_pp']:+.2f}, best/tied {g['cells_best_or_tied']}/{len(cells)}; "
                 f"paired n={g['paired_n']}, {g['paired_gap_pp']:+.2f} pp, 95% CI "
                 f"[{g['paired_ci95_pp'][0]:+.2f}, {g['paired_ci95_pp'][1]:+.2f}], "
                 f"wins/losses {g['wins']}/{g['losses']}, p={g['p']}; dECE {g['dece']:+.4f} "
                 f"(p={g['dece_p']}); non-noise mean {g['non_noise_mean_gap_pp']:+.2f} pp.")
        L.append("")
    L.append("| family | n | Ephris | best L1 | gap L1 | best L2 | gap L2 | Ephris ECE | best L1 ECE | best L2 ECE |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for f in FAMILIES:
        r = fam_tbl[f]
        L.append(f"| {f} | {r['n_cells']} | {r['ephris_acc']:.2f} | {r['best_l1_acc']:.2f} | "
                 f"{r['gap_l1_pp']:+.2f} | {r['best_l2_acc']:.2f} | {r['gap_l2_pp']:+.2f} | "
                 f"{r['ephris_ece']:.4f} | {r['best_l1_ece']:.4f} | {r['best_l2_ece']:.4f} |")
    L.append("")
    L.append("Source: `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`, "
             "`outputs/e25_l2_tuning.json`, `outputs/e25_l2_stress.json`; script `e25_l2_analyze.py`.")
    with open(os.path.join(OUT, "e25_l2_stats.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
