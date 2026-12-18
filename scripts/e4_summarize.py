"""Summarize E4 fixes (F2/F3) and F1 context selection; check gate G4."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

DATASETS = ["cora", "cornell", "texas", "wisconsin"]
FIX_METHODS = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]
SHIFT_ORDER = ["clean", "homophily", "feature_noise", "query_prior", "context_imbalance", "budget"]


def load(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return []
    return [r for r in json.load(open(path, encoding="utf-8")) if "error" not in r]


def mean(v):
    return float(np.mean(v)) if v else float("nan")


def summarize_fixes(rows):
    lines = ["## E4 F2/F3: training-free fixes", "",
             "All numbers are mean over seeds 42, 0 and four graphs unless noted. "
             "Ephris = full context; Ephris-75 = matched control (same 75% fit-context as F2/F3); "
             "F2 = context-CV lambda fusion with LP; F3 = context temperature scaling; "
             "F2+F3 = both.", ""]
    if not rows:
        return lines
    # table by shift/level
    lines.append("| Shift | Level | " + " | ".join(FIX_METHODS) + " |")
    lines.append("| --- | --- |" + " --- |" * len(FIX_METHODS))
    cells = []
    for shift in SHIFT_ORDER:
        levels = []
        for r in rows:
            if r["shift"] == shift and r["level"] not in levels:
                levels.append(r["level"])
        for level in levels:
            acc_cells, ece_cells = [], []
            for m in FIX_METHODS:
                acc = [r["accuracy"] for r in rows if r["shift"] == shift and r["level"] == level
                       and r["method"] == m]
                ece = [r["ece"] for r in rows if r["shift"] == shift and r["level"] == level
                       and r["method"] == m]
                acc_cells.append(100 * mean(acc))
                ece_cells.append(mean(ece))
            cells.append((shift, level, acc_cells, ece_cells))
    for shift, level, acc, ece in cells:
        lines.append(f"| {shift} | {level} | " + " | ".join(
            f"{a:.2f} / {e:.3f}" for a, e in zip(acc, ece)) + " |")
    lines.append("")

    # aggregate deltas vs Ephris-75 and Ephris
    lines.append("## Delta vs matched control Ephris-75 (pp) and ECE change")
    lines.append("")
    lines.append("| Shift | Level | F2 dAcc | F3 dAcc | F3a dAcc | F2+F3 dAcc | F2 dECE | F3 dECE | F3a dECE | F2+F3 dECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for shift, level, acc, ece in cells:
        base_a, base_e = acc[1], ece[1]
        d = [acc[2] - base_a, acc[3] - base_a, acc[4] - base_a, acc[5] - base_a]
        de = [ece[2] - base_e, ece[3] - base_e, ece[4] - base_e, ece[5] - base_e]
        lines.append(f"| {shift} | {level} | " + " | ".join(f"{x:+.2f}" for x in d) + " | "
                     + " | ".join(f"{x:+.3f}" for x in de) + " |")
    lines.append("")

    # overall summary across all non-clean configs
    lines.append("## Overall (all shifted configs, 4 graphs)")
    lines.append("")
    lines.append("| Method | mean acc % | mean ECE | vs Ephris-75 acc pp | vs Ephris-75 ECE |")
    lines.append("| --- | --- | --- | --- | --- |")
    shifted = [r for r in rows if r["shift"] != "clean"]
    base_a = mean([r["accuracy"] for r in shifted if r["method"] == "Ephris-75"])
    base_e = mean([r["ece"] for r in shifted if r["method"] == "Ephris-75"])
    overall = {}
    for m in FIX_METHODS:
        a = mean([r["accuracy"] for r in shifted if r["method"] == m])
        e = mean([r["ece"] for r in shifted if r["method"] == m])
        overall[m] = (a, e)
        lines.append(f"| {m} | {100 * a:.2f} | {e:.4f} | {100 * (a - base_a):+.2f} | {e - base_e:+.4f} |")
    lines.append("")

    # per-dataset shifted summary
    lines.append("## Per-graph shifted summary: mean acc % / mean ECE")
    lines.append("")
    lines.append("| Graph | " + " | ".join(FIX_METHODS) + " |")
    lines.append("| --- |" + " --- |" * len(FIX_METHODS))
    for ds in DATASETS:
        cells_ds = []
        for m in FIX_METHODS:
            a = [r["accuracy"] for r in shifted if r["dataset"] == ds and r["method"] == m]
            e = [r["ece"] for r in shifted if r["dataset"] == ds and r["method"] == m]
            cells_ds.append(f"{100 * mean(a):.2f} / {mean(e):.3f}" if a else "—")
        lines.append(f"| {ds} | " + " | ".join(cells_ds) + " |")
    lines.append("")

    # per-shift-family summary of deltas vs Ephris-75
    lines.append("## Per-shift-family mean delta vs Ephris-75")
    lines.append("")
    lines.append("| Shift family | F2 dAcc | F3 dAcc | F3a dAcc | F2+F3 dAcc | F2 dECE | F3 dECE | F3a dECE | F2+F3 dECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for shift in SHIFT_ORDER:
        if shift == "clean":
            continue
        sub = [r for r in rows if r["shift"] == shift]
        if not sub:
            continue
        vals_a, vals_e = [], []
        for m in ["Ephris-75", "Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]:
            vals_a.append(mean([r["accuracy"] for r in sub if r["method"] == m]))
            vals_e.append(mean([r["ece"] for r in sub if r["method"] == m]))
        lines.append(f"| {shift} | " + " | ".join(
            f"{100 * (vals_a[i] - vals_a[0]):+.2f}" for i in (1, 2, 3, 4)) + " | "
            + " | ".join(f"{vals_e[i] - vals_e[0]:+.4f}" for i in (1, 2, 3, 4)) + " |")
    lines.append("")

    # G4 check per shifted cell (dataset x config), fixes vs matched Ephris-75
    lines.append("## G4 check (per graph x shifted config, fix vs matched Ephris-75)")
    lines.append("")
    keys = sorted({(r["dataset"], r["shift"], r["level"]) for r in shifted})
    counts = {"F2": [0, 0], "F3": [0, 0], "F3a": [0, 0], "F2+F3": [0, 0]}
    method_map = {"F2": "Ephris+F2", "F3": "Ephris+F3", "F3a": "Ephris+F3a",
                  "F2+F3": "Ephris+F2+F3"}
    for name, m in method_map.items():
        for ds, shift, level in keys:
            a = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                 and r["level"] == level and r["method"] == m]
            b = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                 and r["level"] == level and r["method"] == "Ephris-75"]
            ea = [r["ece"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                  and r["level"] == level and r["method"] == m]
            eb = [r["ece"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                  and r["level"] == level and r["method"] == "Ephris-75"]
            if not a or not b:
                continue
            da = 100 * (mean(a) - mean(b))
            de = mean(ea) - mean(eb)
            ok_acc = da >= 2.0
            ok_ece = (de <= -0.2 * mean(eb)) and da >= 0.0
            if ok_acc or ok_ece:
                counts[name][0] += 1
            if ok_acc:
                counts[name][1] += 1
    lines.append("| Fix | cells passing G4 (acc>=+2pp or ECE -20% with acc not lower) | of which acc>=+2pp | total cells |")
    lines.append("| --- | --- | --- | --- |")
    for name in ["F2", "F3", "F3a", "F2+F3"]:
        lines.append(f"| {name} | {counts[name][0]} | {counts[name][1]} | {len(keys)} |")
    lines.append("")
    return lines


def summarize_f1(rows):
    lines = ["## E4 F1: structure-aware context selection (PPR vs random, k=5)", ""]
    if not rows:
        return lines
    levels = []
    for r in rows:
        key = (r["shift"], r["level"])
        if key not in levels:
            levels.append(key)
    lines.append("| Shift | Level | " + " | ".join(DATASETS) + " | mean delta (pp) |")
    lines.append("| --- | --- |" + " --- |" * (len(DATASETS) + 1))
    deltas = []
    for shift, level in levels:
        cells, ds_delta = [], []
        for ds in DATASETS:
            a = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                 and r["level"] == level and r["strategy"] == "ppr"]
            b = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                 and r["level"] == level and r["strategy"] == "random"]
            if a and b:
                d = 100 * (mean(a) - mean(b))
                ds_delta.append(d)
                cells.append(f"{100 * mean(a):.2f} / {100 * mean(b):.2f} ({d:+.2f})")
            else:
                cells.append("—")
        if ds_delta:
            deltas.append(mean(ds_delta))
            cells.append(f"{mean(ds_delta):+.2f}")
        else:
            cells.append("—")
        lines.append(f"| {shift} | {level} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(f"Mean PPR - random delta over all cells: {mean(deltas):+.2f} pp")
    lines.append("")
    return lines


def main():
    fix_rows = load("e4_fixes.json")
    f1_rows = load("e4_f1.json")
    print("e4_fixes records", len(fix_rows), "e4_f1 records", len(f1_rows))
    lines = ["# E4 training-free fixes and context selection", ""]
    lines += summarize_fixes(fix_rows)
    lines += summarize_f1(f1_rows)
    path = os.path.join(OUT, "e4_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", path)
    text = "\n".join(lines)
    for h in ["## Overall (all shifted configs", "## Per-shift-family mean delta", "## G4 check", "## E4 F1"]:
        i = text.find(h)
        if i >= 0:
            j = text.find("\n## ", i + 5)
            print(text[i:j if j > 0 else len(text)])


if __name__ == "__main__":
    main()
