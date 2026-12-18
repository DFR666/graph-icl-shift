"""Summarize E3 structure-shift stress test: accuracy, OOD gap, ECE gap, robustness ranking.

Definitions
- OOD gap (pp) = clean accuracy - shifted accuracy; positive means degradation.
- ECE gap = shifted ECE - clean ECE; positive means worse calibration.
- Homophily is swept on a common target grid {0.7, 0.5, 0.3, 0.2} for every graph.
  Direction relative to the original homophily: Cora 0.81 (down), Reed98 0.45 (down
  for 0.3/0.2, up for 0.5/0.7), WebKB 0.06-0.18 (up).
- Cross-dataset means use the four graphs on which every method (including GILT)
  has results: Cora, Cornell, Texas, Wisconsin. Reed98 is reported per graph.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

DATASETS = ["cora", "cornell", "texas", "wisconsin", "reed98"]
CORE = ["cora", "cornell", "texas", "wisconsin"]
METHODS = ["Ephris", "GILT", "GCN", "SAGE", "APPNP", "LP", "MLP"]
SHIFTS = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]
HOMO_GRID = ["h0.7", "h0.5", "h0.3", "h0.2"]


def load(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return []
    return [r for r in json.load(open(path, encoding="utf-8")) if "error" not in r]


def mean(vals):
    return float(np.mean(vals)) if vals else float("nan")


def main():
    rows = load("e3_shift.json") + load("e3_gilt.json")
    print("E3 records", len(rows))
    clean = {}
    for ds in DATASETS:
        for m in METHODS:
            acc = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == "clean"
                   and r["method"] == m]
            ece = [r["ece"] for r in rows if r["dataset"] == ds and r["shift"] == "clean"
                   and r["method"] == m]
            if acc:
                clean[(ds, m)] = (mean(acc), mean(ece))
    methods_present = [m for m in METHODS if any((ds, m) in clean for ds in DATASETS)]

    def cell_acc(ds, shift, level, m):
        vals = [r["accuracy"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                and r["level"] == level and r["method"] == m]
        return mean(vals) if vals else None

    def cell_ece(ds, shift, level, m):
        vals = [r["ece"] for r in rows if r["dataset"] == ds and r["shift"] == shift
                and r["level"] == level and r["method"] == m]
        return mean(vals) if vals else None

    def levels_for(shift):
        seen = []
        for r in rows:
            if r["shift"] == shift and r["level"] not in seen:
                seen.append(r["level"])
        if shift == "homophily":
            seen = [lv for lv in seen if lv in HOMO_GRID]
        return seen

    lines = ["# E3 structure-shift stress test", "",
             "Mean over seeds 42, 0, 1. OOD gap (pp) = clean - shifted accuracy "
             "(positive = degradation). ECE gap = shifted - clean ECE.",
             "Homophily is swept on the common target grid h in {0.7, 0.5, 0.3, 0.2}; "
             "original homophily: Cora 0.81 (all shifts decrease h), Reed98 0.45, "
             "WebKB 0.06-0.18 (shifts increase h).",
             "Cross-dataset means use Cora + Cornell + Texas + Wisconsin (the four graphs "
             "on which every method, including GILT, was run). Reed98 is reported per graph.",
             ""]

    # clean table
    lines.append("## Clean accuracy (%) / ECE")
    lines.append("")
    lines.append("| Dataset | " + " | ".join(methods_present) + " |")
    lines.append("| --- |" + " --- |" * len(methods_present))
    for ds in DATASETS:
        cells = []
        for m in methods_present:
            if (ds, m) in clean:
                cells.append(f"{100 * clean[(ds, m)][0]:.2f} / {clean[(ds, m)][1]:.3f}")
            else:
                cells.append("—")
        lines.append(f"| {ds} | " + " | ".join(cells) + " |")
    lines.append("")

    # per-dataset shift tables (accuracy mean, gap in parentheses)
    for ds in DATASETS:
        lines.append(f"## {ds}: accuracy % (OOD gap pp) by shift")
        lines.append("")
        lines.append("| Shift | Level | " + " | ".join(methods_present) + " |")
        lines.append("| --- | --- |" + " --- |" * len(methods_present))
        for shift in SHIFTS:
            for level in levels_for(shift):
                if not any(r["dataset"] == ds and r["shift"] == shift and r["level"] == level
                           for r in rows):
                    continue
                cells = []
                for m in methods_present:
                    mu = cell_acc(ds, shift, level, m)
                    if mu is None or (ds, m) not in clean:
                        cells.append("—")
                        continue
                    gap = 100 * (clean[(ds, m)][0] - mu)
                    cells.append(f"{100 * mu:.2f} ({gap:+.2f})")
                lines.append(f"| {shift} | {level} | " + " | ".join(cells) + " |")
        lines.append("")

    # average accuracy and gap over the four core datasets per shift level
    lines.append("## Average over Cora+Cornell+Texas+Wisconsin: shifted accuracy % (OOD gap pp)")
    lines.append("")
    for shift in SHIFTS:
        lines.append(f"### {shift}")
        lines.append("")
        lines.append("| Level | " + " | ".join(methods_present) + " |")
        lines.append("| --- |" + " --- |" * len(methods_present))
        for level in levels_for(shift):
            cells = []
            for m in methods_present:
                accs, gaps = [], []
                for ds in CORE:
                    mu = cell_acc(ds, shift, level, m)
                    if mu is not None and (ds, m) in clean:
                        accs.append(mu)
                        gaps.append(clean[(ds, m)][0] - mu)
                if len(accs) == len(CORE):
                    cells.append(f"{100 * mean(accs):.2f} ({100 * mean(gaps):+.2f})")
                else:
                    cells.append("—")
            lines.append(f"| {level} | " + " | ".join(cells) + " |")
        lines.append("")

    # average ECE gap over the four core datasets
    lines.append("## Average ECE gap (shifted - clean) over Cora+Cornell+Texas+Wisconsin")
    lines.append("")
    for shift in SHIFTS:
        lines.append(f"### {shift}")
        lines.append("")
        lines.append("| Level | " + " | ".join(methods_present) + " |")
        lines.append("| --- |" + " --- |" * len(methods_present))
        for level in levels_for(shift):
            cells = []
            for m in methods_present:
                gaps = []
                for ds in CORE:
                    mu = cell_ece(ds, shift, level, m)
                    if mu is not None and (ds, m) in clean:
                        gaps.append(mu - clean[(ds, m)][1])
                cells.append(f"{mean(gaps):+.3f}" if len(gaps) == len(CORE) else "—")
            lines.append(f"| {level} | " + " | ".join(cells) + " |")
        lines.append("")

    # robustness summary by shift family (mean accuracy across core datasets and levels)
    lines.append("## Robustness summary (Cora+Cornell+Texas+Wisconsin)")
    lines.append("")
    lines.append("Mean shifted accuracy % (mean OOD gap pp, worst-case gap pp) across levels of each shift family.")
    lines.append("")
    lines.append("| Shift family | " + " | ".join(methods_present) + " |")
    lines.append("| --- |" + " --- |" * len(methods_present))
    for shift in SHIFTS:
        levels = levels_for(shift)
        cells = []
        for m in methods_present:
            accs, gaps = [], []
            for ds in CORE:
                for level in levels:
                    mu = cell_acc(ds, shift, level, m)
                    if mu is not None and (ds, m) in clean:
                        accs.append(mu)
                        gaps.append(100 * (clean[(ds, m)][0] - mu))
            if len(accs) == len(CORE) * len(levels) and accs:
                cells.append(f"{100 * mean(accs):.2f} ({mean(gaps):+.2f}, {max(gaps):+.2f})")
            else:
                cells.append("—")
        lines.append(f"| {shift} | " + " | ".join(cells) + " |")
    lines.append("")

    # worst-case and mean gap over all non-clean configs excluding budget (distribution shifts only)
    lines.append("## Distribution-shift summary (homophily + feature_noise + query_prior + context_imbalance + degree)")
    lines.append("")
    lines.append("| Method | mean acc % | mean gap pp | worst gap pp | best-method count |")
    lines.append("| --- | --- | --- | --- | --- |")
    dist_shifts = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree"]
    cells_grid = []
    for shift in dist_shifts:
        for level in levels_for(shift):
            cells_grid.append((shift, level))
    best_count = {m: 0 for m in methods_present}
    for shift, level in cells_grid:
        for ds in CORE:
            scores = {m: cell_acc(ds, shift, level, m) for m in methods_present}
            scores = {m: v for m, v in scores.items() if v is not None}
            if scores:
                best = max(scores, key=scores.get)
                best_count[best] += 1
    for m in methods_present:
        accs, gaps = [], []
        for ds in CORE:
            for shift, level in cells_grid:
                mu = cell_acc(ds, shift, level, m)
                if mu is not None and (ds, m) in clean:
                    accs.append(mu)
                    gaps.append(100 * (clean[(ds, m)][0] - mu))
        lines.append(f"| {m} | {100 * mean(accs):.2f} | {mean(gaps):+.2f} | {max(gaps):+.2f} | {best_count[m]} |")
    lines.append("")

    # E3c feature-noise normalization control
    ctrl = load("e3c_noise_control.json")
    if ctrl:
        lines.append("## E3c feature-noise control: input normalization (mean over Cora+Cornell+Texas+Wisconsin)")
        lines.append("")
        lines.append("Accuracy % (mean over 2 seeds). l1 = E3 protocol (row L1, official demo); "
                     "l2 = row L2; zscore = per-feature standardization; pca = top-128 SVD + column standardization. "
                     "Ephris (raw features) and GILT (PCA+batchnorm) from E3 are listed for reference.")
        lines.append("")
        levels = ["none", "snr20", "snr10", "snr5", "snr2"]
        ref_methods = ["Ephris", "GILT", "GCN", "SAGE", "MLP"]
        tf_methods = []
        for kind in ["GCN", "SAGE", "MLP"]:
            for tf in ["l2", "zscore", "pca"]:
                tf_methods.append(f"{kind}-{tf}")
        lines.append("| Method | " + " | ".join(levels) + " |")
        lines.append("| --- |" + " --- |" * len(levels))
        ref_labels = {"Ephris": "Ephris (raw features)", "GILT": "GILT (PCA+BN)",
                      "GCN": "GCN-l1", "SAGE": "SAGE-l1", "MLP": "MLP-l1"}
        for m in ref_methods:
            vals = []
            for lv in levels:
                sh, level = ("clean", "none") if lv == "none" else ("feature_noise", lv)
                accs = [cell_acc(ds, sh, level, m) for ds in CORE]
                accs = [a for a in accs if a is not None]
                vals.append(f"{100 * mean(accs):.2f}" if len(accs) == len(CORE) else "—")
            lines.append(f"| {ref_labels[m]} | " + " | ".join(vals) + " |")
        for m in tf_methods:
            vals = []
            for lv in levels:
                sh, level = ("clean", "none") if lv == "none" else ("feature_noise", lv)
                accs = [r["accuracy"] for r in ctrl if r["dataset"] in CORE and r["shift"] == sh
                        and r["level"] == level and r["method"] == m]
                vals.append(f"{100 * mean(accs):.2f}" if accs else "—")
            lines.append(f"| {m} | " + " | ".join(vals) + " |")
        lines.append("")

    path = os.path.join(OUT, "e3_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", path)

    # console: clean + per-family summary + distribution summary
    text = "\n".join(lines)
    for header in ["## Clean accuracy", "## Robustness summary", "## Distribution-shift summary", "## E3c feature-noise control"]:
        i = text.find(header)
        j = text.find("\n## ", i + 5)
        print(text[i:j if j > 0 else len(text)])


if __name__ == "__main__":
    main()
