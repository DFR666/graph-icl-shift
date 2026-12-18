"""E6/E7 summary: hardened baselines (CV-selected lr/width, 200 epochs, GPRGNN/H2GCN)
vs the original E1 baselines and vs Ephris, on seven graphs."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
DATASETS = ["cora", "citeseer", "pubmed", "cornell", "texas", "wisconsin", "reed98"]
HARD = ["GCN", "GAT", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN"]
NEW = ["citeseer", "pubmed"]


def load(name):
    p = os.path.join(OUT, name)
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def stats(rows, ds, reg, m, key="accuracy"):
    v = [r[key] for r in rows if r["dataset"] == ds and r["regime"] == reg and r["method"] == m]
    if not v:
        return None
    return 100 * float(np.mean(v)), 100 * float(np.std(v))


def main():
    e1 = load("e1_baselines.json")
    e6 = load("e6_hardened_baselines.json")
    e7 = load("e7_new_graphs.json")
    lines = ["# E6/E7 hardened baselines summary (7 graphs)", ""]
    datasets = [d for d in DATASETS if any(r["dataset"] == d for r in e6 + e7)]
    for reg in ("high", "low"):
        lines.append(f"## Regime: {reg}")
        lines.append("")
        lines.append("### Accuracy (%) mean ± std")
        lines.append("")
        cols = ["Ephris"] + HARD + ["LP"]
        lines.append("| Dataset | " + " | ".join(cols) + " |")
        lines.append("| --- | " + " | ".join(["---"] * len(cols)) + " |")
        for ds in datasets:
            vals = []
            for m in cols:
                if ds in NEW:
                    s = stats(e7, ds, reg, m)
                elif m == "Ephris":
                    s = stats(e1, ds, reg, "Ephris")
                elif m == "LP":
                    s = stats(e1, ds, reg, "LP")
                else:
                    s = stats(e6, ds, reg, m)
                vals.append("—" if s is None else f"{s[0]:.2f} ± {s[1]:.2f}")
            lines.append(f"| {ds} | " + " | ".join(vals) + " |")
        lines.append("")
        lines.append("### Best baseline vs Ephris (accuracy, pp)")
        lines.append("")
        lines.append("| Dataset | Best baseline | Best acc | Ephris acc | Ephris − best |")
        lines.append("| --- | --- | --- | --- | --- |")
        for ds in datasets:
            ep = stats(e7, ds, reg, "Ephris") if ds in NEW else stats(e1, ds, reg, "Ephris")
            if ep is None:
                continue
            cands = []
            for m in HARD:
                s = stats(e7, ds, reg, m) if ds in NEW else stats(e6, ds, reg, m)
                if s is not None:
                    cands.append((s[0], m))
            if not cands:
                continue
            best_acc, best_m = max(cands)
            lines.append(f"| {ds} | {best_m} | {best_acc:.2f} | {ep[0]:.2f} | {ep[0]-best_acc:+.2f} |")
        lines.append("")
    text = "\n".join(lines)
    with open(os.path.join(OUT, "e6_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
