"""Summarize E1b GILT results and compare against E1 methods."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
DATASETS = ["cornell", "texas", "wisconsin", "reed98", "cora"]
REGIMES = ["high", "low"]
SEEDS = [42, 0, 1, 2, 3]


def main():
    e1 = json.load(open(os.path.join(OUT, "e1_baselines.json"), encoding="utf-8"))
    gil = json.load(open(os.path.join(OUT, "e1b_gilt.json"), encoding="utf-8"))
    ok_g = [r for r in gil if "error" not in r]
    print(f"GILT records={len(gil)} ok={len(ok_g)}")
    counts = defaultdict(int)
    for r in ok_g:
        counts[(r["dataset"], r["regime"])] += 1
    print("group counts ok" if all(v == 5 for v in counts.values()) and len(counts) == 10
          else f"BAD {counts}")

    lines = ["# E1b GILT second backbone", "",
             "GILT (released checkpoint, GILT preprocessing, TTA 5 aug + original, probability mean).",
             "Same splits as E1 (high: 50% context per class; low: 5 per class); seeds 42,0,1,2,3.", ""]
    for regime in REGIMES:
        lines.append(f"## Regime: {regime}")
        lines.append("")
        for metric, label in (("accuracy", "Accuracy (%)"), ("macro_f1", "Macro-F1 (%)"),
                              ("ece", "ECE")):
            lines.append(f"### {label}")
            lines.append("")
            lines.append("| Dataset | GILT | Ephris | GCN | SAGE | MLP |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for ds in DATASETS:
                cells = []
                for method in ("GILT", "Ephris", "GCN", "SAGE", "MLP"):
                    if method == "GILT":
                        vals = [r[metric] for r in ok_g if r["dataset"] == ds
                                and r["regime"] == regime and r[metric] is not None]
                    else:
                        vals = [r[metric] for r in e1 if r["dataset"] == ds
                                and r["regime"] == regime and r["method"] == method
                                and r[metric] is not None]
                    if not vals:
                        cells.append("—")
                    else:
                        mu, sd = float(np.mean(vals)), float(np.std(vals))
                        cells.append(f"{mu:.3f} ± {sd:.3f}" if metric == "ece"
                                     else f"{100 * mu:.2f} ± {100 * sd:.2f}")
                lines.append(f"| {ds} | " + " | ".join(cells) + " |")
            lines.append("")
    # paired delta GILT vs Ephris
    lines.append("## Mean accuracy delta (GILT − Ephris) over 25 cells per regime")
    lines.append("")
    lines.append("| Regime | Mean Δ (pp) | GILT better | Ephris better |")
    lines.append("| --- | --- | --- | --- |")
    for regime in REGIMES:
        d = []
        for ds in DATASETS:
            for seed in SEEDS:
                a = [r["accuracy"] for r in ok_g if r["dataset"] == ds and r["regime"] == regime
                     and r["seed"] == seed]
                b = [r["accuracy"] for r in e1 if r["dataset"] == ds and r["regime"] == regime
                     and r["seed"] == seed and r["method"] == "Ephris"]
                if a and b:
                    d.append(a[0] - b[0])
        d = np.array(d)
        lines.append(f"| {regime} | {100 * d.mean():+.2f} | {int((d > 0).sum())} | "
                     f"{int((d < 0).sum())} |")
    lines.append("")
    path = os.path.join(OUT, "e1b_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", path)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
