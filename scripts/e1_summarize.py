"""Summarize E1 baselines: mean/std tables, sanity checks, markdown report."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

METHODS = ["Ephris", "GCN", "GAT", "SAGE", "APPNP", "LP", "MLP"]
DATASETS = ["cornell", "texas", "wisconsin", "reed98", "cora"]
REGIMES = ["high", "low"]


def main():
    rows = json.load(open(os.path.join(OUT, "e1_baselines.json"), encoding="utf-8"))
    ok = [r for r in rows if "error" not in r]
    errs = [r for r in rows if "error" in r]
    print(f"records={len(rows)} ok={len(ok)} errors={len(errs)}")

    # sanity: expected 7 methods x 5 seeds per dataset/regime
    counts = defaultdict(int)
    for r in ok:
        counts[(r["dataset"], r["regime"])] += 1
    bad = {k: v for k, v in counts.items() if v != 35}
    print("group counts ok" if not bad else f"BAD COUNTS {bad}")

    # E0 reference check
    ref = [r for r in ok if r["dataset"] == "cornell" and r["regime"] == "high"
           and r["seed"] == 42 and r["method"] == "Ephris"][0]
    print(f"Cornell high seed42 Ephris acc={ref['accuracy']:.4f} query={ref['n_query']} (E0: 0.8152 / 92)")

    # metric range checks
    for metric in ("accuracy", "macro_f1", "ece"):
        vals = np.array([r[metric] for r in ok], dtype=float)
        assert np.isfinite(vals).all() and vals.min() >= -1e-9 and vals.max() <= 1 + 1e-9, metric

    lines = ["# E1 baselines summary", "",
             "Ephris vs GCN/GAT/GraphSAGE/APPNP/LP/MLP on five public graphs.",
             "High: 50% labeled context per class; Low: 5 labeled nodes per class.",
             "Mean ± std over seeds 42, 0, 1, 2, 3 (population std).", ""]
    agg = {}
    for regime in REGIMES:
        lines.append(f"## Regime: {regime}")
        lines.append("")
        for metric, label in (("accuracy", "Accuracy (%)"), ("macro_f1", "Macro-F1 (%)"),
                              ("ece", "ECE (lower better)"), ("auroc", "ROC-AUC (%)")):
            if metric == "auroc":
                lines.append("### ROC-AUC (%) — binary Reed98 only")
            else:
                lines.append(f"### {label}")
            lines.append("")
            header = "| Dataset | " + " | ".join(METHODS) + " |"
            lines.append(header)
            lines.append("| --- |" + " --- |" * len(METHODS))
            for ds in DATASETS:
                if metric == "auroc" and ds != "reed98":
                    continue
                cells = []
                for m in METHODS:
                    vals = [r[metric] for r in ok if r["dataset"] == ds and r["regime"] == regime
                            and r["method"] == m and r[metric] is not None]
                    if not vals:
                        cells.append("—")
                        continue
                    mu, sd = float(np.mean(vals)), float(np.std(vals))
                    agg[(regime, ds, m, metric)] = (mu, sd)
                    if metric == "ece":
                        cells.append(f"{mu:.3f} ± {sd:.3f}")
                    elif metric == "auroc":
                        cells.append(f"{100 * mu:.2f} ± {100 * sd:.2f}")
                    else:
                        cells.append(f"{100 * mu:.2f} ± {100 * sd:.2f}")
                lines.append(f"| {ds} | " + " | ".join(cells) + " |")
            lines.append("")

    # timing
    lines.append("## Mean wall-clock seconds per fit/predict")
    lines.append("")
    lines.append("| Dataset | Regime | " + " | ".join(METHODS) + " |")
    lines.append("| --- | --- |" + " --- |" * len(METHODS))
    for ds in DATASETS:
        for regime in REGIMES:
            cells = []
            for m in METHODS:
                vals = [r["seconds"] for r in ok if r["dataset"] == ds and r["regime"] == regime
                        and r["method"] == m]
                cells.append(f"{np.mean(vals):.2f}" if vals else "—")
            lines.append(f"| {ds} | {regime} | " + " | ".join(cells) + " |")
    lines.append("")

    # wins: how often each method is best accuracy per dataset/regime/seed
    wins = defaultdict(int)
    for ds in DATASETS:
        for regime in REGIMES:
            for seed in (42, 0, 1, 2, 3):
                best, best_m = -1.0, None
                for m in METHODS:
                    rec = [r for r in ok if r["dataset"] == ds and r["regime"] == regime
                           and r["seed"] == seed and r["method"] == m]
                    if rec and rec[0]["accuracy"] > best:
                        best, best_m = rec[0]["accuracy"], m
                wins[best_m] += 1
    lines.append("## Best-accuracy count over 50 dataset/regime/seed cells")
    lines.append("")
    lines.append("| Method | Best count |")
    lines.append("| --- | --- |")
    for m in METHODS:
        lines.append(f"| {m} | {wins.get(m, 0)} |")
    lines.append("")

    # paired comparison Ephris vs each baseline (mean accuracy delta over 50 cells)
    lines.append("## Mean accuracy delta (Ephris − baseline) over 50 cells")
    lines.append("")
    lines.append("| Baseline | Mean Δ (pp) | Ephris better | Baseline better | Ties |")
    lines.append("| --- | --- | --- | --- | --- |")
    for m in METHODS[1:]:
        deltas = []
        for ds in DATASETS:
            for regime in REGIMES:
                for seed in (42, 0, 1, 2, 3):
                    a = [r["accuracy"] for r in ok if r["dataset"] == ds and r["regime"] == regime
                         and r["seed"] == seed and r["method"] == "Ephris"]
                    b = [r["accuracy"] for r in ok if r["dataset"] == ds and r["regime"] == regime
                         and r["seed"] == seed and r["method"] == m]
                    if a and b:
                        deltas.append(a[0] - b[0])
        d = np.array(deltas)
        lines.append(f"| {m} | {100 * d.mean():+.2f} | {int((d > 0).sum())} | "
                     f"{int((d < 0).sum())} | {int((d == 0).sum())} |")
    lines.append("")

    with open(os.path.join(OUT, "e1_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", os.path.join(OUT, "e1_summary.md"))
    print("\n".join(lines[lines.index("## Best-accuracy count over 50 dataset/regime/seed cells"):]))


if __name__ == "__main__":
    main()
