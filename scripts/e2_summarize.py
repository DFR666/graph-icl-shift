"""Summarize E2a (CSBM grid) and E2b (label-budget curves)."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

MAIN_METHODS = ["Ephris", "Ephris-noEdge", "GCN", "GCN-noEdge", "SAGE", "APPNP", "LP", "MLP"]
BUDGET_METHODS = ["Ephris", "GCN", "SAGE", "APPNP", "LP", "MLP"]


def load(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return []
    return [r for r in json.load(open(path, encoding="utf-8")) if "error" not in r]


def fmt(vals):
    if not vals:
        return "—"
    return f"{100 * np.mean(vals):.2f} ± {100 * np.std(vals):.2f}"


def main():
    e2 = load("e2_synthetic.json")
    e2b = load("e2b_budget.json")
    lines = ["# E2 synthetic CSBM: structural bias and label budget", ""]
    lines.append(f"E2a records={len(e2)}; E2b records={len(e2b)}")
    lines.append("")

    # --- accuracy vs homophily at s=1 ---
    for regime in ("high", "low"):
        lines.append(f"## E2a accuracy (%) vs homophily (s=1.0, {regime} regime)")
        lines.append("")
        lines.append("| h (target) | " + " | ".join(MAIN_METHODS) + " |")
        lines.append("| --- |" + " --- |" * len(MAIN_METHODS))
        for h in (0.1, 0.3, 0.5, 0.7, 0.9):
            cells = []
            for m in MAIN_METHODS:
                vals = [r["accuracy"] for r in e2 if r["regime"] == regime and r["homophily"] == h
                        and r["signal"] == 1.0 and r["method"] == m]
                cells.append(fmt(vals))
            lines.append(f"| {h} | " + " | ".join(cells) + " |")
        lines.append("")

    # --- structure gain (full - noEdge) ---
    lines.append("## E2a structure gain = acc(full) - acc(no-edge) (pp), high regime, s=1.0")
    lines.append("")
    lines.append("| h | Ephris gain | GCN gain |")
    lines.append("| --- | --- | --- |")
    for h in (0.1, 0.3, 0.5, 0.7, 0.9):
        cells = []
        for base in ("Ephris", "GCN"):
            full = [r["accuracy"] for r in e2 if r["regime"] == "high" and r["homophily"] == h
                    and r["signal"] == 1.0 and r["method"] == base]
            noe = [r["accuracy"] for r in e2 if r["regime"] == "high" and r["homophily"] == h
                   and r["signal"] == 1.0 and r["method"] == base + "-noEdge"]
            cells.append(f"{100 * (np.mean(full) - np.mean(noe)):+.2f}" if full and noe else "—")
        lines.append(f"| {h} | " + " | ".join(cells) + " |")
    lines.append("")

    # --- signal effect at h=0.5 and h=0.9, high regime ---
    for h in (0.5, 0.9):
        lines.append(f"## E2a accuracy (%) vs feature signal s (h={h}, high regime)")
        lines.append("")
        lines.append("| s | " + " | ".join(["Ephris", "GCN", "SAGE", "LP", "MLP"]) + " |")
        lines.append("| --- |" + " --- |" * 5)
        for s in (0.5, 1.0, 2.0):
            cells = []
            for m in ("Ephris", "GCN", "SAGE", "LP", "MLP"):
                vals = [r["accuracy"] for r in e2 if r["regime"] == "high" and r["homophily"] == h
                        and r["signal"] == s and r["method"] == m]
                cells.append(fmt(vals))
            lines.append(f"| {s} | " + " | ".join(cells) + " |")
        lines.append("")

    # --- ECE table high/low at s=1 ---
    for regime in ("high", "low"):
        lines.append(f"## E2a ECE (s=1.0, {regime} regime)")
        lines.append("")
        lines.append("| h | " + " | ".join(["Ephris", "GCN", "SAGE", "LP", "MLP"]) + " |")
        lines.append("| --- |" + " --- |" * 5)
        for h in (0.1, 0.3, 0.5, 0.7, 0.9):
            cells = []
            for m in ("Ephris", "GCN", "SAGE", "LP", "MLP"):
                vals = [r["ece"] for r in e2 if r["regime"] == regime and r["homophily"] == h
                        and r["signal"] == 1.0 and r["method"] == m]
                cells.append(f"{np.mean(vals):.3f}" if vals else "—")
            lines.append(f"| {h} | " + " | ".join(cells) + " |")
        lines.append("")

    # --- E2b budget curves ---
    if e2b:
        lines.append("## E2b accuracy (%) vs context budget k (s=1.0)")
        lines.append("")
        for h in (0.3, 0.5, 0.9):
            lines.append(f"### h={h}")
            lines.append("")
            lines.append("| k | " + " | ".join(BUDGET_METHODS) + " |")
            lines.append("| --- |" + " --- |" * len(BUDGET_METHODS))
            for k in (1, 3, 5, 10, 20):
                cells = []
                for m in BUDGET_METHODS:
                    vals = [r["accuracy"] for r in e2b if r["homophily"] == h and r["k"] == k
                            and r["method"] == m]
                    cells.append(fmt(vals))
                lines.append(f"| {k} | " + " | ".join(cells) + " |")
            lines.append("")

    # --- E2c cancellation check: C=2 and C=5 at s=0.5 ---
    for tag, fname in (("C=2", "e2c_c2.json"), ("C=5", "e2c_c5.json")):
        rows = load(fname)
        if not rows:
            continue
        lines.append(f"## E2c homophily sweep at s=0.5, {tag} (neighbor-signal zero at h=1/{tag[-1]})")
        lines.append("")
        for regime in ("high", "low"):
            lines.append(f"### {tag} {regime}")
            lines.append("")
            lines.append("| h target (realized) | Ephris | Ephris-noEdge | GCN | SAGE | MLP |")
            lines.append("| --- | --- | --- | --- | --- | --- |")
            for h in (0.1, 0.3, 0.5, 0.7, 0.9):
                eh = [r["edge_homophily"] for r in rows if r["homophily"] == h]
                cells = []
                for m in ("Ephris", "Ephris-noEdge", "GCN", "SAGE", "MLP"):
                    vals = [r["accuracy"] for r in rows if r["homophily"] == h
                            and r["regime"] == regime and r["method"] == m]
                    cells.append(fmt(vals))
                lines.append(f"| {h} ({np.mean(eh):.2f}) | " + " | ".join(cells) + " |")
            lines.append("")

    path = os.path.join(OUT, "e2_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("saved", path)
    print("\n".join(lines[:80]))


if __name__ == "__main__":
    main()
