"""E6b summary: hardened baselines under structural shift, paired with E3 (Ephris, LP).

E6b deploys the E6-selected hyperparameters (most frequent 3-fold CV choice per
dataset and method) unchanged on the 17-configuration shift grid of four graphs
with seeds 42, 0, 1. The E3 file supplies Ephris and LP on the same cells.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
DATASETS = ["cora", "cornell", "texas", "wisconsin"]
HARD = ["SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]
OLD = ["GCN", "SAGE", "APPNP", "MLP"]
SHIFTS = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def main():
    e3 = load("e3_shift.json")
    e6b = load("e6b_shift_baselines.json")
    cells = sorted({(r["dataset"], r["shift"], r["level"]) for r in e6b})
    methods = ["Ephris"] + HARD + ["LP"]

    def table(rows):
        idx = {}
        for r in rows:
            idx.setdefault((r["dataset"], r["shift"], r["level"], r["method"]), []).append(r)
        return idx

    idx3, idx6 = table(e3), table(e6b)

    def _mean(idx, ds, sh, lv, m, key):
        rr = idx.get((ds, sh, lv, m))
        return float(np.mean([r[key] for r in rr])) if rr else None

    def mval(ds, sh, lv, m, key="accuracy"):
        # Ephris and LP come from E3; hardened baselines from E6b.
        if m in HARD:
            return _mean(idx6, ds, sh, lv, m, key)
        return _mean(idx3, ds, sh, lv, m, key)

    def oldval(ds, sh, lv, m, key="accuracy"):
        return _mean(idx3, ds, sh, lv, m, key)

    lines = ["# E6b hardened baselines under structural shift (4 graphs x 17 configs, seeds 42/0/1)", ""]
    lines.append(f"records: E3 {len(e3)} + E6b {len(e6b)} = {len(e3) + len(e6b)}; cells: {len(cells)}")
    lines.append("")

    # coverage check
    miss = [(c, m) for c in cells for m in methods if mval(*c, m) is None]
    lines.append(f"Missing (cell, method) pairs: {len(miss)}")
    lines.append("")

    # overall shifted
    shifted = [c for c in cells if c[1] != "clean"]
    lines.append("## Overall shifted cells (68 - 4 clean = 64 cells)")
    lines.append("")
    lines.append("| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris |")
    lines.append("| --- | --- | --- | --- | --- |")
    base_acc = {c: mval(*c, "Ephris") for c in shifted}
    base_ece = {c: mval(*c, "Ephris", key="ece") for c in shifted}
    for m in methods:
        da, de, acc, ece = [], [], [], []
        for c in shifted:
            a, e = mval(*c, m), mval(*c, m, key="ece")
            if a is None:
                continue
            acc.append(a)
            ece.append(e)
            da.append(100 * (a - base_acc[c]))
            de.append(e - base_ece[c])
        lines.append(f"| {m} | {100*np.mean(acc):.2f} | {np.mean(ece):.4f} | "
                     f"{np.mean(da):+.2f} | {np.mean(de):+.4f} |")
    lines.append("")

    # best method counts
    lines.append("## Best method per shifted cell (64 cells)")
    lines.append("")
    counts = {m: 0 for m in methods}
    tied = {m: 0 for m in methods}
    gaps = []
    rows_txt = []
    for c in shifted:
        accs = {m: mval(*c, m) for m in methods}
        best = max(accs.values())
        winners = [m for m in methods if accs[m] >= best - 1e-12]
        if len(winners) == 1:
            counts[winners[0]] += 1
        else:
            for w in winners:
                tied[w] += 1
        best_base = max(accs[m] for m in methods if m != "Ephris")
        gaps.append(100 * (accs["Ephris"] - best_base))
        rows_txt.append((c, accs, winners))
    for m in methods:
        lines.append(f"- {m}: strictly best {counts[m]}, tied for best {tied[m]}")
    lines.append("")
    lines.append("Note: strict-best counts sum to 61; the remaining 3 cells are ties "
                 "(Ephris-H2GCN on cornell k1, Ephris-MLP on texas degree bottom25, "
                 "GPRGNN-H2GCN on texas h0.7).")
    lines.append("")
    lines.append(f"Ephris - best hardened baseline: mean {np.mean(gaps):+.2f} pp, "
                 f"median {np.median(gaps):+.2f} pp, min {np.min(gaps):+.2f}, max {np.max(gaps):+.2f}, "
                 f"wins/ties {sum(1 for g in gaps if g >= -1e-9)}/{len(gaps)}")
    lines.append("")

    # per shift family
    lines.append("## Per shift family: Ephris - best hardened baseline (pp)")
    lines.append("")
    lines.append("| Shift | Ephris acc | Best baseline acc | Gap (pp) | Ephris ECE | Best baseline ECE |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for sh in SHIFTS:
        cs = [c for c in shifted if c[1] == sh]
        if not cs:
            continue
        ea = np.mean([mval(*c, "Ephris") for c in cs])
        ee = np.mean([mval(*c, "Ephris", key="ece") for c in cs])
        bb, be = [], []
        for c in cs:
            accs = {m: mval(*c, m) for m in methods if m != "Ephris"}
            bm = max(accs, key=accs.get)
            bb.append(accs[bm])
            be.append(mval(*c, bm, key="ece"))
        lines.append(f"| {sh} | {100*ea:.2f} | {100*np.mean(bb):.2f} | "
                     f"{100*(ea - np.mean(bb)):+.2f} | {ee:.4f} | {np.mean(be):.4f} |")
    lines.append("")

    # per dataset
    lines.append("## Per dataset (shifted cells)")
    lines.append("")
    lines.append("| Dataset | Ephris | Best baseline | Gap (pp) | Ephris wins/ties |")
    lines.append("| --- | --- | --- | --- | --- |")
    for ds in DATASETS:
        cs = [c for c in shifted if c[0] == ds]
        ea = 100 * np.mean([mval(*c, "Ephris") for c in cs])
        bb = []
        for c in cs:
            accs = {m: mval(*c, m) for m in methods if m != "Ephris"}
            bb.append(max(accs.values()))
        w = sum(1 for c in cs if mval(*c, "Ephris") >= max(mval(*c, m) for m in methods if m != "Ephris") - 1e-9)
        lines.append(f"| {ds} | {ea:.2f} | {100*np.mean(bb):.2f} | {ea - 100*np.mean(bb):+.2f} | {w}/{len(cs)} |")
    lines.append("")

    # old vs hardened baselines on the same cells
    lines.append("## Old E1-protocol baselines vs E6-hardened baselines (mean acc %, 64 shifted cells)")
    lines.append("")
    lines.append("| Method | Old protocol | Hardened | Delta (pp) |")
    lines.append("| --- | --- | --- | --- |")
    for m in OLD:
        old = 100 * np.mean([oldval(*c, m) for c in shifted])
        hard = 100 * np.mean([mval(*c, m) for c in shifted])
        lines.append(f"| {m} | {old:.2f} | {hard:.2f} | {hard - old:+.2f} |")
    lines.append("")

    # cells where Ephris is not best
    lines.append("## Cells where Ephris is not the best (gap < -0.01 pp)")
    lines.append("")
    lines.append("| Dataset | Shift | Level | Ephris | Best method | Best acc | Gap (pp) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for c, accs, winners in rows_txt:
        if "Ephris" not in winners:
            bm = max((m for m in methods if m != "Ephris"), key=lambda m: accs[m])
            lines.append(f"| {c[0]} | {c[1]} | {c[2]} | {100*accs['Ephris']:.2f} | {bm} | "
                         f"{100*accs[bm]:.2f} | {100*(accs['Ephris'] - accs[bm]):+.2f} |")
    lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(OUT, "e6b_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
