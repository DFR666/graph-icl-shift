"""E8b summary: F2R-CV vs F2R vs Ephris on the triggered budget cells."""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T",
           "Ephris+F2R-CV", "Ephris+F2R-CV+T"]


def load(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def main():
    e8 = load("e8_f2r.json")
    e8b = load("e8b_f2rcv.json")
    rows = e8 + e8b
    cells = sorted({(r["dataset"], r["level"]) for r in e8b})
    datasets = sorted({c[0] for c in cells})
    seeds = sorted({r["seed"] for r in e8b})

    def cell(ds, lv, m):
        return [r for r in rows if r["dataset"] == ds and r["level"] == lv and r["method"] == m]

    def mval(ds, lv, m, key="accuracy"):
        rr = cell(ds, lv, m)
        return float(np.mean([r[key] for r in rr])) if rr else None

    lines = ["# E8b F2R-CV summary (triggered budget cells)", ""]
    lines.append(f"records: E8 {len(e8)} + E8b {len(e8b)}; cells: {len(cells)}; seeds: {seeds}")
    lines.append("")

    lines.append("## Overall over the 6 triggered (dataset, level) cells (mean over seeds)")
    lines.append("")
    lines.append("| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris |")
    lines.append("| --- | --- | --- | --- | --- |")
    base_a = {(d, l): mval(d, l, "Ephris") for d, l in cells}
    base_e = {(d, l): mval(d, l, "Ephris", "ece") for d, l in cells}
    for m in METHODS:
        da, de = [], []
        for c in cells:
            a, e = mval(*c, m), mval(*c, m, "ece")
            if a is None:
                continue
            da.append(100 * (a - base_a[c]))
            de.append(e - base_e[c])
        acc = np.mean([mval(*c, m) for c in cells])
        ece = np.mean([mval(*c, m, "ece") for c in cells])
        lines.append(f"| {m} | {100*acc:.2f} | {ece:.4f} | {np.mean(da):+.2f} | {np.mean(de):+.4f} |")
    lines.append("")

    lines.append("## Per dataset and level (accuracy %, ECE in parentheses)")
    lines.append("")
    lines.append("| Dataset | Level | Ephris | F2R | F2R-CV | F2R-CV+T | dF2R-CV (pp) | ECE Ephris -> F2R-CV |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for ds in datasets:
        for lv in ("k3", "k5"):
            if (ds, lv) not in cells:
                continue
            v = {m: mval(ds, lv, m) for m in METHODS}
            e = {m: mval(ds, lv, m, "ece") for m in METHODS}
            lines.append(f"| {ds} | {lv} | {100*v['Ephris']:.2f} ({e['Ephris']:.3f}) | "
                         f"{100*v['Ephris+F2R']:.2f} ({e['Ephris+F2R']:.3f}) | "
                         f"{100*v['Ephris+F2R-CV']:.2f} ({e['Ephris+F2R-CV']:.3f}) | "
                         f"{100*v['Ephris+F2R-CV+T']:.2f} ({e['Ephris+F2R-CV+T']:.3f}) | "
                         f"{100*(v['Ephris+F2R-CV']-v['Ephris']):+.2f} | "
                         f"{e['Ephris']:.3f} -> {e['Ephris+F2R-CV']:.3f} |")
    lines.append("")

    lines.append("## Per seed detail (triggered cells)")
    lines.append("")
    lines.append("| Dataset | Level | Seed | Ephris | F2R | lam(F2R) | F2R-CV | lam(CV) | T(CV) | n_cal(CV) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for ds in datasets:
        for lv in ("k3", "k5"):
            for s in seeds:
                def one(m):
                    rr = [r for r in rows if r["dataset"] == ds and r["level"] == lv
                          and r["seed"] == s and r["method"] == m]
                    return rr[0] if rr else None
                e0, f2, cv, cvt = one("Ephris"), one("Ephris+F2R"), one("Ephris+F2R-CV"), one("Ephris+F2R-CV+T")
                if not (e0 and f2 and cv):
                    continue
                lines.append(f"| {ds} | {lv} | {s} | {100*e0['accuracy']:.1f} | {100*f2['accuracy']:.1f} | "
                             f"{f2['lambda']:.2f} | {100*cv['accuracy']:.1f} | {cv['lambda']:.2f} | "
                             f"{cvt['temperature']:.2f} | {cv['n_cal']} |")
    lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(OUT, "e8b_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
