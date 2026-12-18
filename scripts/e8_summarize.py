"""E8 summary: regime-aware LP fusion (F2R) vs Ephris, matched control and F2-always."""
import json
import os
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T"]
SHIFTS = ["clean", "homophily", "feature_noise", "query_prior", "context_imbalance",
          "degree", "budget"]


def load():
    with open(os.path.join(OUT, "e8_f2r.json"), encoding="utf-8") as f:
        return [r for r in json.load(f) if "error" not in r]


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else float("nan")


def main():
    rows = load()
    datasets = sorted({r["dataset"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    lines = []
    lines.append("# E8 F2R summary")
    lines.append("")
    lines.append(f"records: {len(rows)}; datasets: {', '.join(datasets)}; seeds: {seeds}")
    lines.append("")

    def cell(ds, shift, level, method):
        return [r for r in rows if r["dataset"] == ds and r["shift"] == shift
                and r["level"] == level and r["method"] == method]

    # overall shifted (all non-clean configs)
    lines.append("## Overall shifted cells (all datasets, non-clean configs)")
    lines.append("")
    lines.append("| Method | Acc (%) | ECE | dAcc vs Ephris (pp) | dECE vs Ephris |")
    lines.append("| --- | --- | --- | --- | --- |")
    cells = sorted({(r["dataset"], r["shift"], r["level"]) for r in rows if r["shift"] != "clean"})
    base_acc = {c: mean(cell(*c, "Ephris"), "accuracy") for c in cells}
    base_ece = {c: mean(cell(*c, "Ephris"), "ece") for c in cells}
    for m in METHODS:
        accs, eces, da, de = [], [], [], []
        for c in cells:
            rr = cell(*c, m)
            if not rr:
                continue
            a, e = mean(rr, "accuracy"), mean(rr, "ece")
            accs.append(a)
            eces.append(e)
            da.append(100 * (a - base_acc[c]))
            de.append(e - base_ece[c])
        lines.append(f"| {m} | {100*np.mean(accs):.2f} | {np.mean(eces):.4f} | "
                     f"{np.mean(da):+.2f} | {np.mean(de):+.4f} |")
    lines.append("")

    # trigger rate
    trig_cells = [(r["dataset"], r["shift"], r["level"], r["trigger"], r["k_hat"],
                   r.get("h_feat"), r["h_hat"])
                  for r in rows if r["method"] == "Ephris" and r["shift"] != "clean"]
    n_trig = sum(1 for t in trig_cells if t[3])
    lines.append(f"Triggered shifted cells: {n_trig}/{len(trig_cells)}")
    lines.append("")
    lines.append("| Dataset | Shift | Level | k_hat | h_feat | h_hat | Trigger |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    seen = set()
    for ds, sh, lv, tr, k, hf, h in sorted(trig_cells, key=lambda t: (t[0], t[1], t[2], t[3], t[4], t[5] if t[5] is not None else -1, t[6] if t[6] is not None else -1)):
        if tr and (ds, sh, lv) not in seen:
            seen.add((ds, sh, lv))
            lines.append(f"| {ds} | {sh} | {lv} | {k} | {hf} | {h} | {tr} |")
    lines.append("")

    # per shift family
    lines.append("## Per shift family (mean over datasets and levels)")
    lines.append("")
    lines.append("| Shift | Ephris acc | F2R acc | dAcc (pp) | Ephris ECE | F2R ECE | dECE |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for sh in SHIFTS:
        if sh == "clean":
            continue
        cs = [c for c in cells if c[1] == sh]
        if not cs:
            continue
        a0 = np.mean([base_acc[c] for c in cs])
        a1 = np.mean([mean(cell(*c, "Ephris+F2R"), "accuracy") for c in cs])
        e0 = np.mean([base_ece[c] for c in cs])
        e1 = np.mean([mean(cell(*c, "Ephris+F2R"), "ece") for c in cs])
        lines.append(f"| {sh} | {100*a0:.2f} | {100*a1:.2f} | {100*(a1-a0):+.2f} | "
                     f"{e0:.4f} | {e1:.4f} | {e1-e0:+.4f} |")
    lines.append("")

    # per dataset
    lines.append("## Per dataset (shifted cells)")
    lines.append("")
    lines.append("| Dataset | Ephris acc | Ephris-75 acc | F2 acc | F2R acc | dF2R vs Ephris (pp) | trigger rate |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for ds in datasets:
        cs = [c for c in cells if c[0] == ds]
        if not cs:
            continue
        a0 = np.mean([mean(cell(*c, "Ephris"), "accuracy") for c in cs])
        a1 = np.mean([mean(cell(*c, "Ephris-75"), "accuracy") for c in cs])
        a2 = np.mean([mean(cell(*c, "Ephris+F2"), "accuracy") for c in cs])
        a3 = np.mean([mean(cell(*c, "Ephris+F2R"), "accuracy") for c in cs])
        a4 = np.mean([mean(cell(*c, "Ephris+F2R+T"), "accuracy") for c in cs])
        tr = [r["trigger"] for r in rows if r["dataset"] == ds and r["method"] == "Ephris"
              and r["shift"] != "clean"]
        lines.append(f"| {ds} | {100*a0:.2f} | {100*a1:.2f} | {100*a2:.2f} | {100*a3:.2f} | "
                     f"{100*(a3-a0):+.2f} | {np.mean(tr):.2f} |")
    lines.append("")

    # budget detail
    lines.append("## Budget cells (per dataset and k)")
    lines.append("")
    lines.append("| Dataset | Level | Ephris | Ephris-75 | F2 | F2R | F2R+T | trigger | lambda(F2) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for ds in datasets:
        for lv in ("k1", "k3", "k5", "k10", "k20"):
            c = (ds, "budget", lv)
            if c not in cells:
                continue
            vals = [mean(cell(ds, "budget", lv, m), "accuracy") for m in METHODS]
            tr = [r["trigger"] for r in rows if r["dataset"] == ds and r["shift"] == "budget"
                  and r["level"] == lv and r["method"] == "Ephris+F2"]
            lam = [r["lambda"] for r in rows if r["dataset"] == ds and r["shift"] == "budget"
                   and r["level"] == lv and r["method"] == "Ephris+F2"]
            lines.append(f"| {ds} | {lv} | {100*vals[0]:.2f} | {100*vals[1]:.2f} | "
                         f"{100*vals[2]:.2f} | {100*vals[3]:.2f} | {100*vals[4]:.2f} | "
                         f"{tr[0] if tr else None} | {np.round(np.mean(lam),2) if lam else None} |")
    lines.append("")

    # verify non-triggered cells are identical
    diffs = []
    for c in cells:
        r0 = cell(*c, "Ephris")
        r3 = cell(*c, "Ephris+F2R")
        if r0 and r3 and not r3[0]["trigger"]:
            diffs.append(abs(mean(r0, "accuracy") - mean(r3, "accuracy")))
    lines.append(f"Non-triggered cells identical to Ephris: {max(diffs) < 1e-9 if diffs else True} "
                 f"(max diff {max(diffs) if diffs else 0:.2e})")
    lines.append("")

    text = "\n".join(lines)
    with open(os.path.join(OUT, "e8_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
