"""Holm-Bonferroni correction for the families of paired tests reported in the paper.

Reads the existing statistics files (no new experiments) and writes
outputs/e26_holm.json and outputs/e26_holm.md.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")


def load(name):
    return json.load(open(os.path.join(OUT, name), encoding="utf-8"))


def holm(tests):
    """tests: list of (label, p). Returns list of dicts with raw and adjusted p."""
    m = len(tests)
    order = sorted(range(m), key=lambda i: tests[i][1])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * tests[i][1]
        running = max(running, val)
        adj[i] = min(1.0, running)
    out = []
    for i, (label, p) in enumerate(tests):
        out.append({"label": label, "p": p, "p_holm": round(adj[i], 6)})
    return out


def main():
    e10 = load("e10_stats.json")
    e12 = load("e12_stats.json")
    e25 = load("e25_l2_stats.json")

    families = {}

    # 1. clean accuracy and ECE, 2 regimes x 8 baselines = 16 tests each
    for key, field in [("clean_accuracy", "p"), ("clean_ece", "dece_p")]:
        tests = []
        for reg in ["high", "low"]:
            for base, v in e10["hardened"][reg].items():
                tests.append(("%s/%s" % (reg, base), v[field]))
        families[key] = holm(tests)

    # 2. shift paired tests: best-per-cell + 7 baselines = 8 tests
    tests = []
    for base, v in e10["e6b"].items():
        if isinstance(v, dict) and "p" in v:
            tests.append((base, v["p"]))
    families["shift_accuracy"] = holm(tests)

    # 3. L2 rerun: five baseline L2-L1 gains + the two Ephris-gap tests = 7 tests
    tests = []
    for base, v in e25["l2_minus_l1"].items():
        tests.append(("L2-L1/%s" % base, v["p"]))
    tests.append(("gap/L1", e25["gap_l1"]["p"]))
    tests.append(("gap/L2", e25["gap_l2"]["p"]))
    families["l2_rerun_accuracy"] = holm(tests)
    families["l2_rerun_ece"] = holm([
        ("gap/L1", e25["gap_l1"]["dece_p"]),
        ("gap/L2", e25["gap_l2"]["dece_p"]),
    ])

    # 4. fusion: four splits x (grid-Ephris, plug-in-Ephris, plug-in-grid) = 12 tests
    tests = []
    for split, v in e12.items():
        if not isinstance(v, dict):
            continue
        for comp in ["Ephris+F2R-CV - Ephris", "Ephris+LPplug - Ephris", "LPplug - F2R-CV"]:
            if comp in v and isinstance(v[comp], dict) and "p" in v[comp]:
                tests.append(("%s | %s" % (split.split(",")[0], comp), v[comp]["p"]))
    families["fusion_accuracy"] = holm(tests)

    # 5. correction fixes on the triggered cells (F2R family) = 4 tests
    tests = []
    for k in ["Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T"]:
        tests.append((k, e10["e8"][k]["p"]))
    families["f2r_accuracy"] = holm(tests)

    result = {"method": "Holm-Bonferroni within family", "families": families}
    with open(os.path.join(OUT, "e26_holm.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)

    lines = ["# Holm-Bonferroni adjusted p values", ""]
    for fam, rows in families.items():
        lines += ["## %s (m = %d)" % (fam, len(rows)), "",
                  "| test | raw p | Holm p |", "|---|---|---|"]
        for r in rows:
            lines.append("| %s | %.3g | %.3g |" % (r["label"], r["p"], r["p_holm"]))
        lines.append("")
        changed = [r for r in rows if r["p"] < 0.05 <= r["p_holm"]]
        lines.append("Crossings of 0.05: %d%s" % (
            len(changed), (" (" + ", ".join(r["label"] for r in changed) + ")") if changed else ""))
        lines.append("")
    open(os.path.join(OUT, "e26_holm.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
