"""Fig. 12 (v5): the L1 artifact. Left: Ephris minus the best baseline by shift family
under L1 and L2 inputs. Right: L2 minus L1 accuracy gain of each baseline on the 64
shifted cells (E25), with 95% CI."""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
FIG = os.path.join(OUT, "figures")
d = json.load(open(os.path.join(OUT, "e25_l2_stats.json"), encoding="utf-8"))

fam = ["homophily", "feature_noise", "query_prior", "context_imbalance", "degree", "budget"]
lab = ["homophily", "feature noise", "query prior", "context imbalance", "degree", "budget"]
g1 = [d["families"][f]["gap_l1_pp"] for f in fam]
g2 = [d["families"][f]["gap_l2_pp"] for f in fam]

fig, (a, b) = plt.subplots(1, 2, figsize=(11.2, 4.2))
x = np.arange(len(fam))
w = 0.38
a.bar(x - w / 2, g1, w, label="L1 inputs", color="#4C72B0")
a.bar(x + w / 2, g2, w, label="L2 inputs", color="#DD8452")
a.axhline(0, color="black", lw=0.8)
a.set_xticks(x)
a.set_xticklabels(lab, rotation=20, ha="right", fontsize=8.5)
a.set_ylabel("Ephris - best baseline (pp)")
a.set_title("(a) Gap by shift family, 64 cells", fontsize=10)
a.legend(fontsize=8, frameon=False)

ms = ["SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]
v = [d["l2_minus_l1"][m]["dacc_pp"] for m in ms]
lo = [d["l2_minus_l1"][m]["dacc_pp"] - d["l2_minus_l1"][m]["ci95_pp"][0] for m in ms]
hi = [d["l2_minus_l1"][m]["ci95_pp"][1] - d["l2_minus_l1"][m]["dacc_pp"] for m in ms]
y = np.arange(len(ms))
b.barh(y, v, color="#55A868", height=0.55)
b.errorbar(v, y, xerr=[lo, hi], fmt="none", ecolor="black", capsize=3, lw=1)
b.set_yticks(y)
b.set_yticklabels(ms, fontsize=9)
b.axvline(0, color="black", lw=0.8)
b.set_xlabel("L2 - L1 accuracy on 64 shifted cells (pp)")
b.set_title("(b) Baseline gain from L2 inputs (E25)", fontsize=10)
for yy, vv, hh in zip(y, v, hi):
    b.text(vv + hh + 0.18, yy, f"+{vv:.2f}", va="center", fontsize=8)
b.set_xlim(0, max(vv + hh for vv, hh in zip(v, hi)) + 1.1)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig12_v5_l1l2.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig12_v5_l1l2.png"), dpi=180, bbox_inches="tight")
print("saved fig12")
