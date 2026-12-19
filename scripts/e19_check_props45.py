"""E19: numerical check of Propositions 4 and 5.

Simulates the plug-in prototype classifier on the representation z_b = x + b x_bar
of Section 4.3 under the Gaussian CSBM of Proposition 3, and compares
  (a) the empirical accuracy with A_C(m_b(k); 1/2),
  (b) the empirical sign of the gain over the no-edge classifier with the sign
      condition of Proposition 4,
for a grid of (C, s, h, k, b).  The simulation checks the algebra of the
propositions, not the pretrained model (that is E11/E16/E17).
"""
import json
import os

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
D = 10
DBAR = 20.05

_zq, _wq = hermegauss(80)
_wq = _wq / np.sqrt(2 * np.pi)
_MGRID = np.linspace(0.0, 10.0, 2001)
_TAB = {}
for _C in (2, 3, 5):
    _t = (_MGRID[:, None] - np.sqrt(0.5) * _zq[None, :]) / np.sqrt(0.5)
    _TAB[_C] = (_wq[None, :] * (norm.cdf(_t) ** (_C - 1))).sum(1) * 100.0


def A(C, m):
    return float(np.interp(m, _MGRID, _TAB[C], left=0.0, right=100.0))


def means(C, s):
    mu2 = s * s * D
    mu = np.sqrt(mu2)
    # orthogonal simplex (orthonormal class means), as in Proposition 3
    M = np.zeros((C, D))
    for c in range(C):
        M[c, c] = mu
    return M


def pars(C, s, h):
    mu2 = s * s * D
    a = (C * h - 1.0) / (C - 1.0)
    c = 1.0 / (1.0 + DBAR)
    tau2 = (1.0 + DBAR * (mu2 * (1.0 - a * a) + 1.0)) / (1.0 + DBAR) ** 2
    return mu2, a, c, tau2


def m_of(C, s, k, h, b):
    mu2, a, c, tau2 = pars(C, s, h)
    g = 1.0 + b * a
    s2 = 1.0 + b * b * tau2 + 2.0 * b * c
    V = 2 * g * g * s2 * mu2 * (1.0 + 1.0 / k) + 2 * D * s2 * s2 / k + D * s2 * s2 / k ** 2
    return np.sqrt(g ** 4 * mu2 ** 2 / V)


def sim_acc(C, s, h, k, b, rng, n_q=400):
    mu2, a, c, tau2 = pars(C, s, h)
    g = 1.0 + b * a
    s2 = 1.0 + b * b * tau2 + 2.0 * b * c
    M = means(C, s) * g
    ctx = M[:, None, :] + rng.normal(0, np.sqrt(s2), size=(C, k, D))
    proto = ctx.mean(axis=1)
    q = M[:, None, :] + rng.normal(0, np.sqrt(s2), size=(C, n_q, D))
    # score = <q, proto_c> - ||proto_c||^2 / 2
    scores = np.einsum("aqd,cd->aqc", q, proto) - 0.5 * (proto ** 2).sum(1)[None, None, :]
    pred = scores.argmax(axis=2)
    truth = np.arange(C)[:, None]
    return 100.0 * float((pred == truth).mean())


def sign(x):
    return 1 if x > 0 else (-1 if x < 0 else 0)


def main():
    rng = np.random.default_rng(2026)
    rows = []
    for C in (2, 3, 5):
        for s in (0.5, 1.0):
            for h in (0.1, 0.3, 0.5, 0.7, 0.9):
                for k in (1, 3, 5, 10):
                    a0 = sim_acc(C, s, h, k, 0.0, rng)
                    for b in (0.5, 1.0, 2.0, 5.0):
                        ab = sim_acc(C, s, h, k, b, rng)
                        pred = A(C, m_of(C, s, k, h, b))
                        rows.append({"C": C, "s": s, "h": h, "k": k, "b": b,
                                     "alpha": round((C * h - 1.0) / (C - 1.0), 4),
                                     "acc_sim": round(ab, 2), "acc_ref": round(pred, 2),
                                     "gain_sim": round(ab - a0, 2),
                                     "sign_sim": sign(ab - a0),
                                     "sign_ref": sign(pred - A(C, m_of(C, s, k, h, 0.0)))})
    err = [abs(r["acc_sim"] - r["acc_ref"]) for r in rows]
    agree = [r["sign_sim"] == r["sign_ref"] for r in rows]
    neg = [r for r in rows if r["alpha"] < 0 and r["b"] > 0]
    by_k = {}
    for kv in sorted({r["k"] for r in rows}):
        g = [r for r in rows if r["k"] == kv]
        by_k[str(kv)] = {"n": len(g),
                         "mae": round(float(np.mean([abs(r["acc_sim"] - r["acc_ref"]) for r in g])), 2),
                         "sign_agree": int(sum(1 for r in g if r["sign_sim"] == r["sign_ref"]))}
    out = {"n": len(rows), "mae_sim_vs_ref": round(float(np.mean(err)), 2),
           "max_err": round(float(np.max(err)), 2),
           "sign_agree": int(sum(agree)), "sign_n": len(rows),
           "neg_region_n": len(neg),
           "neg_region_negative_frac": round(float(np.mean([r["gain_sim"] < 0 for r in neg])), 3),
           "by_k": by_k, "rows": rows}
    with open(os.path.join(OUT, "e19_props45_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    lines = ["# E19: numerical check of Propositions 4 and 5", "",
             f"cells (C, s, h, k, b): {out['n']}",
             f"accuracy simulation vs A_C(m_b(k)): MAE {out['mae_sim_vs_ref']} pp, max {out['max_err']} pp",
             f"sign agreement (simulated gain vs reference sign): {out['sign_agree']}/{out['sign_n']}",
             f"alpha < 0, b > 0: {out['neg_region_negative_frac'] * 100:.1f}% of {out['neg_region_n']} cells have negative simulated gain", "",
             "| k | MAE (pp) | sign agree |", "|---|---|---|"] + [f"| {k} | {v['mae']} | {v['sign_agree']}/{v['n']} |" for k, v in by_k.items()] + ["",
             "Source: `outputs/e19_props45_check.json`."]
    with open(os.path.join(OUT, "e19_props45_check.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({k: out[k] for k in ("n", "mae_sim_vs_ref", "max_err", "sign_agree", "sign_n", "neg_region_n", "neg_region_negative_frac")}, indent=1))


if __name__ == "__main__":
    main()
