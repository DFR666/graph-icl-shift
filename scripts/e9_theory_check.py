"""E9: numerical verification of Propositions 1 and 2 (CSBM structural discriminant).

Proposition 1: in a CSBM with C classes and simplex class means, the expected
neighbor-mean feature of a class-c node equals alpha * mu_c with
alpha = (C*h - 1) / (C - 1).

Proposition 2: if node features and neighbor means are independent Gaussian
observations with class means mu_c and alpha*mu_c and isotropic noise, the
Bayes accuracy of the joint classifier equals that of a feature-only classifier
with SNR r(alpha) = sqrt((mu/sigma)^2 + (alpha*mu/tau)^2), which is strictly
increasing in |alpha| and equals the feature-only accuracy iff alpha = 0.
"""
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
RNG = np.random.default_rng(2026)


def simplex_means(C, mu, d):
    E = np.eye(C) - np.ones((C, C)) / C
    scale = mu * np.sqrt(C / (C - 1.0))
    M = np.zeros((C, d))
    M[:, :C] = scale * E
    return M


def prop1_check():
    rows = []
    for C in (2, 3, 5):
        mu, d = 1.0, 16
        M = simplex_means(C, mu, d)
        for h in (0.1, 0.2, 1.0 / C, 0.5, 0.7, 0.9):
            alpha = (C * h - 1.0) / (C - 1.0)
            # analytic expectation over neighbor class counts
            p_same = h
            p_other = (1.0 - h) / (C - 1.0)
            exp_xbar = p_same * M[0] + p_other * M[1:].sum(axis=0)
            # Monte Carlo with 20 neighbors per node
            deg = 20
            n_nodes = 4000
            same = RNG.random((n_nodes, deg)) < p_same
            nbr_cls = np.where(same, 0, RNG.integers(1, C, size=(n_nodes, deg)))
            xbar = M[nbr_cls].mean(axis=1)
            mc = xbar.mean(axis=0)
            rows.append({
                "C": C, "h": round(float(h), 4), "alpha": round(float(alpha), 4),
                "cos_analytic": (None if abs(alpha) < 1e-9 else round(float(exp_xbar @ M[0] / (np.linalg.norm(exp_xbar) * np.linalg.norm(M[0]))), 6)),
                "cos_mc": (None if abs(alpha) < 1e-9 else round(float(mc @ M[0] / (np.linalg.norm(mc) * np.linalg.norm(M[0]))), 4)),
                "norm_ratio_mc": round(float(np.linalg.norm(mc) / np.linalg.norm(M[0])), 4),
                "abs_alpha": round(abs(float(alpha)), 4),
            })
    return rows


def bayes_accuracy(C, mu, sigma, tau, alpha, n=1000000):
    """Monte Carlo Bayes accuracy of the joint Gaussian model.

    Sufficient statistic T' | c ~ N(mu_c, s_eff^-1 I) with s_eff = 1/sigma^2 + alpha^2/tau^2.
    """
    d = 16
    M = simplex_means(C, mu, d)
    s_eff = 1.0 / sigma ** 2 + (alpha ** 2) / tau ** 2
    y = RNG.integers(0, C, size=n)
    noise = RNG.normal(0.0, 1.0 / np.sqrt(s_eff), size=(n, d))
    T = M[y] + noise
    scores = T @ M.T
    pred = scores.argmax(axis=1)
    return float((pred == y).mean())


def prop2_check():
    mu, sigma, tau = 1.0, 1.0, 0.5
    rows = []
    for C in (2, 3, 5):
        feat_acc = bayes_accuracy(C, mu, sigma, tau, 0.0)
        for h in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
            alpha = (C * h - 1.0) / (C - 1.0)
            acc = bayes_accuracy(C, mu, sigma, tau, alpha)
            rows.append({"C": C, "h": h, "alpha": round(alpha, 4),
                         "abs_alpha": round(abs(alpha), 4),
                         "bayes_acc": round(acc, 4), "feat_only_acc": round(feat_acc, 4),
                         "gain": round(acc - feat_acc, 4)})
    return rows


def main():
    p1 = prop1_check()
    p2 = prop2_check()
    out = {"prop1": p1, "prop2": p2}
    with open(os.path.join(OUT, "e9_theory_check.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    print("=== Prop 1: E[xbar|c] direction (cosine with mu_c; |alpha|) ===")
    for r in p1:
        print(r["C"], r["h"], r["alpha"], r["cos_analytic"], r["cos_mc"], r["norm_ratio_mc"])

    print("=== Prop 2: Bayes accuracy vs h (alpha) ===")
    for C in (2, 3, 5):
        rows = [r for r in p2 if r["C"] == C]
        print("C=", C, "feat_only", rows[0]["feat_only_acc"])
        print("  " + " ".join(f"h={r['h']}:{r['bayes_acc']:.3f}" for r in rows))
        # monotonicity check in |alpha|
        s = sorted(rows, key=lambda r: r["abs_alpha"])
        accs = [r["bayes_acc"] for r in s]
        print("  monotone in |alpha|:", all(accs[i] <= accs[i + 1] + 1e-3 for i in range(len(accs) - 1)),
              "gain at alpha=0:", [r["gain"] for r in rows if abs(r["alpha"]) < 1e-9])


if __name__ == "__main__":
    main()
