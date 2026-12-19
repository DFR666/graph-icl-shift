"""E22: R2 per-query adaptive fusion weight.

The plug-in rule of Proposition 6 estimates one scalar weight lambda_hat* per
cell from pooled out-of-fold predictions.  R2 asks whether the weight should
vary across queries.  For a node i the Brier-optimal weight is

    lambda_i = clip( <e_i - p_E,i, p_L,i - p_E,i> / ||p_L,i - p_E,i||^2, 0, 1 ),

which needs the label e_i.  We therefore learn a mapping from query-time
observables (label-free) to lambda_i on the out-of-fold nodes and apply it to
the queries.  Three label-free arms are compared with the global plug-in rule:

  plug_global   lambda_i = clip(lambda_hat*, 0, 1) for every query
  adapt_ridge   ridge regression of lambda_i on OOF features, clipped to [0, 1]
  adapt_bin     three quantile bins of the LP margin; per-bin mean lambda_i,
                shrunk to the global mean by n/(n + 5)
  oracle_query  lambda_i from the query labels (diagnostic upper bound only)

Features (all label-free, computed from p_E and p_L of a node):
  max p_L, entropy(p_L)/log C, max p_E, entropy(p_E)/log C,
  ||p_L - p_E||_2, agreement of argmax, LP top-two margin.

Outputs: outputs/e22_perquery_lambda.json (resumable).
"""
import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402
import e3_shift  # noqa: E402
import e4_fixes as e4  # noqa: E402
import e8_f2r as e8  # noqa: E402
import e8b_f2rcv as e8b  # noqa: E402
import e12_plugin_fusion as e12  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
ARMS = ["Ephris", "Ephris+LPplug", "Ephris+AdaptRidge", "Ephris+AdaptBin", "Ephris+AdaptOracle"]
FEATS = ["max_pl", "ent_pl", "max_pe", "ent_pe", "d_l2", "agree", "pl_margin"]


def ent(p, C):
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1) / math.log(C)


def features(p_e, p_l):
    C = p_e.shape[1]
    s_l = np.sort(p_l, axis=1)
    s_e = np.sort(p_e, axis=1)
    d = p_l - p_e
    return np.column_stack([
        s_l[:, -1],
        ent(p_l, C),
        s_e[:, -1],
        ent(p_e, C),
        np.linalg.norm(d, axis=1),
        (p_e.argmax(1) == p_l.argmax(1)).astype(float),
        s_l[:, -1] - s_l[:, -2] if C > 1 else np.zeros(len(p_l)),
    ])


def per_node_lambda(p_e, p_l, y):
    n, C = p_e.shape
    e = np.zeros_like(p_e)
    e[np.arange(n), y] = 1.0
    d = p_l - p_e
    num = ((e - p_e) * d).sum(axis=1)
    den = (d * d).sum(axis=1)
    lam = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)
    return np.clip(lam, 0.0, 1.0)


def fit_ridge(X, y, alpha=1.0):
    """Ridge on standardized features with an intercept."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (X - mu) / sd
    Z = np.column_stack([np.ones(len(Z)), Z])
    A = Z.T @ Z + alpha * np.eye(Z.shape[1])
    A[0, 0] -= alpha
    w = np.linalg.solve(A, Z.T @ y)
    return w, mu, sd


def apply_ridge(X, model):
    w, mu, sd = model
    Z = (X - mu) / sd
    Z = np.column_stack([np.ones(len(Z)), Z])
    return np.clip(Z @ w, 0.0, 1.0)


def fit_bins(X, lam, k=3, shrink=5.0):
    x = X[:, 6]  # LP top-two margin
    qs = np.quantile(x, [1.0 / k, 2.0 / k]) if len(x) >= 3 else np.array([0.0, 0.0])
    g = float(np.mean(lam))
    edges = [-np.inf, qs[0], qs[1], np.inf]
    vals = []
    for j in range(k):
        sel = (x > edges[j]) & (x <= edges[j + 1])
        n = int(sel.sum())
        vals.append((n * float(np.mean(lam[sel])) + shrink * g) / (n + shrink) if n else g)
    return edges, vals


def apply_bins(X, model):
    edges, vals = model
    x = X[:, 6]
    out = np.empty(len(x))
    for j in range(len(vals)):
        sel = (x > edges[j]) & (x <= edges[j + 1])
        out[sel] = vals[j]
    return np.clip(out, 0.0, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,citeseer,pubmed")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--levels", default="k3,k5")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e22_perquery_lambda.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    levels = set(s.strip() for s in args.levels.split(",") if s.strip())
    results = e1.load_results(args.out)
    done = {(r["dataset"], r["level"], r["seed"]) for r in results if "error" not in r}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier
    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = [c for c in e8.select_configs(g) if c[0] == "budget" and c[1] in levels]
        print(f"[{name}] configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            for seed in seeds:
                if (name, level, seed) in done:
                    continue
                t0 = time.time()
                try:
                    x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                    y = g["y"]
                    C = g["num_classes"]
                    y_q = y[qry].numpy()
                    qry_np = qry.cpu().numpy()

                    folds = e8b.stratified_folds(ctx, y, C, args.n_folds, seed)
                    pe, pl, yy = [], [], []
                    for cal in folds:
                        fit_ctx = torch.tensor(sorted(set(ctx.tolist()) - set(cal.tolist())), dtype=torch.long)
                        prob_all = e4.predict_aligned(ephris_model, x, ei, fit_ctx, y, C)
                        pe.append(prob_all[cal.cpu().numpy()])
                        pl.append(e1.label_propagation(x.shape, ei, y, fit_ctx, cal, C))
                        yy.append(y[cal].numpy())
                    p_e_oof = np.concatenate(pe, axis=0)
                    p_l_oof = np.concatenate(pl, axis=0)
                    y_oof = np.concatenate(yy, axis=0)

                    lam_b, num, den = e12.brier_lambda(p_e_oof, p_l_oof, y_oof)
                    lam_g = float(np.clip(lam_b, 0.0, 1.0))
                    lam_node = per_node_lambda(p_e_oof, p_l_oof, y_oof)
                    F_oof = features(p_e_oof, p_l_oof)

                    ridge = fit_ridge(F_oof, lam_node, alpha=1.0)
                    bins = fit_bins(F_oof, lam_node)

                    prob_full = e4.predict_aligned(ephris_model, x, ei, ctx, y, C)
                    p_e_q = prob_full[qry_np]
                    p_l_q = e1.label_propagation(x.shape, ei, y, ctx, qry, C)
                    F_q = features(p_e_q, p_l_q)

                    lam_r = apply_ridge(F_q, ridge)
                    lam_bin = apply_bins(F_q, bins)
                    lam_or = per_node_lambda(p_e_q, p_l_q, y_q)
                    lam_const = np.full(len(qry_np), lam_g)

                    outputs = {
                        "Ephris": p_e_q,
                        "Ephris+LPplug": (1 - lam_const)[:, None] * p_e_q + lam_const[:, None] * p_l_q,
                        "Ephris+AdaptRidge": (1 - lam_r)[:, None] * p_e_q + lam_r[:, None] * p_l_q,
                        "Ephris+AdaptBin": (1 - lam_bin)[:, None] * p_e_q + lam_bin[:, None] * p_l_q,
                        "Ephris+AdaptOracle": (1 - lam_or)[:, None] * p_e_q + lam_or[:, None] * p_l_q,
                    }
                    rec = {"dataset": name, "level": level, "seed": seed,
                           "n_context": int(ctx.numel()), "n_oof": int(y_oof.size),
                           "n_query": int(qry.numel()),
                           "lambda_brier": round(float(lam_b), 4), "lambda_deploy": lam_g,
                           "lam_oof_mean": round(float(lam_node.mean()), 4),
                           "lam_oof_frac_zero": round(float((lam_node <= 1e-6).mean()), 3),
                           "lam_oof_frac_one": round(float((lam_node >= 1 - 1e-6).mean()), 3),
                           "lam_ridge_mean": round(float(lam_r.mean()), 4),
                           "lam_bin_mean": round(float(lam_bin.mean()), 4),
                           "lam_oracle_mean": round(float(lam_or.mean()), 4),
                           "lambda_cv": float(e4.choose_lambda(p_e_oof, p_l_oof, y_oof)),
                           "k_hat": round(e8.trigger_stats(g, x, ei, ctx)[1], 3),
                           "h_feat": round(e8.trigger_stats(g, x, ei, ctx)[3], 3),
                           **meta}
                    for arm in ARMS:
                        m = e1.metrics(outputs[arm], y_q, C)
                        rec[arm] = {k: (round(float(v), 4) if isinstance(v, (int, float, np.floating)) else v)
                                    for k, v in m.items()}
                    rec["seconds"] = round(time.time() - t0, 2)
                    results.append(rec)
                    done.add((name, level, seed))
                    e1.save_results(args.out, results)
                    print(json.dumps({"dataset": name, "level": level, "seed": seed,
                                      "acc": {a: round(100 * rec[a]["accuracy"], 2) for a in ARMS},
                                      "lam": [round(lam_g, 3), round(float(lam_r.mean()), 3),
                                              round(float(lam_bin.mean()), 3), round(float(lam_or.mean()), 3)]},
                                     ensure_ascii=False), flush=True)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "level": level, "seed": seed, "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    e1.save_results(args.out, results)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
