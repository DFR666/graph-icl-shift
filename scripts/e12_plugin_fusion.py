"""E12: plug-in Brier-optimal fusion (F2R-B), the principled replacement for the
hand-set trigger and the lambda grid of F2R-CV.

For a probability mixture p_lam = (1 - lam) p_E + lam p_L the Brier risk
E||p_lam - e_y||^2 is quadratic in lam and is minimised in closed form at

    lam* = <e - p_E, p_L - p_E> / ||p_L - p_E||^2,

where e is the one-hot label vector.  The mixture improves on Ephris if and only
if lam* > 0.  Both quantities are estimated from pooled out-of-fold predictions
of a 3-fold stratified split of the context (same folds as E8b); deployment uses
the full context for both models.  No hand-set trigger (C >= 3, h_feat >= 1.5,
2 <= k_hat <= 5) and no lambda grid are used: the rule decides by itself.

Methods written per config:
  Ephris         full-context Ephris (lam = 0)
  Ephris+LPplug  full-context mixture with lam = clip(lam*_Brier, 0, 1)
  Ephris+LPplugNLL  same decision, lam from the convex mixture-NLL minimiser
Outputs: outputs/e12_plugin_fusion.json (resumable).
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

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris+LPplug", "Ephris+LPplugNLL", "Ephris+F2R-CV"]


def brier_lambda(p_e, p_l, y):
    """Closed-form Brier-optimal mixture weight."""
    n, C = p_e.shape
    e = np.zeros_like(p_e)
    e[np.arange(n), y] = 1.0
    diff = p_l - p_e
    num = float(((e - p_e) * diff).sum())
    den = float((diff * diff).sum())
    return num / den if den > 1e-12 else 0.0, num, den


def nll_lambda(p_e, p_l, y, lo=-0.5, hi=1.5, iters=60):
    """Minimiser of the (convex) mixture NLL by bisection on the derivative."""
    def deriv(lam):
        m = (1 - lam) * p_e + lam * p_l
        m = np.clip(m, 1e-12, None)
        return float((-(p_l[np.arange(len(y)), y] - p_e[np.arange(len(y)), y]) / m[np.arange(len(y)), y]).sum())
    d_lo, d_hi = deriv(lo), deriv(hi)
    if d_lo > 0:
        return lo
    if d_hi < 0:
        return hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if deriv(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,citeseer,pubmed")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--levels", default="k3,k5")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e12_plugin_fusion.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    levels = set(s.strip() for s in args_cli.levels.split(",") if s.strip())

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier
    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = [c for c in e8.select_configs(g) if c[0] == "budget" and c[1] in levels]
        print(f"[{name}] configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            for seed in seeds:
                missing = [m for m in METHODS if (name, shift, level, seed, m) not in done]
                if not missing:
                    continue
                t0 = time.time()
                try:
                    x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                    y = g["y"]
                    C = g["num_classes"]
                    y_q = y[qry].numpy()
                    qry_np = qry.cpu().numpy()
                    trig, k_hat, h_hat, h_feat = e8.trigger_stats(g, x, ei, ctx)

                    folds = e8b.stratified_folds(ctx, y, C, args_cli.n_folds, seed)
                    oof = []
                    for cal in folds:
                        fit_ctx = torch.tensor(sorted(set(ctx.tolist()) - set(cal.tolist())),
                                               dtype=torch.long)
                        prob_all = e4.predict_aligned(ephris_model, x, ei, fit_ctx, y, C)
                        p_eph = prob_all[cal.cpu().numpy()]
                        p_lp = e1.label_propagation(x.shape, ei, y, fit_ctx, cal, C)
                        oof.append((p_eph, p_lp, y[cal].numpy()))
                    p_eph_all = np.concatenate([o[0] for o in oof], axis=0)
                    p_lp_all = np.concatenate([o[1] for o in oof], axis=0)
                    y_all = np.concatenate([o[2] for o in oof], axis=0)

                    lam_b, num, den = brier_lambda(p_eph_all, p_lp_all, y_all)
                    lam_n = nll_lambda(p_eph_all, p_lp_all, y_all)
                    lam_cv = e4.choose_lambda(p_eph_all, p_lp_all, y_all)
                    lam_deploy = float(np.clip(lam_b, 0.0, 1.0))

                    prob_full = e4.predict_aligned(ephris_model, x, ei, ctx, y, C)
                    p_eph_q = prob_full[qry_np]
                    p_lp_q = e1.label_propagation(x.shape, ei, y, ctx, qry, C)
                    outputs = {
                        "Ephris": p_eph_q,
                        "Ephris+LPplug": (1 - lam_deploy) * p_eph_q + lam_deploy * p_lp_q,
                        "Ephris+LPplugNLL": (1 - float(np.clip(lam_n, 0.0, 1.0))) * p_eph_q
                                            + float(np.clip(lam_n, 0.0, 1.0)) * p_lp_q,
                        "Ephris+F2R-CV": (1 - lam_cv) * p_eph_q + lam_cv * p_lp_q,
                    }
                    acc_oof = {
                        "acc_ephris": float((p_eph_all.argmax(1) == y_all).mean()),
                        "acc_lp": float((p_lp_all.argmax(1) == y_all).mean()),
                        "acc_cvlam": float((((1 - lam_cv) * p_eph_all + lam_cv * p_lp_all).argmax(1) == y_all).mean()),
                        "acc_pluglam": float((((1 - lam_deploy) * p_eph_all + lam_deploy * p_lp_all).argmax(1) == y_all).mean()),
                    }
                    for method in missing:
                        m = e1.metrics(outputs[method], y_q, C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_context": int(ctx.numel()), "n_oof": int(y_all.size),
                            "n_query": int(qry.numel()),
                            "lambda_brier": round(float(lam_b), 4),
                            "lambda_nll": round(float(lam_n), 4),
                            "lambda_cv": float(lam_cv),
                            "lambda_deploy": lam_deploy,
                            "brier_num": round(num, 4), "brier_den": round(den, 4),
                            "decision": bool(lam_b > 0),
                            "trigger_old": bool(trig), "k_hat": round(k_hat, 3),
                            "h_feat": round(h_feat, 3),
                            "h_hat": None if (h_hat is None or (isinstance(h_hat, float) and math.isnan(h_hat))) else round(h_hat, 4),
                            **acc_oof, **meta, **m, "seconds": round(time.time() - t0, 2),
                        }
                        results.append(rec)
                        done.add((name, shift, level, seed, method))
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "E12", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
