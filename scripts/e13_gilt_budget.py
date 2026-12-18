"""E13: second backbone (GILT) on the budget grid, with the plug-in fusion rule.

Tests whether the failure mode (small context, many classes) and the plug-in
Brier-optimal LP fusion (E12) are specific to Ephris or also appear for a
different graph in-context learner.  For each (dataset, level, seed):
  * 3-fold stratified CV inside the context gives out-of-fold GILT and LP
    probabilities; the Brier-optimal weight lam* and the convex NLL minimiser
    are computed from them (no trigger, no grid);
  * deployment uses the full context for GILT and LP, fused with clip(lam*,0,1).
Methods written: GILT, GILT+LPplug, GILT+F2R-CV (grid lambda, for reference), LP.
Run with the GILT virtual environment.  Outputs: outputs/e13_gilt_budget.json.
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
import e8_f2r as e8  # noqa: E402
import e8b_f2rcv as e8b  # noqa: E402
import e12_plugin_fusion as e12  # noqa: E402
import e1b_gilt as gilt  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["GILT", "GILT+LPplug", "GILT+F2R-CV", "LP"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,citeseer,pubmed,cornell,texas,wisconsin,reed98")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--levels", default="k3,k5")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e13_gilt_budget.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    levels = set(s.strip() for s in args_cli.levels.split(",") if s.strip())

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    args, model, predictor = gilt.build_model(device)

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
                    g_use = g
                    if not (torch.equal(x, g["x"]) and torch.equal(ei, g["edge_index"])):
                        g_use = dict(g)
                        g_use["x"], g_use["edge_index"] = x, ei

                    folds = e8b.stratified_folds(ctx, y, C, args_cli.n_folds, seed)
                    oof = []
                    for cal in folds:
                        fit_ctx = torch.tensor(sorted(set(ctx.tolist()) - set(cal.tolist())),
                                               dtype=torch.long)
                        val_f = fit_ctx[:1]
                        p_g, _ = gilt.infer_prob(args, model, predictor, g_use, fit_ctx, val_f, cal,
                                                 device, use_tta=True)
                        p_l = e1.label_propagation(x.shape, ei, y, fit_ctx, cal, C)
                        oof.append((np.asarray(p_g), p_l, y[cal].numpy()))
                    p_g_all = np.concatenate([o[0] for o in oof], axis=0)
                    p_l_all = np.concatenate([o[1] for o in oof], axis=0)
                    y_all = np.concatenate([o[2] for o in oof], axis=0)

                    lam_b, num, den = e12.brier_lambda(p_g_all, p_l_all, y_all)
                    lam_n = e12.nll_lambda(p_g_all, p_l_all, y_all)
                    lam_cv = e4_choose(p_g_all, p_l_all, y_all)
                    lam_dep = float(np.clip(lam_b, 0.0, 1.0))

                    p_g_q, dt = gilt.infer_prob(args, model, predictor, g_use, ctx, val, qry,
                                                device, use_tta=True)
                    p_g_q = np.asarray(p_g_q)
                    p_l_q = e1.label_propagation(x.shape, ei, y, ctx, qry, C)
                    outputs = {
                        "GILT": p_g_q,
                        "GILT+LPplug": (1 - lam_dep) * p_g_q + lam_dep * p_l_q,
                        "GILT+F2R-CV": (1 - lam_cv) * p_g_q + lam_cv * p_l_q,
                        "LP": p_l_q,
                    }
                    for method in missing:
                        m = e1.metrics(outputs[method], y_q, C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_context": int(ctx.numel()), "n_oof": int(y_all.size),
                            "n_query": int(qry.numel()),
                            "lambda_brier": round(float(lam_b), 4),
                            "lambda_nll": round(float(lam_n), 4),
                            "lambda_cv": float(lam_cv), "lambda_deploy": lam_dep,
                            "decision": bool(lam_b > 0),
                            "trigger_old": bool(trig), "k_hat": round(k_hat, 3),
                            "h_feat": round(h_feat, 3),
                            "acc_oof_gilt": float((p_g_all.argmax(1) == y_all).mean()),
                            "acc_oof_lp": float((p_l_all.argmax(1) == y_all).mean()),
                            **meta, **m, "seconds": round(time.time() - t0, 2),
                        }
                        results.append(rec)
                        done.add((name, shift, level, seed, method))
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
                    torch.cuda.empty_cache()
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "E13", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
    print("saved", args_cli.out, "total", len(results), flush=True)


def e4_choose(p_e, p_l, y):
    """Grid lambda selection by accuracy (NLL tie-break), same as E4/E8b."""
    best_l, best_key = 0.0, (-1.0, float("inf"))
    for lam in (0.0, 0.25, 0.5, 0.75, 1.0):
        fused = (1 - lam) * p_e + lam * p_l
        acc = float((fused.argmax(axis=1) == y).mean())
        p = np.clip(fused[np.arange(len(y)), y], 1e-12, None)
        nll = float(-np.log(p).mean())
        key = (acc, -nll)
        if key > best_key:
            best_key, best_l = key, lam
    return best_l


if __name__ == "__main__":
    main()
