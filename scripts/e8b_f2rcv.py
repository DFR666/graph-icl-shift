"""E8b: F2R-CV, cross-validated lambda selection with full-context deployment.

E8 showed that F2R pays two costs that are avoidable: (i) when the selected
lambda is 0 the 75% fit context still loses about 3 pp relative to full-context
Ephris; (ii) with 3-7 calibration nodes a single 75/25 split often picks an
extreme lambda (Citeseer k3, seed 42, lambda = 1.0, -16.6 pp).

F2R-CV keeps the pre-registered trigger of E8 unchanged and changes only how
lambda is selected and how the model is deployed:

  * triggered cell -> 3-fold stratified cross-validation inside the context.
    For each fold j, Ephris and label propagation are fitted on the other two
    folds and their fused probabilities are evaluated on fold j.  The pooled
    out-of-fold predictions over all folds choose lambda in
    {0, 0.25, 0.5, 0.75, 1} by accuracy (NLL tie-break).
  * deployment uses the FULL context for both Ephris and LP, fused with the
    selected lambda.  When lambda = 0 the prediction is exactly full-context
    Ephris, so there is no holdout cost.
  * F2R-CV+T fits one temperature on the pooled out-of-fold fused
    probabilities (minimising NLL) and applies it to the deployed fusion.
  * non-triggered cells are identical to Ephris by construction.

Outputs: outputs/e8b_f2rcv.json (resumable).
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

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris+F2R-CV", "Ephris+F2R-CV+T"]


def stratified_folds(ctx, y, num_classes, n_folds, seed):
    gen = torch.Generator().manual_seed(seed + 2000)
    folds = [[] for _ in range(n_folds)]
    for c in range(num_classes):
        idx = ctx[y[ctx] == c]
        if idx.numel() == 0:
            continue
        idx = idx[torch.randperm(idx.numel(), generator=gen)]
        for j in range(idx.numel()):
            folds[j % n_folds].append(int(idx[j].item()))
    folds = [torch.tensor(sorted(f), dtype=torch.long) for f in folds if len(f) > 0]
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,citeseer,pubmed")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--shifts", default="budget")
    ap.add_argument("--levels", default="k3,k5")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e8b_f2rcv.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    only_shifts = None if args_cli.shifts == "all" else set(
        s.strip() for s in args_cli.shifts.split(",") if s.strip())
    only_levels = None if args_cli.levels == "all" else set(
        s.strip() for s in args_cli.levels.split(",") if s.strip())

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = e8.select_configs(g)
        if only_shifts is not None:
            configs = [c for c in configs if c[0] in only_shifts]
        if only_levels is not None:
            configs = [c for c in configs if c[1] in only_levels]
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

                    outputs, info = {}, {}
                    if not trig:
                        prob_full = e4.predict_aligned(ephris_model, x, ei, ctx, y, C)[qry_np]
                        for m_tr in METHODS:
                            outputs[m_tr] = prob_full
                            info[m_tr] = {"n_cal": 0, "lambda": 0.0, "temperature": 1.0,
                                          "fold_acc": []}
                    else:
                        folds = stratified_folds(ctx, y, C, args_cli.n_folds, seed)
                        oof = []
                        for j, cal in enumerate(folds):
                            fit_ctx = torch.tensor(sorted(set(ctx.tolist()) - set(cal.tolist())),
                                                   dtype=torch.long)
                            prob_all = e4.predict_aligned(ephris_model, x, ei, fit_ctx, y, C)
                            p_eph = prob_all[cal.cpu().numpy()]
                            p_lp = e1.label_propagation(x.shape, ei, y, fit_ctx, cal, C)
                            oof.append((p_eph, p_lp, y[cal].numpy()))
                        p_eph_all = np.concatenate([o[0] for o in oof], axis=0)
                        p_lp_all = np.concatenate([o[1] for o in oof], axis=0)
                        y_all = np.concatenate([o[2] for o in oof], axis=0)
                        lam = e4.choose_lambda(p_eph_all, p_lp_all, y_all)
                        fold_acc = [float((((1 - lam) * o[0] + lam * o[1]).argmax(axis=1) == o[2]).mean())
                                    for o in oof]

                        prob_full = e4.predict_aligned(ephris_model, x, ei, ctx, y, C)
                        p_eph_q = prob_full[qry_np]
                        p_lp_q = e1.label_propagation(x.shape, ei, y, ctx, qry, C)
                        fused_q = (1 - lam) * p_eph_q + lam * p_lp_q
                        outputs["Ephris+F2R-CV"] = fused_q
                        info["Ephris+F2R-CV"] = {"n_cal": int(y_all.size), "lambda": float(lam),
                                                 "temperature": 1.0, "fold_acc": fold_acc}
                        fused_oof = (1 - lam) * p_eph_all + lam * p_lp_all
                        t_r = e4.fit_temperature(fused_oof, y_all)
                        outputs["Ephris+F2R-CV+T"] = e4.apply_temperature(fused_q, t_r)
                        info["Ephris+F2R-CV+T"] = {"n_cal": int(y_all.size), "lambda": float(lam),
                                                   "temperature": float(t_r), "fold_acc": fold_acc}

                    for method in missing:
                        m = e1.metrics(outputs[method], y_q, C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_context": int(ctx.numel()),
                            "n_cal": info[method]["n_cal"], "n_query": int(qry.numel()),
                            "lambda": info[method]["lambda"],
                            "temperature": info[method].get("temperature", 1.0),
                            "fold_acc": info[method].get("fold_acc", []),
                            "trigger": trig, "k_hat": round(k_hat, 3),
                            "h_feat": round(h_feat, 3),
                            "h_hat": None if math.isnan(h_hat) else round(h_hat, 4),
                            **meta, **m, "seconds": round(time.time() - t0, 2),
                        }
                        results.append(rec)
                        done.add((name, shift, level, seed, method))
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "E8b", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
