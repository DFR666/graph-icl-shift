"""E11: joint (C, k, h, s) CSBM grid for the finite-context reference and the
two-regime boundary of the structure gain.

Extends E2/E2b with a crossed grid of number of classes C and context size k
(labels per class), so that the finite-context reference
    m^2(k) = mu^4 / (L^2 + 2 mu^2/k + 2 d/k + d/k^2)
can be tested out of sample across C, s and k.  Methods: Ephris, Ephris-noEdge,
MLP, LP, SAGE.  Results are resumable in outputs/e11_csbm_grid.json.
"""
import argparse
import json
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
import e2_synthetic as e2  # noqa: E402
import e2b_budget as e2b  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris-noEdge", "MLP", "LP", "SAGE"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--dim", type=int, default=10)
    ap.add_argument("--classes", default="2,3,5,7")
    ap.add_argument("--homophily", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--signal", default="0.5,1.0")
    ap.add_argument("--kshots", default="1,3,5,10,20")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e11_csbm_grid.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    classes = [int(c) for c in args.classes.split(",")]
    homophilies = [float(s) for s in args.homophily.split(",")]
    signals = [float(s) for s in args.signal.split(",")]
    kshots = [int(s) for s in args.kshots.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]

    results = e1.load_results(args.out)
    done = {(r["n_classes"], r["homophily"], r["signal"], r["k"], r["seed"], r["method"])
            for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier
    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for C in classes:
        for s in signals:
            for seed in seeds:
                for h in homophilies:
                    g = e2.make_csbm(n=args.n, num_classes=C, dim=args.dim,
                                     homophily=h, signal=s, seed=seed)
                    x = g["x"].to(device)
                    ei = g["edge_index"].to(device)
                    ei_self = e2.self_loop_only(ei, args.n).to(device)
                    y = g["y"].to(device)
                    x_z = e2.zscore(x)
                    for k in kshots:
                        ctx, val, qry = e2b.make_ksplit(g, k, seed)
                        ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                        y_np = y[qry_d].cpu().numpy()
                        for method in methods:
                            key = (C, h, s, k, seed, method)
                            if key in done:
                                continue
                            t0 = time.time()
                            try:
                                if method == "Ephris":
                                    prob = ephris_model.predict_proba(
                                        x.cpu(), ei.cpu(), context_indices=ctx,
                                        context_labels=y[ctx].cpu())[qry].cpu().numpy()
                                elif method == "Ephris-noEdge":
                                    prob = ephris_model.predict_proba(
                                        x.cpu(), ei_self.cpu(), context_indices=ctx,
                                        context_labels=y[ctx].cpu())[qry].cpu().numpy()
                                elif method == "LP":
                                    prob = e1.label_propagation(x.shape, ei.cpu(), y.cpu(), ctx, qry, C)
                                else:
                                    prob = e1.train_torch_model(method, x_z, ei, y, ctx_d, val_d, qry_d,
                                                                C, device, seed)
                                m = e1.metrics(prob, y_np, C)
                                rec = {
                                    "dataset": "csbm", "n_classes": C, "homophily": h,
                                    "edge_homophily": g["edge_homophily"], "signal": s,
                                    "k": k, "seed": seed, "method": method,
                                    "n_nodes": args.n, "n_context": int(ctx.numel()),
                                    "n_query": int(qry.numel()), "n_edges": int(ei.size(1)),
                                    **m, "seconds": round(time.time() - t0, 2),
                                }
                            except Exception as exc:  # noqa: BLE001
                                rec = {"dataset": "csbm", "n_classes": C, "homophily": h, "signal": s,
                                       "k": k, "seed": seed, "method": method,
                                       "error": f"{type(exc).__name__}: {exc}"}
                            results.append(rec)
                            done.add(key)
                            if "error" in rec:
                                print("ERROR", rec["error"], flush=True)
                        e1.save_results(args.out, results)
                    print(f"C={C} s={s} seed={seed} h={h} done total={len(results)}", flush=True)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
