"""E2b label-budget curves on synthetic CSBM graphs.

Varies the number of context nodes per class k in {1,3,5,10,20} at fixed
feature signal s=1 and three homophily levels; tests the saturation hypothesis
H2 for in-context learning vs trained GNNs and non-graph baselines.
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

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "GCN", "SAGE", "APPNP", "LP", "MLP"]


def make_ksplit(g, k, seed):
    y = g["y"]
    gen = torch.Generator().manual_seed(seed)
    ctx, val, qry = [], [], []
    for c in range(g["num_classes"]):
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n = len(idx)
        n_ctx = min(k, max(1, n - 1))
        c_idx = idx[:n_ctx]
        n_val = max(1, n_ctx // 4) if n_ctx >= 4 else 0
        ctx.append(c_idx)
        val.append(c_idx[n_ctx - n_val:] if n_val > 0 else torch.empty(0, dtype=torch.long))
        qry.append(idx[n_ctx:])
    ctx = torch.cat(ctx).sort().values
    val = torch.cat(val) if any(v.numel() > 0 for v in val) else ctx[:1]
    if val.numel() == 0:
        val = ctx[:1]
    qry = torch.cat(qry).sort().values
    return ctx, val, qry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--classes", type=int, default=3)
    ap.add_argument("--dim", type=int, default=10)
    ap.add_argument("--homophily", default="0.3,0.5,0.9")
    ap.add_argument("--signal", type=float, default=1.0)
    ap.add_argument("--kshots", default="1,3,5,10,20")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e2b_budget.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    homophilies = [float(s) for s in args.homophily.split(",")]
    kshots = [int(s) for s in args.kshots.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]

    results = e1.load_results(args.out)
    done = {(r["homophily"], r["k"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = EphrisClassifier(random_state=42, device=str(device)) if "Ephris" in methods else None

    for h in homophilies:
        for seed in seeds:
            g = e2.make_csbm(n=args.n, num_classes=args.classes, dim=args.dim,
                             homophily=h, signal=args.signal, seed=seed)
            x = g["x"].to(device)
            ei = g["edge_index"].to(device)
            y = g["y"].to(device)
            x_z = e2.zscore(x)
            for k in kshots:
                ctx, val, qry = make_ksplit(g, k, seed)
                ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                y_np = y[qry_d].cpu().numpy()
                for method in methods:
                    key = (h, k, seed, method)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        if method == "Ephris":
                            prob = ephris_model.predict_proba(
                                x.cpu(), ei.cpu(), context_indices=ctx,
                                context_labels=y[ctx].cpu(),
                            )[qry].cpu().numpy()
                        elif method == "LP":
                            prob = e1.label_propagation(x.shape, ei.cpu(), y.cpu(), ctx, qry,
                                                        g["num_classes"])
                        else:
                            prob = e1.train_torch_model(method, x_z, ei, y, ctx_d, val_d, qry_d,
                                                        g["num_classes"], device, seed)
                        m = e1.metrics(prob, y_np, g["num_classes"])
                        rec = {
                            "dataset": "csbm", "homophily": h, "edge_homophily": g["edge_homophily"],
                            "signal": args.signal, "k": k, "seed": seed, "method": method,
                            "n_nodes": args.n, "n_classes": g["num_classes"],
                            "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                            **m, "seconds": round(time.time() - t0, 2),
                        }
                    except Exception as exc:  # noqa: BLE001
                        rec = {"dataset": "csbm", "homophily": h, "k": k, "seed": seed,
                               "method": method, "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    done.add(key)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
