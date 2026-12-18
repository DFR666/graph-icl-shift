"""E2 synthetic CSBM study: how homophily, feature signal and label budget shape
in-context learning (Ephris) vs trained baselines.

For each synthetic graph we also run a "no-edge" control (self-loops only) for
Ephris and GCN, so structure gain = acc(full) - acc(no-edge) quantifies how much
each method relies on graph propagation. Results are resumable in
outputs/e2_synthetic.json.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops, coalesce, remove_self_loops, to_undirected

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris-noEdge", "GCN", "GCN-noEdge", "SAGE", "APPNP", "LP", "MLP"]


def make_csbm(n=1000, num_classes=3, dim=10, homophily=0.5, signal=1.0, avg_deg=10, seed=42):
    rng = np.random.default_rng(seed)
    base = n // num_classes
    counts = [base + (1 if i < n - base * num_classes else 0) for i in range(num_classes)]
    y = np.repeat(np.arange(num_classes), counts)
    rng.shuffle(y)
    q, _ = np.linalg.qr(rng.normal(size=(dim, num_classes)))
    means = q.T * np.sqrt(dim)
    x = signal * means[y] + rng.normal(size=(n, dim))
    rows, cols = [], []
    for i in range(n):
        deg = max(1, int(rng.poisson(avg_deg)))
        same = np.where(y == y[i])[0]
        other = np.where(y != y[i])[0]
        for _ in range(deg):
            pool = same if rng.random() < homophily else other
            pool = pool[pool != i] if pool.size > 1 else pool
            j = int(pool[rng.integers(len(pool))])
            rows.append(i)
            cols.append(j)
    ei = torch.tensor([rows, cols], dtype=torch.long)
    ei, _ = remove_self_loops(ei)
    ei = to_undirected(coalesce(ei), num_nodes=n)
    ei, _ = add_self_loops(ei, num_nodes=n)
    y_t = torch.tensor(y, dtype=torch.long)
    edge_homophily = float((y_t[ei[0]] == y_t[ei[1]]).float().mean())
    g = {
        "name": f"csbm-n{n}-c{num_classes}-d{dim}-h{homophily}-s{signal}-seed{seed}",
        "x": torch.tensor(x, dtype=torch.float32),
        "edge_index": ei,
        "y": y_t,
        "num_classes": num_classes,
        "labeled": torch.arange(n),
        "edge_homophily": edge_homophily,
        "n_edges": int(ei.size(1)),
    }
    return g


def self_loop_only(edge_index, n):
    ei = torch.arange(n, dtype=torch.long).repeat(2, 1)
    return ei


def zscore(x):
    return (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, keepdim=True).clamp_min(1e-6)


def load_results(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--classes", type=int, default=3)
    ap.add_argument("--dim", type=int, default=10)
    ap.add_argument("--homophily", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--signal", default="0.5,1.0,2.0")
    ap.add_argument("--regimes", default="high,low")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e2_synthetic.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    homophilies = [float(s) for s in args.homophily.split(",")]
    signals = [float(s) for s in args.signal.split(",")]
    regimes = [s.strip() for s in args.regimes.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]

    results = load_results(args.out)
    done = {(r["homophily"], r["signal"], r["regime"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = None
    if any(m.startswith("Ephris") for m in methods):
        ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for h in homophilies:
        for s in signals:
            for seed in seeds:
                g = make_csbm(n=args.n, num_classes=args.classes, dim=args.dim,
                              homophily=h, signal=s, seed=seed)
                n = args.n
                x = g["x"].to(device)
                ei = g["edge_index"].to(device)
                ei_self = self_loop_only(ei, n).to(device)
                y = g["y"].to(device)
                x_z = zscore(x)
                for regime in regimes:
                    ctx, val, qry = e1.make_split(g, regime, seed)
                    ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                    y_np = y[qry_d].cpu().numpy()
                    for method in methods:
                        key = (h, s, regime, seed, method)
                        if key in done:
                            continue
                        t0 = time.time()
                        try:
                            if method == "Ephris":
                                prob = ephris_model.predict_proba(
                                    x.cpu(), ei.cpu(), context_indices=ctx,
                                    context_labels=y[ctx].cpu(),
                                )[qry].cpu().numpy()
                            elif method == "Ephris-noEdge":
                                prob = ephris_model.predict_proba(
                                    x.cpu(), ei_self.cpu(), context_indices=ctx,
                                    context_labels=y[ctx].cpu(),
                                )[qry].cpu().numpy()
                            elif method == "LP":
                                prob = e1.label_propagation(x.shape, ei.cpu(), y.cpu(), ctx, qry,
                                                            g["num_classes"])
                            elif method == "GCN-noEdge":
                                prob = e1.train_torch_model("GCN", x_z, ei_self, y, ctx_d, val_d,
                                                            qry_d, g["num_classes"], device, seed)
                            else:
                                prob = e1.train_torch_model(method, x_z, ei, y, ctx_d, val_d,
                                                            qry_d, g["num_classes"], device, seed)
                            m = e1.metrics(prob, y_np, g["num_classes"])
                            rec = {
                                "dataset": "csbm", "homophily": h, "signal": s,
                                "edge_homophily": g["edge_homophily"], "n_edges": g["n_edges"],
                                "regime": regime, "seed": seed, "method": method,
                                "n_nodes": n, "n_classes": g["num_classes"],
                                "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                                **m, "seconds": round(time.time() - t0, 2),
                            }
                        except Exception as exc:  # noqa: BLE001
                            rec = {"dataset": "csbm", "homophily": h, "signal": s,
                                   "regime": regime, "seed": seed, "method": method,
                                   "error": f"{type(exc).__name__}: {exc}"}
                        results.append(rec)
                        done.add(key)
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                        e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
