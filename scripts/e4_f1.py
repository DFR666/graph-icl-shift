"""E4 F1: structure-aware context selection vs random selection at fixed budget.

A labeled pool of 25% of each class is available; we must choose k=5 labeled
nodes per class for the context. "ppr" ranks pool candidates by personalized
PageRank mass anchored at the query nodes (graph structure only, no query
labels); "random" picks uniformly. Evaluated under clean / homophily / noise.
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch
from scipy import sparse
from scipy.sparse.linalg import spsolve
from torch_geometric.utils import add_self_loops, remove_self_loops

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402
import e3_shift  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")


def predict_aligned(model, x, ei, ctx, y, num_classes):
    """Ephris probabilities re-indexed to global class ids 0..C-1."""
    full = model.predict_proba(x, ei, context_indices=ctx, context_labels=y[ctx]).cpu().numpy()
    cls = model.classes_.cpu().numpy()
    if cls.tolist() == list(range(num_classes)):
        return full
    out = np.zeros((full.shape[0], num_classes), dtype=np.float32)
    out[:, cls] = full
    return out


def ppr_scores(edge_index, n, anchors, alpha=0.9):
    ei, _ = remove_self_loops(edge_index)
    ei, _ = add_self_loops(ei, num_nodes=n)
    rows = ei[0].cpu().numpy()
    cols = ei[1].cpu().numpy()
    data = np.ones(len(rows), dtype=np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5)
    D = sparse.diags(d_inv_sqrt)
    S = D @ A @ D
    s = np.zeros(n, dtype=np.float32)
    s[anchors.cpu().numpy()] = 1.0
    s = s / max(s.sum(), 1e-12)
    M = sparse.eye(n, format="csr") - alpha * S
    return spsolve(M.tocsc(), s)


def make_pool_query(g, seed, pool_frac=0.25):
    y = g["y"]
    gen = torch.Generator().manual_seed(seed + 7)
    pool, qry = [], []
    for c in range(g["num_classes"]):
        idx = torch.where(y == c)[0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n_pool = max(5, int(len(idx) * pool_frac)) if len(idx) > 6 else max(1, len(idx) // 2)
        n_pool = min(n_pool, len(idx))
        pool.append(idx[:n_pool])
        qry.append(idx[n_pool:])
    pool = torch.cat(pool).sort().values
    qry = torch.cat(qry).sort().values
    return pool, qry


def select_context(g, pool, y, qry, k, strategy, seed, ei):
    C = g["num_classes"]
    n = int(g["x"].shape[0])
    chosen = []
    if strategy == "ppr":
        score = ppr_scores(ei, n, qry)
    elif strategy == "random":
        gen = torch.Generator().manual_seed(seed + 13)
        score = None
    else:
        raise ValueError(strategy)
    for c in range(C):
        cand = pool[y[pool] == c]
        if cand.numel() <= k:
            chosen.append(cand)
            continue
        if strategy == "ppr":
            sc = score[cand.numpy()]
            top = cand[torch.tensor(np.argsort(-sc)[:k])]
        else:
            perm = torch.randperm(cand.numel(), generator=gen)[:k]
            top = cand[perm]
        chosen.append(top)
    ctx = torch.cat(chosen).sort().values
    return ctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e4_f1.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    strategies = ["random", "ppr"]

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["strategy"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs, _ = e3_shift.build_configs(g)
        keep = []
        for shift, level, kw in configs:
            if shift == "clean":
                keep.append((shift, level, kw))
            elif shift == "homophily":
                keep.append((shift, level, kw))
            elif shift == "feature_noise" and level in ("snr5",):
                keep.append((shift, level, kw))
        for shift, level, kw in keep:
            for seed in seeds:
                x, ei, _, _, _, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                y = g["y"]
                C = g["num_classes"]
                pool, qry = make_pool_query(g, seed)
                for strategy in strategies:
                    key = (name, shift, level, seed, strategy)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        ctx = select_context(g, pool, y, qry, args_cli.k, strategy, seed, ei)
                        prob = predict_aligned(ephris_model, x, ei, ctx, y, C)[qry.cpu().numpy()]
                        m = e1.metrics(prob, y[qry].numpy(), C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "strategy": strategy, "k": args_cli.k,
                            "n_pool": int(pool.numel()), "n_context": int(ctx.numel()),
                            "n_query": int(qry.numel()), **meta, **m,
                            "seconds": round(time.time() - t0, 2),
                        }
                    except Exception as exc:  # noqa: BLE001
                        rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                               "strategy": strategy, "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    done.add(key)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
