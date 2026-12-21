"""E25: L2-normalized inputs for the hardened baselines under structural shift.

Re-runs the 64-cell shift suite (4 graphs x 16 shifts x 3 seeds) for the seven
feature-based baselines with row-L2-normalized inputs, so that the comparison
with Ephris (which receives raw features) is not confounded by the L1
normalization of the official protocol.  LP is excluded (it uses labels and
edges only) and Ephris is unchanged.

Protocol mirrors E6/E6b: hyperparameters (lr, hidden) are selected by 3-fold
cross-validation on the clean graph under L2 inputs (seeds 42/0/1, most
frequent configuration), then deployed unchanged on every shift; 200
full-batch epochs, dropout 0.5, weight decay 5e-4.

Outputs:
  outputs/e25_l2_tuning.json   clean-graph CV records (one per graph/method/seed)
  outputs/e25_l2_stress.json   shifted cells (dataset, shift, level, seed, method)
"""
import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402
import e3_shift  # noqa: E402
import e6_hardened_baselines as e6  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["GCN", "GAT", "SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]


def l2(x):
    return F.normalize(x.float(), p=2, dim=1)


def tuning_configs(path):
    rows = e1.load_results(path)
    cfg = {}
    for (ds, m), _ in {(r["dataset"], r["method"]): 1 for r in rows}.items():
        cand = [(r["lr"], r["hidden"], r["dropout"]) for r in rows
                if r["dataset"] == ds and r["method"] == m and "lr" in r]
        if not cand:
            raise RuntimeError(f"no E25 tuning config for {ds} {m}")
        cfg[(ds, m)] = Counter(cand).most_common(1)[0][0]
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--tune-out", default=os.path.join(OUT_DIR, "e25_l2_tuning.json"))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e25_l2_stress.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]
    print(f"device={device}", flush=True)

    # step 1: clean-graph CV under L2 inputs
    tune = e1.load_results(args.tune_out)
    done_t = {(r["dataset"], r["method"], r["seed"]) for r in tune}
    for name in datasets:
        g = e1.load_graph(name)
        y_all = g["y"].to(device)
        C = g["num_classes"]
        for seed in seeds:
            missing = [m for m in methods if (name, m, seed) not in done_t]
            if not missing:
                continue
            x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, "clean", "none", {}, seed)
            x_l2 = l2(x).to(device)
            ei_d = ei.to(device)
            ctx_d, qry_d = ctx.to(device), qry.to(device)
            y_q = y_all[qry_d].cpu().numpy()
            for m in missing:
                t0 = time.time()
                prob, info = e6.tune_and_predict(m, x_l2, ei_d, y_all, ctx_d, qry_d, C, seed)
                met = e1.metrics(prob, y_q, C)
                rec = {"dataset": name, "method": m, "seed": seed, "transform": "l2",
                       "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                       **meta, **info, **met, "seconds": round(time.time() - t0, 2)}
                tune.append(rec)
                done_t.add((name, m, seed))
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                e1.save_results(args.tune_out, tune)

    cfg = tuning_configs(args.tune_out)

    # step 2: shifted cells with the L2-tuned configurations
    results = e1.load_results(args.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"existing={len(results)}", flush=True)
    for name in datasets:
        g = e1.load_graph(name)
        ei_all = g["edge_index"].to(device)
        y_all = g["y"].to(device)
        configs, _ = e3_shift.build_configs(g)
        for shift, level, kw in configs:
            for seed in seeds:
                missing = [m for m in methods if (name, shift, level, seed, m) not in done]
                if not missing:
                    continue
                t0 = time.time()
                try:
                    x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                    x_l2 = l2(x).to(device)
                    ei_d = ei.to(device)
                    ctx_d, qry_d = ctx.to(device), qry.to(device)
                    y_q = y_all[qry_d].cpu().numpy()
                    for m in missing:
                        lr, hidden, dropout = cfg[(name, m)]
                        e1.set_seed(seed)
                        model = e6.build_model(m, x_l2.size(1), hidden, g["num_classes"],
                                               dropout).to(device)
                        e6.fit(model, x_l2, ei_d, y_all, ctx_d, e6.MAX_EPOCHS, lr)
                        model.eval()
                        with torch.no_grad():
                            prob = torch.softmax(model(x_l2, ei_d)[qry_d], dim=1).cpu().numpy()
                        met = e1.metrics(prob, y_q, g["num_classes"])
                        rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                               "method": m, "transform": "l2",
                               "lr": lr, "hidden": hidden, "dropout": dropout,
                               "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                               **meta, **met, "seconds": round(time.time() - t0, 2)}
                        results.append(rec)
                        done.add((name, shift, level, seed, m))
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "E25", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
