"""E6b: hardened baselines under structural shift.

The supervised baselines are tuned once on the clean graph (hyperparameters
selected by 3-fold cross-validation in E6) and then deployed unchanged on every
shift configuration. This isolates the effect of the shift from re-tuning and
keeps the cost of the sweep manageable.

Methods: SAGE, APPNP, GPRGNN, H2GCN, MLP. Same shift grid and seeds (42, 0, 1)
as E3, so records can be paired with outputs/e3_shift.json (Ephris, LP).
"""
import argparse
import json
import os
import sys
import time
import warnings
from collections import Counter

import numpy as np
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
METHODS = ["SAGE", "APPNP", "GPRGNN", "H2GCN", "MLP"]


def best_configs(datasets):
    """Most frequent (lr, hidden, dropout) per (dataset, method) across E6 seeds."""
    with open(os.path.join(OUT_DIR, "e6_hardened_baselines.json"), encoding="utf-8") as f:
        rows = [r for r in json.load(f) if "error" not in r]
    cfg = {}
    for ds in datasets:
        for m in METHODS:
            cand = [(r["lr"], r["hidden"], r["dropout"]) for r in rows
                    if r["dataset"] == ds and r["method"] == m and "lr" in r]
            if not cand:
                raise RuntimeError(f"no E6 config for {ds} {m}")
            cfg[(ds, m)] = Counter(cand).most_common(1)[0][0]
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e6b_shift_baselines.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]

    results = e1.load_results(args.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    cfg = best_configs(datasets)
    print(f"device={device} existing={len(results)}", flush=True)

    for name in datasets:
        g = e1.load_graph(name)
        x_std_all = F.normalize(g["x"].float(), p=1, dim=1).to(device)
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
                    x_std = F.normalize(x.float(), p=1, dim=1).to(device)
                    ei_d = ei.to(device)
                    ctx_d, qry_d = ctx.to(device), qry.to(device)
                    y_q = y_all[qry_d].cpu().numpy()
                    for m in missing:
                        lr, hidden, dropout = cfg[(name, m)]
                        e1.set_seed(seed)
                        model = e6.build_model(m, x_std.size(1), hidden, g["num_classes"],
                                               dropout).to(device)
                        e6.fit(model, x_std, ei_d, y_all, ctx_d, e6.MAX_EPOCHS, lr)
                        model.eval()
                        with torch.no_grad():
                            prob = torch.softmax(model(x_std, ei_d)[qry_d], dim=1).cpu().numpy()
                        met = e1.metrics(prob, y_q, g["num_classes"])
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": m, "lr": lr, "hidden": hidden, "dropout": dropout,
                            "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                            **meta, **met, "seconds": round(time.time() - t0, 2),
                        }
                        results.append(rec)
                        done.add((name, shift, level, seed, m))
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "E6b", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
