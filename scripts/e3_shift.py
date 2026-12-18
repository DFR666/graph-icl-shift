"""E3 structure-shift stress test on real graphs (Ephris vs trained baselines).

Shifts: homophily rewiring, feature noise (SNR dB), query class-prior shift,
context class imbalance, degree-stratified query, label budget k.
Clean rows are recomputed with the same code so OOD gaps are paired per seed.
Results are resumable in outputs/e3_shift.json.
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
import shifts  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "GCN", "SAGE", "APPNP", "LP", "MLP"]
DATASETS = ["cora", "cornell", "texas", "wisconsin", "reed98"]
SEEDS = [42, 0, 1]


def build_configs(g):
    """Return list of (shift_name, level, kwargs) for one graph."""
    orig_h = shifts.homophily(g["edge_index"], g["y"])
    # common target grid for all graphs so per-level cross-dataset means are comparable
    targets = [0.7, 0.5, 0.3, 0.2]
    configs = [("clean", "none", {})]
    for t in targets:
        configs.append(("homophily", f"h{t:.1f}", {"target_h": t}))
    for snr in (20, 10, 5, 2):
        configs.append(("feature_noise", f"snr{snr}", {"snr_db": snr}))
    configs.append(("query_prior", "rho0.5", {"rho": 0.5}))
    configs.append(("context_imbalance", "ratio20", {"ratio": 20}))
    configs.append(("degree", "top25", {"stratum": "top"}))
    configs.append(("degree", "bottom25", {"stratum": "bottom"}))
    for k in (1, 3, 10, 20):
        configs.append(("budget", f"k{k}", {"k": k}))
    return configs, orig_h


def apply_shift(g, shift, level, kw, seed):
    """Return (x, edge_index, ctx, val, qry, meta)."""
    n = int(g["x"].shape[0])
    y = g["y"]
    x = g["x"].clone()
    ei = g["edge_index"].clone()
    ctx, val, qry = e1.make_split(g, "high", seed)
    meta = {"orig_homophily": shifts.homophily(g["edge_index"], y)}
    if shift == "clean":
        pass
    elif shift == "homophily":
        ei = shifts.rewire_to_homophily(g["edge_index"], y, kw["target_h"], seed=seed)
    elif shift == "feature_noise":
        x = shifts.add_feature_noise(x, kw["snr_db"], seed)
    elif shift == "query_prior":
        qry = shifts.query_prior_indices(qry, y, g["num_classes"], rho=kw["rho"], seed=seed)
    elif shift == "context_imbalance":
        # same total context budget, re-drawn from all labeled nodes with a long-tail
        # class allocation; the query set is the remaining labeled nodes (no overlap)
        total = int(ctx.numel())
        ctx = shifts.imbalanced_context_indices(y, g["num_classes"], total,
                                                ratio=kw["ratio"], seed=seed,
                                                pool=g["labeled"])
        mask = torch.ones(n, dtype=torch.bool)
        mask[ctx] = False
        qry = g["labeled"][mask[g["labeled"]]]
        val = ctx[:1]
    elif shift == "degree":
        qry = shifts.degree_strata(qry, g["edge_index"], n, stratum=kw["stratum"])
    elif shift == "budget":
        ctx, val = shifts.kshot_context(y, g["num_classes"], kw["k"], seed)
        # query = all remaining labeled nodes
        mask = torch.ones(n, dtype=torch.bool)
        mask[ctx] = False
        qry = g["labeled"][mask[g["labeled"]]]
    else:
        raise ValueError(shift)
    meta["edge_homophily"] = shifts.homophily(ei, y)
    return x, ei, ctx, val, qry, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--shifts", default="all")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e3_shift.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]
    only_shifts = None if args.shifts == "all" else set(s.strip() for s in args.shifts.split(","))

    results = e1.load_results(args.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = EphrisClassifier(random_state=42, device=str(device)) if "Ephris" in methods else None

    for name in datasets:
        g = e1.load_graph(name)
        configs, orig_h = build_configs(g)
        print(f"[{name}] orig_homophily={orig_h:.3f} configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            if only_shifts is not None and shift not in only_shifts:
                continue
            for seed in seeds:
                x, ei, ctx, val, qry, meta = apply_shift(g, shift, level, kw, seed)
                x = x.to(device)
                ei = ei.to(device)
                y = g["y"].to(device)
                ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                y_np = y[qry_d].cpu().numpy()
                x_z = e1.standardize(x, ctx_d)
                for method in methods:
                    key = (name, shift, level, seed, method)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        if method == "Ephris":
                            full = ephris_model.predict_proba(
                                x.cpu(), ei.cpu(), context_indices=ctx,
                                context_labels=y[ctx].cpu(),
                            )
                            prob_raw = full[qry].cpu().numpy()
                            cls = ephris_model.classes_.cpu().numpy()
                            if cls.tolist() != list(range(g["num_classes"])):
                                prob = np.zeros((prob_raw.shape[0], g["num_classes"]),
                                                dtype=np.float32)
                                prob[:, cls] = prob_raw
                            else:
                                prob = prob_raw
                        elif method == "LP":
                            prob = e1.label_propagation(x.shape, ei.cpu(), y.cpu(), ctx, qry,
                                                        g["num_classes"])
                        else:
                            prob = e1.train_torch_model(method, x_z, ei, y, ctx_d, val_d, qry_d,
                                                        g["num_classes"], device, seed)
                        m = e1.metrics(prob, y_np, g["num_classes"])
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_nodes": int(g["x"].shape[0]),
                            "n_classes": int(g["num_classes"]),
                            "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                            **meta, **m, "seconds": round(time.time() - t0, 2),
                        }
                    except Exception as exc:  # noqa: BLE001
                        rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                               "method": method, "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    done.add(key)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
