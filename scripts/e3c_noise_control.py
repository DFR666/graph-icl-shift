"""E3c feature-noise control: is the GNN collapse under feature noise caused by
the L1 row normalization used in the clean protocol, or is it intrinsic?

Same graphs, splits and noise levels as E3 feature_noise, but the input
transform for trained baselines is varied:
- zscore : per-feature standardization over all nodes
- l2     : row L2 normalization
- pca    : top-128 SVD scores (no centering, as in GILT) + per-column standardization
Results in outputs/e3c_noise_control.json (resumable).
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

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402
import e3_shift  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
CONFIGS = [("clean", "none", {}), ("feature_noise", "snr20", {"snr_db": 20}),
           ("feature_noise", "snr10", {"snr_db": 10}), ("feature_noise", "snr5", {"snr_db": 5}),
           ("feature_noise", "snr2", {"snr_db": 2})]
KINDS = ["GCN", "SAGE", "MLP"]
TRANSFORMS = ["zscore", "l2", "pca"]


def transform(x, kind, dim=128):
    x = x.float()
    if kind == "zscore":
        mu = x.mean(dim=0, keepdim=True)
        sd = x.std(dim=0, keepdim=True).clamp_min(1e-6)
        return (x - mu) / sd
    if kind == "l2":
        return F.normalize(x, p=2, dim=1)
    if kind == "pca":
        xn = x.cpu().numpy()
        U, S, _ = np.linalg.svd(xn, full_matrices=False)
        q = min(dim, U.shape[1])
        z = torch.tensor(U[:, :q] * S[:q], dtype=torch.float32, device=x.device)
        mu = z.mean(dim=0, keepdim=True)
        sd = z.std(dim=0, keepdim=True).clamp_min(1e-6)
        return (z - mu) / sd
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e3c_noise_control.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    for name in datasets:
        g = e1.load_graph(name)
        for shift, level, kw in CONFIGS:
            for seed in seeds:
                x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                x_d, ei_d = x.to(device), ei.to(device)
                y = g["y"].to(device)
                ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                y_np = y[qry_d].cpu().numpy()
                for kind in KINDS:
                    for tf in TRANSFORMS:
                        method = f"{kind}-{tf}"
                        key = (name, shift, level, seed, method)
                        if key in done:
                            continue
                        t0 = time.time()
                        try:
                            x_in = transform(x_d, tf)
                            prob = e1.train_torch_model(kind, x_in, ei_d, y, ctx_d, val_d, qry_d,
                                                        g["num_classes"], device, seed)
                            m = e1.metrics(prob, y_np, g["num_classes"])
                            rec = {
                                "dataset": name, "shift": shift, "level": level, "seed": seed,
                                "method": method, "kind": kind, "transform": tf,
                                "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                                **meta, **m, "seconds": round(time.time() - t0, 2),
                            }
                        except Exception as exc:  # noqa: BLE001
                            rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                                   "method": method, "error": f"{type(exc).__name__}: {exc}"}
                        results.append(rec)
                        done.add(key)
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                        e1.save_results(args_cli.out, results)
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
