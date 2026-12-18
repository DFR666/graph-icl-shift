"""E3 (second ICL backbone): GILT under the same structure shifts as e3_shift.py.

Runs in the GILT environment (.venv_gilt). Datasets: Cora + WebKB; same shift
configs and splits as E3 so GILT rows pair with Ephris/baseline rows.
"""
import argparse
import json
import os
import sys
import time
import warnings

import torch

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import e1_baselines as e1  # noqa: E402
import e1b_gilt  # noqa: E402
import e3_shift  # noqa: E402
import shifts  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e3_gilt.json"))
    ap.add_argument("--no-tta", action="store_true")
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    use_tta = not args_cli.no_tta

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    args, model, predictor = e1b_gilt.build_model(device)

    for name in datasets:
        g = e1.load_graph(name)
        configs, orig_h = e3_shift.build_configs(g)
        print(f"[{name}] orig_homophily={orig_h:.3f} configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            for seed in seeds:
                key = (name, shift, level, seed)
                if key in done:
                    continue
                t0 = time.time()
                try:
                    x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                    g_shift = {"name": name, "x": x, "edge_index": ei, "y": g["y"],
                               "num_classes": g["num_classes"], "labeled": g["labeled"]}
                    prob, dt = e1b_gilt.infer_prob(args, model, predictor, g_shift, ctx, val, qry,
                                                   device, use_tta)
                    m = e1.metrics(prob, g["y"][qry].numpy(), g["num_classes"])
                    rec = {
                        "dataset": name, "shift": shift, "level": level, "seed": seed,
                        "method": "GILT", "n_nodes": int(g["x"].shape[0]),
                        "n_classes": int(g["num_classes"]),
                        "n_context": int(ctx.numel()), "n_query": int(qry.numel()),
                        **meta, **m, "infer_seconds": round(dt, 2),
                        "seconds": round(time.time() - t0, 2),
                    }
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "GILT", "error": f"{type(exc).__name__}: {exc}"}
                results.append(rec)
                done.add(key)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                e1.save_results(args_cli.out, results)
                torch.cuda.empty_cache()
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
