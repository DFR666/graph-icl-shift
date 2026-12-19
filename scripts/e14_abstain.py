"""E14: structure abstention on real graphs (Ephris with edges vs Ephris without
edges vs label propagation) under the budget cells used by E12.

Motivation: the signed finite-context analysis of E11 shows that graph
structure can hurt a homophily-pretrained in-context predictor when the
neighbor signal is anti-aligned (alpha < 0) and the context is small.  If the
no-edge variant is better on some real cells, a rule that abstains from the
graph is a concrete training-free correction.  Resumable.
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
import e2_synthetic as e2  # noqa: E402
import e3_shift  # noqa: E402
import e4_fixes as e4  # noqa: E402
import e8_f2r as e8  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris-noEdge", "LP"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--levels", default="k3,k5")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e14_abstain.json"))
    args = ap.parse_args()

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    levels = set(s.strip() for s in args.levels.split(",") if s.strip())

    results = e1.load_results(args.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier
    model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = [c for c in e8.select_configs(g) if c[0] == "budget" and c[1] in levels]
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
                    n = int(x.shape[0])
                    ei_self = e2.self_loop_only(ei, n)
                    trig, k_hat, h_hat, h_feat = e8.trigger_stats(g, x, ei, ctx)

                    outputs = {}
                    if "Ephris" in missing or "Ephris-noEdge" in missing:
                        p = e4.predict_aligned(model, x, ei, ctx, y, C)[qry_np]
                        outputs["Ephris"] = p
                        p0 = e4.predict_aligned(model, x, ei_self, ctx, y, C)[qry_np]
                        outputs["Ephris-noEdge"] = p0
                    if "LP" in missing:
                        outputs["LP"] = e1.label_propagation(x.shape, ei, y, ctx, qry, C)

                    for method in missing:
                        m = e1.metrics(outputs[method], y_q, C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_context": int(ctx.numel()),
                            "n_query": int(qry.numel()),
                            "trigger_old": bool(trig), "k_hat": round(k_hat, 3),
                            "h_feat": round(h_feat, 3),
                            **meta, **m, "seconds": round(time.time() - t0, 2),
                        }
                        results.append(rec)
                        done.add((name, shift, level, seed, method))
                        print(json.dumps({k: rec[k] for k in ("dataset", "level", "seed", "method", "accuracy", "h_feat")},
                                         ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "E14", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
