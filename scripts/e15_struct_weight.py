"""E15: Brier-optimal structure weight between Ephris with edges and Ephris
without edges (structure abstention).  For a mixture p_lam = (1 - lam) p_E +
lam p_0, the Brier risk is quadratic in lam and minimised at
lam* = <e - p_E, p_0 - p_E> / ||p_0 - p_E||^2; lam* > 0 means abstaining from
the graph improves Brier risk.  lam* is estimated out of fold (3-fold
stratified split of the context) and deployed on the full context.  The rule
has no hand-set trigger and no grid; it is the direct test of the signed
finite-context law: where structure hurts, the weight should move to 1.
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
import e3_shift  # noqa: E402
import e4_fixes as e4  # noqa: E402
import e8_f2r as e8  # noqa: E402
import e8b_f2rcv as e8b  # noqa: E402
import e12_plugin_fusion as e12  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--levels", default="k3,k5")
    ap.add_argument("--n-folds", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e15_struct_weight.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    levels = set(s.strip() for s in args.levels.split(",") if s.strip())

    results = e1.load_results(args.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier
    model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = [c for c in e8.select_configs(g) if c[0] == "budget" and c[1] in levels]
        print(f"[{name}] configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            for seed in seeds:
                if (name, shift, level, seed) in done:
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

                    folds = e8b.stratified_folds(ctx, y, C, args.n_folds, seed)
                    oof = []
                    for cal in folds:
                        fit_ctx = torch.tensor(sorted(set(ctx.tolist()) - set(cal.tolist())),
                                               dtype=torch.long)
                        pe = e4.predict_aligned(model, x, ei, fit_ctx, y, C)[cal.cpu().numpy()]
                        p0 = e4.predict_aligned(model, x, ei_self, fit_ctx, y, C)[cal.cpu().numpy()]
                        oof.append((pe, p0, y[cal].numpy()))
                    p_eph_all = np.concatenate([o[0] for o in oof], axis=0)
                    p_0_all = np.concatenate([o[1] for o in oof], axis=0)
                    y_all = np.concatenate([o[2] for o in oof], axis=0)

                    lam_b, num, den = e12.brier_lambda(p_eph_all, p_0_all, y_all)
                    lam_deploy = float(np.clip(lam_b, 0.0, 1.0))

                    pe_q = e4.predict_aligned(model, x, ei, ctx, y, C)[qry_np]
                    p0_q = e4.predict_aligned(model, x, ei_self, ctx, y, C)[qry_np]
                    p_mix = (1 - lam_deploy) * pe_q + lam_deploy * p0_q

                    acc_eph_oof = float((p_eph_all.argmax(1) == y_all).mean())
                    acc_0_oof = float((p_0_all.argmax(1) == y_all).mean())
                    acc_mix_oof = float((((1 - lam_deploy) * p_eph_all + lam_deploy * p_0_all).argmax(1) == y_all).mean())
                    rec = {
                        "dataset": name, "shift": shift, "level": level, "seed": seed,
                        "n_context": int(ctx.numel()), "n_oof": int(y_all.size), "n_query": int(qry.numel()),
                        "lambda_brier": round(float(lam_b), 4),
                        "brier_num": round(num, 4), "brier_den": round(den, 4),
                        "decision": bool(lam_b > 0),
                        "trigger_old": bool(trig), "k_hat": round(k_hat, 3), "h_feat": round(h_feat, 3),
                        "acc_ephris_oof": round(acc_eph_oof, 4), "acc_noedge_oof": round(acc_0_oof, 4),
                        "acc_mix_oof": round(acc_mix_oof, 4),
                        "acc_ephris": round(float((pe_q.argmax(1) == y_q).mean()), 4),
                        "acc_noedge": round(float((p0_q.argmax(1) == y_q).mean()), 4),
                        "acc_struct": round(float((p_mix.argmax(1) == y_q).mean()), 4),
                        "ece_ephris": round(float(e1.metrics(pe_q, y_q, C)["ece"]), 4),
                        "ece_noedge": round(float(e1.metrics(p0_q, y_q, C)["ece"]), 4),
                        "ece_struct": round(float(e1.metrics(p_mix, y_q, C)["ece"]), 4),
                        **meta, "seconds": round(time.time() - t0, 2),
                    }
                    results.append(rec)
                    done.add((name, shift, level, seed))
                    print(json.dumps({k: rec[k] for k in ("dataset", "level", "seed", "lambda_brier", "acc_ephris", "acc_noedge", "acc_struct")}, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
