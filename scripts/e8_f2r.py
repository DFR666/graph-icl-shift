"""E8: regime-aware LP fusion (F2R).

F2R decides at inference time whether to fuse label propagation into the graph
ICL probabilities, using only quantities observable at deployment: the mean
context size per class k_hat, the homophily h_hat estimated on the subgraph
induced by the labeled context nodes, and the number of classes C.

Trigger (pre-registered): 2 <= k_hat <= 5, C >= 3, and feature homophily
h_feat >= 1.5, where h_feat is the ratio of mean edge cosine similarity to
mean random-pair cosine similarity (computed from features and edges only,
no labels). The lower bound k_hat >= 2 ensures at least one calibration node
per class; h_feat separates feature-homophilous citation/coauthorship graphs
(Cora 3.01, Citeseer 4.28, PubMed 3.79, Coauthor-CS 6.58) from the WebKB
graphs (1.02-1.11) and Reed98 (1.28).
When triggered, F2R runs the E4 F2 procedure (per-class 75/25 fit/calibration
split, lambda selected on the calibration set by accuracy with NLL tie-break,
probability fusion (1-lambda) p_Ephris + lambda p_LP). Otherwise F2R is plain
Ephris on the full context, so it pays no holdout cost on graphs or regimes
where the fusion is not expected to help.

Outputs: outputs/e8_f2r.json (resumable).
"""
import argparse
import json
import math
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
import e3_shift  # noqa: E402
import e4_fixes as e4  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
METHODS = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F2R", "Ephris+F2R+T"]


def select_configs(g):
    configs, _ = e3_shift.build_configs(g)
    keep = []
    for shift, level, kw in configs:
        if shift in ("clean", "query_prior", "context_imbalance", "homophily"):
            keep.append((shift, level, kw))
        elif shift == "feature_noise" and level in ("snr5", "snr2"):
            keep.append((shift, level, kw))
        elif shift == "degree":
            keep.append((shift, level, kw))
        elif shift == "budget":
            keep.append((shift, level, kw))
    keep.append(("budget", "k5", {"k": 5}))
    return keep


def feature_homophily(x, ei, chunk=4096, seed=0):
    """Ratio of mean edge cosine similarity to mean random-pair cosine similarity.

    Computed from node features and edges only (no labels); used as the
    structural gate for F2R. A value of 1 means edges are no more feature
    similar than random pairs.
    """
    xn = x.detach().cpu().numpy().astype(np.float32)
    ei = ei.detach().cpu().numpy()
    m = ei[0] != ei[1]
    row, col = ei[0][m], ei[1][m]
    xn = xn / np.maximum(np.linalg.norm(xn, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(seed)
    ri = rng.integers(0, xn.shape[0], size=(len(row), 2))
    ce, cr = [], []
    for i in range(0, len(row), chunk):
        r, c = row[i:i + chunk], col[i:i + chunk]
        ce.append((xn[r] * xn[c]).sum(1))
        rr, cc = ri[i:i + chunk, 0], ri[i:i + chunk, 1]
        cr.append((xn[rr] * xn[cc]).sum(1))
    return float(np.concatenate(ce).mean() / max(np.concatenate(cr).mean(), 1e-12))


def trigger_stats(g, x, ei, ctx):
    C = g["num_classes"]
    k_hat = ctx.numel() / float(C)
    h_hat = e4.estimate_context_homophily(ei, g["y"], ctx)
    h_feat = feature_homophily(x, ei)
    trig = (2.0 <= k_hat <= 5.0) and (C >= 3) and (h_feat >= 1.5)
    return bool(trig), float(k_hat), h_hat, float(h_feat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin,reed98")
    ap.add_argument("--seeds", default="42,0,1")
    ap.add_argument("--shifts", default="all")
    ap.add_argument("--levels", default="all")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e8_f2r.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    only_shifts = None if args_cli.shifts == "all" else set(
        s.strip() for s in args_cli.shifts.split(",") if s.strip())
    only_levels = None if args_cli.levels == "all" else set(
        s.strip() for s in args_cli.levels.split(",") if s.strip())

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = select_configs(g)
        if only_shifts is not None:
            configs = [c for c in configs if c[0] in only_shifts]
        if only_levels is not None:
            configs = [c for c in configs if c[1] in only_levels]
        print(f"[{name}] configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            for seed in seeds:
                missing = [m for m in METHODS
                           if (name, shift, level, seed, m) not in done]
                if not missing:
                    continue
                t0 = time.time()
                try:
                    x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                    y = g["y"]
                    C = g["num_classes"]
                    y_q = y[qry].numpy()
                    qry_np = qry.cpu().numpy()
                    trig, k_hat, h_hat, h_feat = trigger_stats(g, x, ei, ctx)

                    need_full = ("Ephris" in missing) or ("Ephris+F2R" in missing and not trig)
                    need_fit = any(m in missing for m in ("Ephris-75", "Ephris+F2")) or \
                        (("Ephris+F2R" in missing or "Ephris+F2R+T" in missing) and trig)

                    outputs = {}
                    info = {}
                    if need_full:
                        prob_full = e4.predict_aligned(ephris_model, x, ei, ctx, y, C)[qry_np]
                        outputs["Ephris"] = prob_full
                        info["Ephris"] = {"n_cal": 0, "lambda": 0.0, "temperature": 1.0}
                    if need_fit:
                        fit_ctx, cal = e4.split_context_cal(g, ctx, seed)
                        prob_fit_all = e4.predict_aligned(ephris_model, x, ei, fit_ctx, y, C)
                        p_eph_cal = prob_fit_all[cal.cpu().numpy()]
                        y_cal = y[cal].numpy()
                        prob_deploy = prob_fit_all[qry_np]
                        p_lp_cal = e1.label_propagation(x.shape, ei, y, fit_ctx, cal, C)
                        p_lp_qry = e1.label_propagation(x.shape, ei, y, fit_ctx, qry, C)
                        lam = e4.choose_lambda(p_eph_cal, p_lp_cal, y_cal)
                        fused_qry = (1 - lam) * prob_deploy + lam * p_lp_qry
                        if "Ephris-75" in missing:
                            outputs["Ephris-75"] = prob_deploy
                            info["Ephris-75"] = {"n_cal": int(cal.numel()), "lambda": 0.0, "temperature": 1.0}
                        if "Ephris+F2" in missing:
                            outputs["Ephris+F2"] = fused_qry
                            info["Ephris+F2"] = {"n_cal": int(cal.numel()), "lambda": float(lam), "temperature": 1.0}
                        if "Ephris+F2R" in missing and trig:
                            outputs["Ephris+F2R"] = fused_qry
                            info["Ephris+F2R"] = {"n_cal": int(cal.numel()), "lambda": float(lam), "temperature": 1.0}
                        if "Ephris+F2R+T" in missing and trig:
                            fused_cal = (1 - lam) * p_eph_cal + lam * p_lp_cal
                            t_r = e4.fit_temperature(fused_cal, y_cal)
                            outputs["Ephris+F2R+T"] = e4.apply_temperature(fused_qry, t_r)
                            info["Ephris+F2R+T"] = {"n_cal": int(cal.numel()), "lambda": float(lam),
                                                    "temperature": float(t_r)}
                    for m_tr in ("Ephris+F2R", "Ephris+F2R+T"):
                        if m_tr in missing and not trig:
                            outputs[m_tr] = outputs["Ephris"]
                            info[m_tr] = {"n_cal": 0, "lambda": 0.0, "temperature": 1.0}

                    for method in missing:
                        m = e1.metrics(outputs[method], y_q, C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_context": int(ctx.numel()),
                            "n_cal": info[method]["n_cal"], "n_query": int(qry.numel()),
                            "lambda": info[method]["lambda"],
                            "temperature": info[method].get("temperature", 1.0),
                            "trigger": trig, "k_hat": round(k_hat, 3),
                            "h_feat": round(h_feat, 3),
                            "h_hat": None if math.isnan(h_hat) else round(h_hat, 4),
                            "h_hat_ctx": None if math.isnan(h_hat) else round(h_hat, 4),
                            **meta, **m, "seconds": round(time.time() - t0, 2),
                        }
                        results.append(rec)
                        done.add((name, shift, level, seed, method))
                        print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "shift": shift, "level": level, "seed": seed,
                           "method": "Ephris", "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args_cli.out, results)
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
