"""E4 training-free fixes on E3 shift settings: F2 (context-CV gated Ephris+LP
fusion) and F3 (context temperature scaling), alone and combined.

For each (dataset, shift config, seed): run Ephris with the full context and
with a reduced fit-context (75% of each class in context, 25% held out as a
calibration subset). The held-out subset is used only to choose lambda / T;
query labels are never used. Results in outputs/e4_fixes.json (resumable).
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
import shifts  # noqa: E402

OUT_DIR = os.path.join(ROOT, "outputs")
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TEMPS = np.exp(np.linspace(np.log(0.05), np.log(10.0), 80))


def predict_aligned(model, x, ei, ctx, y, num_classes):
    """Ephris probabilities re-indexed to global class ids 0..C-1."""
    full = model.predict_proba(x, ei, context_indices=ctx, context_labels=y[ctx]).cpu().numpy()
    cls = model.classes_.cpu().numpy()
    if cls.tolist() == list(range(num_classes)):
        return full
    out = np.zeros((full.shape[0], num_classes), dtype=np.float32)
    out[:, cls] = full
    return out


def split_context_cal(g, ctx, seed, frac=0.25):
    y = g["y"]
    gen = torch.Generator().manual_seed(seed + 1000)
    fit, cal = [], []
    for c in range(g["num_classes"]):
        idx = ctx[y[ctx] == c]
        if idx.numel() == 0:
            continue
        idx = idx[torch.randperm(idx.numel(), generator=gen)]
        n_cal = max(1, int(idx.numel() * frac)) if idx.numel() >= 2 else 0
        if idx.numel() - n_cal < 1:
            n_cal = 0
        cal.append(idx[:n_cal])
        fit.append(idx[n_cal:])
    fit = torch.cat(fit)
    cal = torch.cat([c for c in cal if c.numel() > 0]) if any(c.numel() > 0 for c in cal) else fit[:1]
    return fit.sort().values, cal.sort().values


def nll(prob, y):
    p = prob[np.arange(len(y)), y].clip(1e-12, 1.0)
    return float(-np.log(p).mean())


def fit_temperature(prob_cal, y_cal):
    logits = np.log(prob_cal.clip(1e-12, 1.0))
    best_t, best_nll = 1.0, float("inf")
    for t in TEMPS:
        z = logits / t
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        p = ez / ez.sum(axis=1, keepdims=True)
        val = nll(p, y_cal)
        if val < best_nll:
            best_nll, best_t = val, float(t)
    return best_t


def apply_temperature(prob, t):
    logits = np.log(prob.clip(1e-12, 1.0)) / t
    logits = logits - logits.max(axis=1, keepdims=True)
    ez = np.exp(logits)
    return ez / ez.sum(axis=1, keepdims=True)


def choose_lambda(p_eph_cal, p_lp_cal, y_cal):
    best_l, best_score = 0.0, (-1.0, float("inf"))
    for lam in LAMBDAS:
        fused = (1 - lam) * p_eph_cal + lam * p_lp_cal
        acc = float((fused.argmax(axis=1) == y_cal).mean())
        key = (acc, -nll(fused, y_cal))
        if key > best_score:
            best_score, best_l = key, lam
    return best_l


def estimate_context_homophily(ei, y, ctx):
    ctx_set = set(ctx.tolist())
    ei_np = ei.cpu().numpy()
    both = 0
    same = 0
    for u, v in zip(ei_np[0], ei_np[1]):
        if u == v:
            continue
        if u in ctx_set and v in ctx_set:
            both += 1
            same += int(y[u].item() == y[v].item())
    return same / both if both > 0 else float("nan")


def select_configs(g):
    configs, _ = e3_shift.build_configs(g)
    keep = []
    for shift, level, kw in configs:
        if shift in ("clean", "query_prior", "context_imbalance"):
            keep.append((shift, level, kw))
        elif shift == "homophily":
            keep.append((shift, level, kw))
        elif shift == "feature_noise" and level in ("snr5", "snr2"):
            keep.append((shift, level, kw))
        elif shift == "degree":
            keep.append((shift, level, kw))
    # budget: k=5 matches the E1 low-label regime; k=3 and k=10 bracket the E3 failure regime
    keep.append(("budget", "k3", {"k": 3}))
    keep.append(("budget", "k5", {"k": 5}))
    keep.append(("budget", "k10", {"k": 10}))
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="cora,cornell,texas,wisconsin")
    ap.add_argument("--seeds", default="42,0")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e4_fixes.json"))
    args_cli = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]
    # Ephris-75 is the matched-context control (75% fit-context, no fix);
    # F3a uses a 10% holdout when the context is large (>=200 nodes) and 25% otherwise.
    methods = ["Ephris", "Ephris-75", "Ephris+F2", "Ephris+F3", "Ephris+F3a", "Ephris+F2+F3"]

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["shift"], r["level"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    from ephris import EphrisClassifier

    ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = e1.load_graph(name)
        configs = select_configs(g)
        print(f"[{name}] configs={len(configs)}", flush=True)
        for shift, level, kw in configs:
            for seed in seeds:
                missing = [m for m in methods if (name, shift, level, seed, m) not in done]
                if not missing:
                    continue
                t0 = time.time()
                try:
                    x, ei, ctx, val, qry, meta = e3_shift.apply_shift(g, shift, level, kw, seed)
                    y = g["y"]
                    C = g["num_classes"]
                    y_q = y[qry].numpy()
                    qry_np = qry.cpu().numpy()
                    need_full = "Ephris" in missing
                    need_fit = any(m in missing for m in ("Ephris-75", "Ephris+F2", "Ephris+F3",
                                                          "Ephris+F2+F3"))
                    need_adapt = "Ephris+F3a" in missing
                    need_lp = any(m in missing for m in ("Ephris+F2", "Ephris+F2+F3"))
                    h_hat = estimate_context_homophily(ei, y, ctx)

                    outputs = {}
                    info = {}
                    if need_full:
                        prob_full = predict_aligned(ephris_model, x, ei, ctx, y, C)[qry_np]
                        outputs["Ephris"] = prob_full
                        info["Ephris"] = {"n_cal": 0, "lambda": 0.0, "temperature": 1.0}
                    if need_fit:
                        fit_ctx, cal = split_context_cal(g, ctx, seed)
                        prob_fit_all = predict_aligned(ephris_model, x, ei, fit_ctx, y, C)
                        p_eph_cal = prob_fit_all[cal.cpu().numpy()]
                        y_cal = y[cal].numpy()
                        prob_deploy = prob_fit_all[qry_np]
                        t_f2 = fit_temperature(p_eph_cal, y_cal)
                        lam = 0.0
                        fused_qry = None
                        t_f23 = 1.0
                        if need_lp:
                            p_lp_cal = e1.label_propagation(x.shape, ei, y, fit_ctx, cal, C)
                            p_lp_qry = e1.label_propagation(x.shape, ei, y, fit_ctx, qry, C)
                            lam = choose_lambda(p_eph_cal, p_lp_cal, y_cal)
                            fused_cal = (1 - lam) * p_eph_cal + lam * p_lp_cal
                            fused_qry = (1 - lam) * prob_deploy + lam * p_lp_qry
                            t_f23 = fit_temperature(fused_cal, y_cal)
                        if "Ephris-75" in missing:
                            outputs["Ephris-75"] = prob_deploy
                            info["Ephris-75"] = {"n_cal": int(cal.numel()), "lambda": 0.0,
                                                 "temperature": 1.0}
                        if "Ephris+F3" in missing:
                            outputs["Ephris+F3"] = apply_temperature(prob_deploy, t_f2)
                            info["Ephris+F3"] = {"n_cal": int(cal.numel()), "lambda": 0.0,
                                                 "temperature": float(t_f2)}
                        if "Ephris+F2" in missing:
                            outputs["Ephris+F2"] = fused_qry
                            info["Ephris+F2"] = {"n_cal": int(cal.numel()), "lambda": float(lam),
                                                 "temperature": 1.0}
                        if "Ephris+F2+F3" in missing:
                            outputs["Ephris+F2+F3"] = apply_temperature(fused_qry, t_f23)
                            info["Ephris+F2+F3"] = {"n_cal": int(cal.numel()), "lambda": float(lam),
                                                    "temperature": float(t_f23)}
                    if need_adapt:
                        frac_a = 0.10 if ctx.numel() >= 200 else 0.25
                        fit_a, cal_a = split_context_cal(g, ctx, seed, frac=frac_a)
                        prob_fit_a = predict_aligned(ephris_model, x, ei, fit_a, y, C)
                        p_cal_a = prob_fit_a[cal_a.cpu().numpy()]
                        t_a = fit_temperature(p_cal_a, y[cal_a].numpy())
                        outputs["Ephris+F3a"] = apply_temperature(prob_fit_a[qry_np], t_a)
                        info["Ephris+F3a"] = {"n_cal": int(cal_a.numel()), "lambda": 0.0,
                                              "temperature": float(t_a), "holdout_frac": frac_a}

                    for method in missing:
                        m = e1.metrics(outputs[method], y_q, C)
                        rec = {
                            "dataset": name, "shift": shift, "level": level, "seed": seed,
                            "method": method, "n_context": int(ctx.numel()),
                            "n_cal": info[method]["n_cal"], "n_query": int(qry.numel()),
                            "lambda": info[method]["lambda"],
                            "temperature": info[method]["temperature"],
                            "holdout_frac": info[method].get("holdout_frac", None),
                            "h_hat": None if math.isnan(h_hat) else round(h_hat, 4),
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
