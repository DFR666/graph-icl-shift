"""E1b second backbone: GILT (frozen encoder + in-context predictor) on the E1 graphs.

Uses the released checkpoint and GILT's own preprocessing (MPLP features, PCA,
normalization), while keeping the E1 splits: the same context/query nodes as
e1_baselines.py are written into data.context_sample so every method sees the
same labels. Results are appended to outputs/e1b_gilt.json (resumable).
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
from torch_geometric.data import Data
from torch_sparse import SparseTensor

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GILT_ROOT = os.path.join(ROOT, "code", "gilt")
sys.path.insert(0, HERE)
sys.path.insert(0, GILT_ROOT)

import e1_baselines as e1  # noqa: E402
from src.checkpoint_utils import (  # noqa: E402
    load_checkpoint_config,
    load_checkpoint_states,
    override_args_from_checkpoint,
)
from src.config import parse_joint_training_args  # noqa: E402
from src.data_utils import apply_random_projection_augmentation, process_data  # noqa: E402
from src.engine_nc import (  # noqa: E402
    _apply_tta_view_input_normalization,
    test_single_with_logits,
)
from src.model import PFNPredictorNodeCls, PureGCN_v1  # noqa: E402

CHECKPOINT = os.path.join(GILT_ROOT, "checkpoints", "gilt_model.pt")
OUT_DIR = os.path.join(ROOT, "outputs")


def build_model(device):
    old_argv = sys.argv
    sys.argv = ["gilt-eval"]
    try:
        args = parse_joint_training_args()
    finally:
        sys.argv = old_argv
    _, checkpoint = load_checkpoint_config(CHECKPOINT)
    override_args_from_checkpoint(args, checkpoint["args"])
    model = PureGCN_v1(args.hidden, num_layers=args.num_layers, hidden=args.hidden,
                       dp=args.dp, norm=args.norm, norm_affine=args.gnn_norm_affine).to(device)
    predictor = PFNPredictorNodeCls(
        hidden_dim=args.hidden, nhead=args.nhead, num_layers=args.transformer_layers,
        mlp_layers=args.mlp_layers, dropout=args.dp, norm=args.norm,
        norm_affine=args.mlp_norm_affine, normalize=args.normalize_class_h, norm_type="pre",
        ffn_expansion_ratio=args.ffn_expansion_ratio, head_num_layers=args.head_num_layers,
        nc_head_num_layers=args.nc_head_num_layers, lp_head_num_layers=args.lp_head_num_layers,
        gc_head_num_layers=args.gc_head_num_layers,
        mplp_signature_dim=args.mplp_signature_dim, mplp_num_hops=args.mplp_num_hops,
        mplp_feature_combine=args.mplp_feature_combine, mplp_prop_type=args.mplp_prop_type,
        mplp_signature_sampling=args.mplp_signature_sampling,
        mplp_use_subgraph=args.mplp_use_subgraph, mplp_use_degree=args.mplp_use_degree,
    ).to(device)
    load_checkpoint_states(checkpoint, model, predictor)
    model.eval()
    predictor.eval()
    return args, model, predictor


def make_gilt_data(g):
    n = int(g["x"].shape[0])
    data = Data(x=g["x"].float().clone(), edge_index=g["edge_index"].clone(),
                y=g["y"].clone(), num_nodes=n, name=g["name"])
    data.adj_t = SparseTensor.from_edge_index(g["edge_index"], sparse_sizes=(n, n))
    data.adj_t = data.adj_t.to_symmetric().coalesce()
    return data


def _view_logits(args, model, predictor, data, ctx, val, qry, device):
    with torch.no_grad():
        _, _, test_logits = test_single_with_logits(
            model, predictor, data, ctx.to(device), val.to(device), qry.to(device),
            args.test_batch_size, args=args, use_cs=False,
        )
    return test_logits.float()


def infer_prob(args, model, predictor, g, ctx, val, qry, device, use_tta=True):
    """Run GILT (with optional TTA) on graph g for the given split; returns prob and seconds."""
    if val.numel() == 0:
        val = ctx[:1]
    data = make_gilt_data(g)
    split_idx = {"train": ctx.clone(), "valid": val.clone(), "test": qry.clone()}
    torch.manual_seed(42)
    np.random.seed(42)
    process_data(data, split_idx, args.hidden, args.context_num, False, False, True, 0,
                 True, "gpu" if device.type == "cuda" else "cpu", 10000, process_test_only=False)
    data.context_sample = ctx.clone()
    data = data.to(device)
    t0 = time.time()
    logits_list = [_view_logits(args, model, predictor, data, ctx, val, qry, device)]
    if use_tta:
        n_aug = int(getattr(args, "tta_num_augmentations", 5))
        pca_target_dim = int(args.hidden)
        for aug_idx in range(n_aug):
            data_for_aug = data.clone()
            data_for_aug.x = data.x_original.to(device).clone()
            data_aug = apply_random_projection_augmentation(
                data_for_aug, hidden_dim_range=None,
                activation_pool=["identity"] if getattr(args, "tta_linear_projection", True) else None,
                seed=999000 + aug_idx, verbose=False, rank=0,
                max_hidden_dim=getattr(args, "augmentation_max_dim", 1000),
            )
            q = min(pca_target_dim, data_aug.x.shape[0], data_aug.x.shape[1])
            U, S, _ = torch.pca_lowrank(data_aug.x, q=q)
            x_pca = torch.mm(U, torch.diag(S))
            if x_pca.shape[1] < pca_target_dim:
                pad = torch.zeros(x_pca.shape[0], pca_target_dim - x_pca.shape[1],
                                  device=x_pca.device)
                x_pca = torch.cat([x_pca, pad], dim=1)
            data_aug.x = _apply_tta_view_input_normalization(x_pca, args)
            logits_list.append(_view_logits(args, model, predictor, data_aug, ctx, val, qry, device))
    dt = time.time() - t0
    probs = torch.stack([F.softmax(lg, dim=1) for lg in logits_list]).mean(dim=0)
    return probs.cpu().numpy(), dt


def run_one(args, model, predictor, g, regime, seed, device, use_tta=True):
    ctx, val, qry = e1.make_split(g, regime, seed)
    prob, dt = infer_prob(args, model, predictor, g, ctx, val, qry, device, use_tta)
    y_true = g["y"][qry].numpy()
    return prob, y_true, dt, int(ctx.numel()), int(qry.numel())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(e1.DATASETS))
    ap.add_argument("--regimes", default="high,low")
    ap.add_argument("--seeds", default="42,0,1,2,3")
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e1b_gilt.json"))
    ap.add_argument("--no-tta", action="store_true")
    args_cli = ap.parse_args()
    use_tta = not args_cli.no_tta

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args_cli.datasets.split(",") if s.strip()]
    regimes = [s.strip() for s in args_cli.regimes.split(",") if s.strip()]
    seeds = [int(s) for s in args_cli.seeds.split(",") if s.strip()]

    results = e1.load_results(args_cli.out)
    done = {(r["dataset"], r["regime"], r["seed"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    args, model, predictor = build_model(device)

    for name in datasets:
        g = e1.load_graph(name)
        for regime in regimes:
            for seed in seeds:
                key = (name, regime, seed)
                if key in done:
                    continue
                t0 = time.time()
                try:
                    prob, y_true, dt, n_ctx, n_qry = run_one(args, model, predictor, g,
                                                             regime, seed, device, use_tta)
                    m = e1.metrics(prob, y_true, g["num_classes"])
                    rec = {
                        "dataset": name, "regime": regime, "seed": seed, "method": "GILT",
                        "n_nodes": int(g["x"].shape[0]), "n_classes": int(g["num_classes"]),
                        "n_context": n_ctx, "n_query": n_qry, **m,
                        "infer_seconds": round(dt, 2), "total_seconds": round(time.time() - t0, 2),
                        "device": str(device),
                    }
                except Exception as exc:  # noqa: BLE001
                    rec = {"dataset": name, "regime": regime, "seed": seed, "method": "GILT",
                           "error": f"{type(exc).__name__}: {exc}"}
                results.append(rec)
                done.add(key)
                print(json.dumps(rec, ensure_ascii=False), flush=True)
                e1.save_results(args_cli.out, results)
                torch.cuda.empty_cache()
    print("saved", args_cli.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
