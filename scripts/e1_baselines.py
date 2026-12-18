"""E1 baselines: Ephris vs GCN/GAT/GraphSAGE/APPNP/LP/MLP on five public graphs.

Two label regimes (high: 50/25/25; low: 5-shot per class), five seeds.
Results are written incrementally to outputs/e1_baselines.json (resumable).
"""
import argparse
import json
import os
import random
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from scipy.sparse.linalg import spsolve
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch_geometric.datasets import LINKXDataset, Planetoid, WebKB
from torch_geometric.nn import APPNP, GATConv, GCNConv, SAGEConv
from torch_geometric.utils import add_self_loops, coalesce, remove_self_loops, to_undirected

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

SEEDS = [42, 0, 1, 2, 3]
METHODS = ["Ephris", "GCN", "GAT", "SAGE", "APPNP", "LP", "MLP"]
DATASETS = ["cornell", "texas", "wisconsin", "reed98", "cora"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_graph(name):
    if name in ("cornell", "texas", "wisconsin"):
        ds = WebKB(root=DATA_DIR, name=name.capitalize())
    elif name == "reed98":
        ds = LINKXDataset(root=DATA_DIR, name="reed98")
    elif name == "cora":
        ds = Planetoid(root=DATA_DIR, name="Cora")
    else:
        raise ValueError(name)
    d = ds[0]
    y = d.y.view(-1).long()
    labeled = (y >= 0).nonzero(as_tuple=True)[0]
    classes, encoded = y[labeled].unique(sorted=True, return_inverse=True)
    y_full = torch.full_like(y, -1)
    y_full[labeled] = encoded
    edge_index, _ = remove_self_loops(d.edge_index)
    edge_index = to_undirected(coalesce(edge_index), num_nodes=d.num_nodes)
    edge_index, _ = add_self_loops(edge_index, num_nodes=d.num_nodes)
    return {
        "name": name,
        "x": d.x.float(),
        "edge_index": edge_index,
        "y": y_full,
        "num_classes": int(classes.numel()),
        "labeled": labeled,
    }


def make_split(g, regime, seed):
    """Per-class labeled split shared by all methods.

    high: half of each class is the labeled context (same 50/50 protocol as
          E0); a quarter of the context is additionally flagged as a
          calibration subset (val) and stays available to every method, so
          all methods train on the identical labeled set.
    low:  k=5 labeled nodes per class, all used as context.
    """
    y = g["y"]
    labeled = g["labeled"]
    gen = torch.Generator().manual_seed(seed)
    ctx, val, qry = [], [], []
    for c in range(g["num_classes"]):
        idx = labeled[y[labeled] == c]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n = len(idx)
        if regime == "high":
            n_ctx = max(1, n // 2)
        elif regime == "low":
            n_ctx = min(5, max(1, n - 2))
        else:
            raise ValueError(regime)
        c_idx = idx[:n_ctx]
        n_val = max(1, n_ctx // 4) if n_ctx >= 4 else 0
        ctx.append(c_idx)
        val.append(c_idx[n_ctx - n_val:] if n_val > 0 else torch.empty(0, dtype=torch.long))
        qry.append(idx[n_ctx:])
    ctx = torch.cat(ctx)
    val = torch.cat(val) if val else torch.empty(0, dtype=torch.long)
    qry = torch.cat(qry)
    return ctx.sort().values, val, qry.sort().values


def ece_score(prob, y_true, n_bins=15):
    conf = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def metrics(prob, y_true, num_classes):
    pred = prob.argmax(axis=1)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }
    if num_classes == 2:
        out["auroc"] = float(roc_auc_score(y_true, prob[:, 1]))
    else:
        out["auroc"] = None
    out["ece"] = ece_score(prob, y_true)
    return out


def standardize(x, ctx):
    """L1 row normalization, identical to the Ephris demo baseline protocol."""
    return F.normalize(x, p=1, dim=1)


class GNN(nn.Module):
    def __init__(self, kind, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.kind = kind
        self.dropout = dropout
        if kind == "GCN":
            self.conv1 = GCNConv(in_dim, hidden, add_self_loops=False)
            self.conv2 = GCNConv(hidden, out_dim, add_self_loops=False)
        elif kind == "GAT":
            self.conv1 = GATConv(in_dim, hidden // 4, heads=4, dropout=dropout, add_self_loops=False)
            self.conv2 = GATConv(hidden, out_dim, heads=1, concat=False, dropout=dropout,
                                 add_self_loops=False)
        elif kind == "SAGE":
            self.conv1 = SAGEConv(in_dim, hidden)
            self.conv2 = SAGEConv(hidden, out_dim)
        elif kind == "APPNP":
            self.lin1 = nn.Linear(in_dim, hidden)
            self.lin2 = nn.Linear(hidden, out_dim)
            self.prop = APPNP(K=10, alpha=0.1)
        else:
            raise ValueError(kind)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        if self.kind == "APPNP":
            h = F.relu(self.lin1(x))
            h = F.dropout(h, p=self.dropout, training=self.training)
            return self.prop(self.lin2(h), edge_index)
        h = self.conv1(x, edge_index)
        h = F.elu(h) if self.kind == "GAT" else F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin2(x)


def train_torch_model(kind, x, edge_index, y, ctx, val, qry, num_classes, device, seed,
                      max_epochs=200, patience=10 ** 9):
    set_seed(seed)
    if kind == "MLP":
        model = MLP(x.size(1), 64, num_classes).to(device)
        forward = lambda: model(x)
    else:
        model = GNN(kind, x.size(1), 64, num_classes).to(device)
        forward = lambda: model(x, edge_index)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    y_ctx = y[ctx]
    for epoch in range(max_epochs):
        model.train()
        opt.zero_grad()
        out = forward()
        loss = F.cross_entropy(out[ctx], y_ctx)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(forward()[qry], dim=1).cpu().numpy()
    return prob


def label_propagation(x_shape, edge_index, y, ctx, qry, num_classes, alpha=0.9, device="cpu"):
    n = x_shape[0]
    ei = edge_index.cpu().numpy()
    rows = np.concatenate([ei[0], ei[1]])
    cols = np.concatenate([ei[1], ei[0]])
    data = np.ones(len(rows), dtype=np.float32)
    A = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    A.data[:] = 1.0
    deg = np.asarray(A.sum(axis=1)).ravel()
    d_inv_sqrt = np.power(np.maximum(deg, 1e-12), -0.5)
    D = sparse.diags(d_inv_sqrt)
    S = D @ A @ D
    Y = np.zeros((n, num_classes), dtype=np.float32)
    Y[ctx.cpu().numpy(), y[ctx].cpu().numpy()] = 1.0
    M = sparse.eye(n, format="csr") - alpha * S
    F_mat = spsolve(M.tocsc(), Y)
    prob = F_mat[qry.cpu().numpy()]
    prob = prob / np.maximum(prob.sum(axis=1, keepdims=True), 1e-12)
    return prob.astype(np.float32)


def load_results(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_results(path, results):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--regimes", default="high,low")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e1_baselines.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    regimes = [s.strip() for s in args.regimes.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]

    results = load_results(args.out)
    done = {(r["dataset"], r["regime"], r["seed"], r["method"]) for r in results}
    print(f"device={device} existing={len(results)}", flush=True)

    ephris_model = None
    if "Ephris" in methods:
        from ephris import EphrisClassifier

        ephris_model = EphrisClassifier(random_state=42, device=str(device))

    for name in datasets:
        g = load_graph(name)
        x = g["x"].to(device)
        edge_index = g["edge_index"].to(device)
        y = g["y"].to(device)
        for regime in regimes:
            for seed in seeds:
                ctx, val, qry = make_split(g, regime, seed)
                ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                y_np = y[qry_d].cpu().numpy()
                x_std = standardize(x, ctx_d)
                for method in methods:
                    key = (name, regime, seed, method)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        if method == "Ephris":
                            full = ephris_model.predict_proba(
                                x.cpu(), g["edge_index"], context_indices=ctx,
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
                            prob = label_propagation(x.shape, g["edge_index"], y.cpu(), ctx, qry, g["num_classes"])
                        elif method == "MLP":
                            prob = train_torch_model("MLP", x_std, edge_index, y, ctx_d, val_d, qry_d,
                                                     g["num_classes"], device, seed)
                        else:
                            prob = train_torch_model(method, x_std, edge_index, y, ctx_d, val_d, qry_d,
                                                     g["num_classes"], device, seed)
                        m = metrics(prob, y_np, g["num_classes"])
                        rec = {
                            "dataset": name, "regime": regime, "seed": seed, "method": method,
                            "n_nodes": int(x.shape[0]), "n_features": int(x.shape[1]),
                            "n_classes": int(g["num_classes"]),
                            "n_context": int(ctx.numel()), "n_val": int(val.numel()), "n_query": int(qry.numel()),
                            **m, "seconds": round(time.time() - t0, 2),
                        }
                    except Exception as exc:  # noqa: BLE001
                        rec = {"dataset": name, "regime": regime, "seed": seed, "method": method,
                               "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    done.add(key)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
