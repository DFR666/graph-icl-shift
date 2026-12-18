"""E6: hardened baselines.

Re-runs the supervised baselines with (i) a 3-fold cross-validation over the
context to select the learning rate and hidden width, (ii) a fixed 200-epoch
full-batch schedule that follows the official Ephris demo protocol (the same
schedule used by the original baselines, so the comparison is not confounded
by a different training budget), and (iii) two heterophily-aware baselines
(GPRGNN, H2GCN). The selected configuration is refit on the full context, so
every baseline uses exactly the same context labels as graph ICL.

Results are written incrementally to outputs/e6_hardened_baselines.json.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Coauthor
from torch_geometric.nn import GATConv, GCNConv, SAGEConv
from torch_geometric.utils import remove_self_loops

warnings.filterwarnings("ignore")

import e1_baselines as e1  # noqa: E402

ROOT = e1.ROOT
OUT_DIR = e1.OUT_DIR
DATASETS = ["cornell", "texas", "wisconsin", "reed98", "cora"]
EXTRA = ["citeseer", "pubmed", "coauthor-cs"]
SEEDS = [42, 0, 1, 2, 3]

METHODS = ["GCN", "GAT", "SAGE", "APPNP", "MLP", "GPRGNN", "H2GCN"]
GRID = [(lr, hidden, 0.5)
        for lr in (0.01, 0.005)
        for hidden in (64, 128)]
MAX_EPOCHS = 200
N_FOLDS = 3
WEIGHT_DECAY = 5e-4


def load_graph(name):
    return e1.load_graph(name)


def normalized_adj(edge_index, n, mode="sym"):
    row, col = edge_index[0], edge_index[1]
    deg = torch.zeros(n, device=edge_index.device, dtype=torch.float32)
    deg.scatter_add_(0, row, torch.ones_like(row, dtype=torch.float32))
    if mode == "sym":
        d = deg.clamp(min=1).pow(-0.5)
        val = d[row] * d[col]
    else:  # row-normalized mean
        d = deg.clamp(min=1).pow(-1.0)
        val = d[row]
    return torch.sparse_coo_tensor(edge_index, val, (n, n)).coalesce()


class GPRGNN(nn.Module):
    """Chien et al., Adaptive Universal Generalized PageRank GNN, ICLR 2021."""

    def __init__(self, in_dim, hidden, out_dim, K=10, alpha=0.1, dropout=0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden)
        self.lin2 = nn.Linear(hidden, out_dim)
        self.dropout = dropout
        self.K = K
        gamma = torch.tensor([alpha * (1 - alpha) ** k for k in range(K)] +
                             [(1 - alpha) ** K], dtype=torch.float32)
        self.gamma = nn.Parameter(gamma)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        h = F.relu(self.lin1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        n = h.size(0)
        adj = normalized_adj(edge_index, n, "sym")
        z = self.gamma[0] * h
        cur = h
        for k in range(1, self.K + 1):
            cur = torch.sparse.mm(adj, cur)
            z = z + self.gamma[k] * cur
        return self.lin2(z)


class H2GCN(nn.Module):
    """Zhu et al., Beyond Homophily in Graph Neural Networks, NeurIPS 2020.

    Two rounds of ego/neighbor/2-hop separation with mean aggregation and
    concatenation of representations across rounds.
    """

    def __init__(self, in_dim, hidden, out_dim, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        self.w1 = nn.Linear(3 * in_dim, hidden)
        self.w2 = nn.Linear(3 * hidden, hidden)
        self.out = nn.Linear(in_dim + 2 * hidden, out_dim)

    def forward(self, x, edge_index):
        n = x.size(0)
        ei, _ = remove_self_loops(edge_index)
        adj = normalized_adj(ei, n, "row")
        x = F.dropout(x, p=self.dropout, training=self.training)
        h1 = torch.sparse.mm(adj, x)
        h2 = torch.sparse.mm(adj, h1)
        z = F.relu(self.w1(torch.cat([x, h1, h2], dim=1)))
        z = F.dropout(z, p=self.dropout, training=self.training)
        g1 = torch.sparse.mm(adj, z)
        g2 = torch.sparse.mm(adj, g1)
        z2 = F.relu(self.w2(torch.cat([z, g1, g2], dim=1)))
        return self.out(torch.cat([x, z, z2], dim=1))


class BaselineGNN(nn.Module):
    """Same architectures as the original E1 baselines, with configurable width."""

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
            from torch_geometric.nn import APPNP
            self.lin1 = nn.Linear(in_dim, hidden)
            self.lin2 = nn.Linear(hidden, out_dim)
            self.prop = APPNP(K=10, alpha=0.1)
        elif kind == "MLP":
            self.lin1 = nn.Linear(in_dim, hidden)
            self.lin2 = nn.Linear(hidden, out_dim)
        else:
            raise ValueError(kind)

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        if self.kind == "MLP":
            h = F.relu(self.lin1(x))
            h = F.dropout(h, p=self.dropout, training=self.training)
            return self.lin2(h)
        if self.kind == "APPNP":
            h = F.relu(self.lin1(x))
            h = F.dropout(h, p=self.dropout, training=self.training)
            return self.prop(self.lin2(h), edge_index)
        h = self.conv1(x, edge_index)
        h = F.elu(h) if self.kind == "GAT" else F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)


def build_model(kind, in_dim, hidden, out_dim, dropout):
    if kind == "GPRGNN":
        return GPRGNN(in_dim, hidden, out_dim, dropout=dropout)
    if kind == "H2GCN":
        return H2GCN(in_dim, hidden, out_dim, dropout=dropout)
    return BaselineGNN(kind, in_dim, hidden, out_dim, dropout=dropout)


def fit(model, x, edge_index, y, train_idx, epochs, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, edge_index)
        loss = F.cross_entropy(out[train_idx], y[train_idx])
        loss.backward()
        opt.step()
    return model


def eval_acc(model, x, edge_index, y, idx):
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)[idx]
        return float((logits.argmax(dim=1) == y[idx]).float().mean().item())


def make_folds(ctx, y, num_classes, n_folds, seed):
    """Stratified folds over the context, one per class round-robin."""
    gen = torch.Generator().manual_seed(seed + 777)
    fold_id = torch.zeros(ctx.numel(), dtype=torch.long)
    for c in range(num_classes):
        pos = (y[ctx] == c).nonzero(as_tuple=True)[0]
        pos = pos[torch.randperm(pos.numel(), generator=gen)]
        fold_id[pos] = torch.arange(pos.numel()) % n_folds
    return fold_id


def tune_and_predict(kind, x, edge_index, y, ctx, qry, num_classes, seed, n_folds=N_FOLDS):
    """K-fold cross-validation on the context, then refit on the full context.

    The training schedule (200 full-batch epochs) follows the official Ephris
    demo protocol; only the learning rate and hidden width are selected.
    """
    fold_id = make_folds(ctx, y, num_classes, n_folds, seed)
    best = None
    for lr, hidden, dropout in GRID:
        accs = []
        for f in range(n_folds):
            tr = ctx[fold_id != f]
            va = ctx[fold_id == f]
            if tr.numel() == 0 or va.numel() == 0:
                continue
            e1.set_seed(seed)
            model = build_model(kind, x.size(1), hidden, num_classes, dropout).to(x.device)
            fit(model, x, edge_index, y, tr, MAX_EPOCHS, lr)
            accs.append(eval_acc(model, x, edge_index, y, va))
        cv_acc = float(np.mean(accs)) if accs else 0.0
        cand = (cv_acc, lr, hidden, dropout)
        if best is None or cand > best:
            best = cand
    cv_acc, lr, hidden, dropout = best
    e1.set_seed(seed)
    model = build_model(kind, x.size(1), hidden, num_classes, dropout).to(x.device)
    fit(model, x, edge_index, y, ctx, MAX_EPOCHS, lr)
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(x, edge_index)[qry], dim=1).cpu().numpy()
    return prob, {"lr": lr, "hidden": hidden, "dropout": dropout, "epochs": MAX_EPOCHS,
                  "cv_acc": cv_acc}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--regimes", default="high,low")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "e6_hardened_baselines.json"))
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    datasets = [s.strip() for s in args.datasets.split(",") if s.strip()]
    regimes = [s.strip() for s in args.regimes.split(",") if s.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    methods = [s.strip() for s in args.methods.split(",") if s.strip()]

    results = e1.load_results(args.out)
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
        x_std = F.normalize(x, p=1, dim=1)
        for regime in regimes:
            for seed in seeds:
                ctx, val, qry = e1.make_split(g, regime, seed)
                ctx_d, val_d, qry_d = ctx.to(device), val.to(device), qry.to(device)
                y_np = y[qry_d].cpu().numpy()
                for method in methods:
                    key = (name, regime, seed, method)
                    if key in done:
                        continue
                    t0 = time.time()
                    try:
                        extra = {}
                        if method == "Ephris":
                            full = ephris_model.predict_proba(
                                x.cpu(), g["edge_index"], context_indices=ctx,
                                context_labels=y[ctx].cpu())
                            prob_raw = full[qry].cpu().numpy()
                            cls = ephris_model.classes_.cpu().numpy()
                            if cls.tolist() != list(range(g["num_classes"])):
                                prob = np.zeros((prob_raw.shape[0], g["num_classes"]), dtype=np.float32)
                                prob[:, cls] = prob_raw
                            else:
                                prob = prob_raw
                        elif method == "LP":
                            prob = e1.label_propagation(x.shape, g["edge_index"], y.cpu(), ctx, qry,
                                                        g["num_classes"])
                        else:
                            prob, extra = tune_and_predict(method, x_std, edge_index, y, ctx_d,
                                                           qry_d, g["num_classes"], seed)
                        m = e1.metrics(prob, y_np, g["num_classes"])
                        rec = {
                            "dataset": name, "regime": regime, "seed": seed, "method": method,
                            "n_nodes": int(x.shape[0]), "n_features": int(x.shape[1]),
                            "n_classes": int(g["num_classes"]),
                            "n_context": int(ctx.numel()), "n_val": int(val.numel()),
                            "n_query": int(qry.numel()), **m, **extra,
                            "seconds": round(time.time() - t0, 2),
                        }
                    except Exception as exc:  # noqa: BLE001
                        rec = {"dataset": name, "regime": regime, "seed": seed, "method": method,
                               "error": f"{type(exc).__name__}: {exc}"}
                    results.append(rec)
                    done.add(key)
                    print(json.dumps(rec, ensure_ascii=False), flush=True)
                    e1.save_results(args.out, results)
    print("saved", args.out, "total", len(results), flush=True)


if __name__ == "__main__":
    main()
