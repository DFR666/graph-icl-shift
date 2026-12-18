"""E0 smoke test: Ephris on WebKB-Cornell with a seeded 50/50 context/query split."""
import json
import os
import time
import warnings

import torch
from torch_geometric.datasets import WebKB
from torch_geometric.utils import add_self_loops, to_undirected

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    torch.set_num_threads(8)
    t0 = time.time()
    ds = WebKB(root=DATA_DIR, name="Cornell")
    d = ds[0]
    y = d.y.view(-1).long()
    num_classes = int(y.max()) + 1
    gen = torch.Generator().manual_seed(42)
    ctx, qry = [], []
    for c in range(num_classes):
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        half = max(1, len(idx) // 2)
        ctx.append(idx[:half])
        qry.append(idx[half:])
    ctx = torch.cat(ctx)
    qry = torch.cat(qry)
    edge_index = to_undirected(d.edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=d.num_nodes)

    from ephris import EphrisClassifier

    model = EphrisClassifier(random_state=42, device="cpu")
    t1 = time.time()
    prob = model.predict_proba(
        d.x, edge_index,
        context_indices=ctx, context_labels=y[ctx],
    )
    t2 = time.time()
    pred = prob[qry].argmax(dim=1)
    acc = float((pred == y[qry]).float().mean().item())
    result = {
        "dataset": "WebKB-Cornell",
        "nodes": int(d.num_nodes),
        "edges": int(edge_index.size(1)),
        "features": int(d.num_features),
        "classes": num_classes,
        "context_size": int(ctx.numel()),
        "query_size": int(qry.numel()),
        "accuracy": acc,
        "load_seconds": round(t1 - t0, 2),
        "predict_seconds": round(t2 - t1, 2),
        "device": "cpu",
        "seed": 42,
        "note": "50/50 stratified context/query split; README demo reports 81.52% for Ephris on Cornell",
    }
    out_path = os.path.join(OUT_DIR, "e0_cornell_smoke.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
