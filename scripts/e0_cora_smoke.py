"""E0 smoke test: run Ephris on Cora with a seeded 50/50 context/query split."""
import json
import os
import time
import warnings

import numpy as np
import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import add_self_loops, to_undirected

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def main():
    t0 = time.time()
    dataset = Planetoid(root=DATA_DIR, name="Cora")
    data = dataset[0]
    y = data.y.view(-1).long()
    num_classes = int(y.max()) + 1
    gen = torch.Generator().manual_seed(42)
    context, query = [], []
    for c in range(num_classes):
        idx = (y == c).nonzero(as_tuple=True)[0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        half = max(1, len(idx) // 2)
        context.append(idx[:half])
        query.append(idx[half:])
    context = torch.cat(context)
    query = torch.cat(query)
    edge_index = to_undirected(data.edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=data.num_nodes)

    from ephris import EphrisClassifier

    model = EphrisClassifier(random_state=42, device="cpu")
    t1 = time.time()
    prob = model.predict_proba(
        data.x, edge_index,
        context_indices=context, context_labels=y[context],
    )
    t2 = time.time()
    pred = prob[query].argmax(dim=1)
    acc = float((pred == y[query]).float().mean().item())
    result = {
        "dataset": "Cora",
        "nodes": int(data.num_nodes),
        "edges": int(edge_index.size(1)),
        "features": int(data.num_features),
        "classes": num_classes,
        "context_size": int(context.numel()),
        "query_size": int(query.numel()),
        "accuracy": acc,
        "load_seconds": round(t1 - t0, 2),
        "predict_seconds": round(t2 - t1, 2),
        "device": "cpu",
        "seed": 42,
    }
    out_path = os.path.join(OUT_DIR, "e0_cora_smoke.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
