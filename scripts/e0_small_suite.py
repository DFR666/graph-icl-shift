"""E0 small-graph suite: Ephris on WebKB (Cornell/Texas/Wisconsin) and Reed98."""
import json
import os
import time
import warnings

import torch
from torch_geometric.datasets import LINKXDataset, WebKB
from torch_geometric.utils import add_self_loops, to_undirected

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def run_one(name, dataset):
    d = dataset[0]
    y = d.y.view(-1).long()
    labeled = (y >= 0).nonzero(as_tuple=True)[0]
    classes, encoded = y[labeled].unique(sorted=True, return_inverse=True)
    y = torch.full_like(y, -1)
    y[labeled] = encoded
    num_classes = int(classes.numel())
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

    t0 = time.time()
    model = EphrisClassifier(random_state=42, device="cpu")
    prob = model.predict_proba(
        d.x, edge_index,
        context_indices=ctx, context_labels=y[ctx],
    )
    dt = time.time() - t0
    pred = prob[qry].argmax(dim=1)
    acc = float((pred == y[qry]).float().mean().item())
    return {
        "dataset": name,
        "nodes": int(d.num_nodes),
        "edges": int(edge_index.size(1)),
        "features": int(d.num_features),
        "classes": num_classes,
        "context_size": int(ctx.numel()),
        "query_size": int(qry.numel()),
        "accuracy": acc,
        "predict_seconds": round(dt, 2),
        "device": "cpu",
        "seed": 42,
    }


def main():
    torch.set_num_threads(8)
    jobs = [
        ("WebKB-Cornell", lambda: WebKB(root=DATA_DIR, name="Cornell")),
        ("WebKB-Texas", lambda: WebKB(root=DATA_DIR, name="Texas")),
        ("WebKB-Wisconsin", lambda: WebKB(root=DATA_DIR, name="Wisconsin")),
        ("LINKX-Reed98", lambda: LINKXDataset(root=DATA_DIR, name="reed98")),
    ]
    results = []
    for name, loader in jobs:
        try:
            t0 = time.time()
            ds = loader()
            res = run_one(name, ds)
            res["total_seconds"] = round(time.time() - t0, 2)
            results.append(res)
            print(json.dumps(res, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name}: {type(exc).__name__}: {exc}")
            results.append({"dataset": name, "error": f"{type(exc).__name__}: {exc}"})
    out_path = os.path.join(OUT_DIR, "e0_small_suite.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print("saved", out_path)


if __name__ == "__main__":
    main()
