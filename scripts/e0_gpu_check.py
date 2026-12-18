"""E0 GPU check: run Ephris on Cornell and Cora with CUDA, compare with CPU numbers."""
import json
import os
import time
import warnings

import torch
from torch_geometric.datasets import Planetoid, WebKB
from torch_geometric.utils import add_self_loops, to_undirected

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def run(name, dataset, device):
    d = dataset[0]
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

    t0 = time.time()
    model = EphrisClassifier(random_state=42, device=device)
    prob = model.predict_proba(d.x, edge_index, context_indices=ctx, context_labels=y[ctx])
    dt = time.time() - t0
    pred = prob[qry].argmax(dim=1)
    acc = float((pred == y[qry]).float().mean().item())
    return {
        "dataset": name,
        "device": device,
        "nodes": int(d.num_nodes),
        "features": int(d.num_features),
        "classes": num_classes,
        "accuracy": acc,
        "seconds": round(dt, 2),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
    }


def main():
    device = "cuda:0"
    print("cuda available:", torch.cuda.is_available(), flush=True)
    results = []
    for name, loader in [
        ("WebKB-Cornell", lambda: WebKB(root=DATA_DIR, name="Cornell")),
        ("Planetoid-Cora", lambda: Planetoid(root=DATA_DIR, name="Cora")),
    ]:
        try:
            res = run(name, loader(), device)
            print(json.dumps(res, ensure_ascii=False), flush=True)
            results.append(res)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            results.append({"dataset": name, "device": device, "error": f"{type(exc).__name__}: {exc}"})
    with open(os.path.join(OUT_DIR, "e0_gpu_check.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
