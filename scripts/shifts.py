"""Structure-shift operators for E3 (all deterministic given seed)."""
import numpy as np
import torch
from torch_geometric.utils import add_self_loops, coalesce, remove_self_loops, to_undirected


def homophily(edge_index, y):
    ei, _ = remove_self_loops(edge_index)
    return float((y[ei[0]] == y[ei[1]]).float().mean())


def _edge_set(ei):
    return {(int(u), int(v)) for u, v in zip(ei[0].tolist(), ei[1].tolist())}


def rewire_to_homophily(edge_index, y, target_h, seed, max_steps=60000):
    """Degree-preserving double-edge swaps that move edge homophily toward target_h."""
    rng = np.random.default_rng(seed)
    ei, _ = remove_self_loops(edge_index)
    ei = to_undirected(coalesce(ei))
    edges = list({(min(int(u), int(v)), max(int(u), int(v)))
                  for u, v in zip(ei[0].tolist(), ei[1].tolist())})
    n_edges = len(edges)
    if n_edges < 2:
        return edge_index
    y_np = y.numpy()
    same = sum(1 for u, v in edges if y_np[u] == y_np[v])
    cur_h = same / n_edges
    eset = set(edges)
    target_h = float(np.clip(target_h, 0.0, 1.0))
    if abs(cur_h - target_h) < 0.01:
        return _finalize(edges, ei, y)
    for _ in range(max_steps):
        if abs(cur_h - target_h) <= 0.01:
            break
        i, j = rng.integers(n_edges, size=2)
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        new1 = (min(a, c), max(a, c))
        new2 = (min(b, d), max(b, d))
        if new1 in eset or new2 in eset:
            continue
        old_same = int(y_np[a] == y_np[b]) + int(y_np[c] == y_np[d])
        new_same = int(y_np[a] == y_np[c]) + int(y_np[b] == y_np[d])
        new_h = (same - old_same + new_same) / n_edges
        if abs(new_h - target_h) < abs(cur_h - target_h):
            eset.discard((a, b))
            eset.discard((c, d))
            eset.add(new1)
            eset.add(new2)
            edges[i], edges[j] = new1, new2
            same = same - old_same + new_same
            cur_h = new_h
    return _finalize(edges, ei, y)


def _finalize(edges, ei_ref, y):
    if not edges:
        return ei_ref
    arr = np.array(list(edges), dtype=np.int64)
    ei = torch.tensor(np.concatenate([arr[:, 0], arr[:, 1]]), dtype=torch.long).view(2, -1)
    ei = to_undirected(coalesce(ei), num_nodes=int(y.numel()))
    ei, _ = add_self_loops(ei, num_nodes=int(y.numel()))
    return ei


def add_feature_noise(x, snr_db, seed):
    rng = np.random.default_rng(seed)
    power = float((x.float() ** 2).mean().item())
    sigma = float(np.sqrt(power / (10.0 ** (snr_db / 10.0))))
    noise = torch.tensor(rng.normal(0.0, sigma, size=tuple(x.shape)), dtype=torch.float32)
    return x.float() + noise


def query_prior_indices(qry, y, num_classes, rho=0.5, seed=42):
    """Subsample query nodes with a long-tail class prior (rank by query class size)."""
    rng = np.random.default_rng(seed)
    counts = np.array([int((y[qry] == c).sum()) for c in range(num_classes)])
    order = np.argsort(-counts)
    weights = np.zeros(num_classes)
    for rank, c in enumerate(order):
        weights[c] = rho ** rank
    weights = weights / weights.sum()
    total = int(len(qry))
    alloc = np.floor(weights * total).astype(int)
    alloc = np.maximum(alloc, 1)
    alloc = np.minimum(alloc, counts)
    selected = []
    y_q = y[qry].numpy()
    for c in range(num_classes):
        idx = qry[y_q == c].numpy()
        if alloc[c] >= len(idx):
            selected.append(idx)
        else:
            selected.append(rng.choice(idx, size=int(alloc[c]), replace=False))
    sel = np.sort(np.concatenate(selected))
    return torch.tensor(sel, dtype=torch.long)


def imbalanced_context_indices(y, num_classes, total_context, ratio=20, seed=42, pool=None):
    """Re-allocate a fixed context budget with a long-tail class ratio (head:tail = ratio:1).

    If pool is given, candidates are restricted to that node set (the original
    context nodes) so the query set is never leaked into the context.
    Total allocated count is preserved by redistributing clipped excess.
    """
    rng = np.random.default_rng(seed)
    if pool is None:
        pool = torch.arange(y.numel())
    y_pool = y[pool]
    counts = np.array([int((y_pool == c).sum()) for c in range(num_classes)])
    order = np.argsort(-counts)
    weights = np.zeros(num_classes)
    for rank, c in enumerate(order):
        weights[c] = ratio ** (-rank / max(1, num_classes - 1))
    alloc = np.zeros(num_classes, dtype=int)
    for c in range(num_classes):
        if counts[c] > 0:
            alloc[c] = 1
    total_context = min(int(total_context), int(counts.sum()))
    remaining = max(0, total_context - int(alloc.sum()))
    avail = counts - alloc
    while remaining > 0:
        active = avail > 0
        if not active.any():
            break
        ww = weights * active
        ww = ww / ww.sum()
        add = np.floor(ww * remaining).astype(int)
        if add.sum() == 0:
            frac = ww * remaining - add
            j = int(np.argmax(np.where(active, frac, -1.0)))
            add[j] = 1
        add = np.minimum(add, avail)
        alloc += add
        avail -= add
        remaining = total_context - int(alloc.sum())
    selected = []
    for c in range(num_classes):
        idx = pool[y_pool == c].numpy()
        if idx.size == 0:
            continue
        perm = rng.permutation(idx)
        selected.append(perm[:int(alloc[c])])
    sel = np.sort(np.concatenate(selected))
    return torch.tensor(sel, dtype=torch.long)


def degree_strata(qry, edge_index, n, stratum="top", frac=0.25):
    ei, _ = remove_self_loops(edge_index)
    deg = torch.bincount(ei[0], minlength=n).float()
    d_q = deg[qry]
    k = max(1, int(len(qry) * frac))
    order = torch.argsort(d_q, descending=(stratum == "top"))
    return qry[order[:k]].sort().values


def kshot_context(y, num_classes, k, seed):
    gen = torch.Generator().manual_seed(seed)
    ctx, val = [], []
    for c in range(num_classes):
        idx = torch.where(y == c)[0]
        idx = idx[torch.randperm(len(idx), generator=gen)]
        n = len(idx)
        n_ctx = min(k, max(1, n - 1))
        c_idx = idx[:n_ctx]
        n_val = max(1, n_ctx // 4) if n_ctx >= 4 else 0
        ctx.append(c_idx)
        val.append(c_idx[n_ctx - n_val:] if n_val > 0 else torch.empty(0, dtype=torch.long))
    ctx = torch.cat(ctx).sort().values
    val = torch.cat(val) if any(v.numel() > 0 for v in val) else ctx[:1]
    if val.numel() == 0:
        val = ctx[:1]
    return ctx, val
