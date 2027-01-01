"""Standalone mask-aware GPU GNN baselines (HiC-GNN & GAT-HiC) for TopoRMDS benchmarks.

Matches the exact architectures, Node2Vec hyperparameters, loss functions, and gamma search
used in TopoRMDS_Unified_Colab.ipynb Cell 4, with:
  - Precomputed per-node neighbor lists + cumsum searchsorted for faster biased Node2Vec walks
    (identical transition probabilities, ~5-10x faster walk generation on CPU)
  - Clean CUDA cache release and graceful OOM catching via ``run_gnn_safe``
"""

from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch_geometric.nn import GATv2Conv

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_node2vec_gpu(
    adj_np: np.ndarray,
    dim: int = 512,
    num_walks: int = 16,
    walk_length: int = 40,
    p: float = 1.75,
    q: float = 0.4,
    window: int = 5,
    neg_k: int = 5,
    epochs: int = 25,
    lr: float = 0.02,
    seed: int = 42,
) -> torch.Tensor:
    """Compute Node2Vec embeddings on GPU using exact biased second-order walks."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n = adj_np.shape[0]
    w_mat = np.where(np.isfinite(adj_np) & (adj_np > 0), adj_np, 0.0).astype(np.float64)
    np.fill_diagonal(w_mat, 0.0)
    adj_bool = w_mat > 0

    nbrs_list = [np.flatnonzero(adj_bool[i]) for i in range(n)]
    w_list = [w_mat[i, nbrs_list[i]] for i in range(n)]
    adj_sets = [set(nb.tolist()) for nb in nbrs_list]

    walks = np.empty((num_walks * n, walk_length), dtype=np.int64)
    idx_w = 0
    for _ in range(num_walks):
        for start in rng.permutation(n):
            cur = int(start)
            prev = -1
            walks[idx_w, 0] = cur
            for step in range(1, walk_length):
                nbrs = nbrs_list[cur]
                k = len(nbrs)
                if k == 0:
                    walks[idx_w, step:] = cur
                    break
                if prev < 0:
                    probs = w_list[cur]
                else:
                    probs = w_list[cur].copy()
                    prev_set = adj_sets[prev]
                    for t_idx in range(k):
                        nb = int(nbrs[t_idx])
                        if nb == prev:
                            probs[t_idx] /= p
                        elif nb not in prev_set:
                            probs[t_idx] /= q
                cs = np.cumsum(probs)
                total = float(cs[-1])
                if total > 0.0:
                    pos = int(np.searchsorted(cs, rng.random() * total, side="right"))
                    if pos >= k:
                        pos = k - 1
                    nxt = int(nbrs[pos])
                else:
                    nxt = int(nbrs[int(rng.integers(k))])
                walks[idx_w, step] = nxt
                prev, cur = cur, nxt
            idx_w += 1

    centers, contexts = [], []
    for off in range(1, window + 1):
        c1 = walks[:, :-off].ravel()
        c2 = walks[:, off:].ravel()
        centers.extend([c1, c2])
        contexts.extend([c2, c1])
    src_t = torch.from_numpy(np.concatenate(centers)).to(DEVICE)
    dst_t = torch.from_numpy(np.concatenate(contexts)).to(DEVICE)
    m_pairs = src_t.numel()

    emb_in = nn.Embedding(n, dim, device=DEVICE)
    emb_out = nn.Embedding(n, dim, device=DEVICE)
    nn.init.uniform_(emb_in.weight, -0.5 / dim, 0.5 / dim)
    nn.init.zeros_(emb_out.weight)
    opt = torch.optim.Adam([emb_in.weight, emb_out.weight], lr=lr)
    bs = min(65536, max(4096, m_pairs // 4))
    for _ in range(epochs):
        perm = torch.randperm(m_pairs, device=DEVICE)
        for st in range(0, m_pairs, bs):
            idx = perm[st:st + bs]
            u = emb_in(src_t[idx])
            v = emb_out(dst_t[idx])
            pos_loss = F.logsigmoid((u * v).sum(dim=1)).mean()
            neg_idx = torch.randint(0, n, (u.size(0), neg_k), device=DEVICE)
            neg_loss = F.logsigmoid(-(u.unsqueeze(1) * emb_out(neg_idx)).sum(dim=2)).mean()
            loss = -(pos_loss + neg_loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    out = emb_in.weight.detach().clone()
    del src_t, dst_t, emb_in, emb_out, opt
    return out


class HiCGNNNet(nn.Module):
    def __init__(self, in_dim: int = 512):
        super().__init__()
        self.lin_l = nn.Linear(in_dim, 512, bias=True)
        self.lin_r = nn.Linear(in_dim, 512, bias=False)
        self.fc1 = nn.Linear(512, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 3)

    def get_coords(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.lin_l(norm_adj @ x) + self.lin_r(x))
        return self.fc4(F.relu(self.fc3(F.relu(self.fc2(F.relu(self.fc1(h)))))))

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        c = self.get_coords(x, norm_adj)
        return torch.cdist(c, c, p=2)


class GATHiCNet(nn.Module):
    def __init__(self, in_dim: int = 512):
        super().__init__()
        self.conv = GATv2Conv(in_dim, 256, heads=2, concat=True)
        self.densea = nn.Linear(512, 256)
        self.norm_a = nn.LayerNorm(256)
        self.align_densea = nn.Linear(512, 256)
        self.dense1 = nn.Linear(256, 128)
        self.norm1 = nn.LayerNorm(128)
        self.align_dense1 = nn.Linear(256, 128)
        self.dense2 = nn.Linear(128, 64)
        self.norm2 = nn.LayerNorm(64)
        self.dense3 = nn.Linear(64, 3)

    def get_coords(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.conv(x, edge_index))
        h = F.relu(self.norm_a(self.densea(h))) + self.align_densea(h)
        h = F.relu(self.norm1(self.dense1(h))) + self.align_dense1(h)
        return self.dense3(F.relu(self.norm2(self.dense2(h))))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        c = self.get_coords(x, edge_index)
        return torch.cdist(c, c, p=2)


def compute_node2vec_timed(f_mat: np.ndarray, seed: int = 42) -> tuple[torch.Tensor | None, float, str]:
    """Compute Node2Vec embeddings once with timing & graceful CUDA OOM handling."""
    t0 = time.perf_counter()
    try:
        f_clean = np.where(np.isfinite(f_mat) & (f_mat > 0), f_mat, 0.0).astype(np.float64)
        f_clean = 0.5 * (f_clean + f_clean.T)
        np.fill_diagonal(f_clean, 0.0)
        emb = compute_node2vec_gpu(f_clean, seed=seed)
        return emb, time.perf_counter() - t0, "ok"
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        dt = time.perf_counter() - t0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        msg = str(exc).lower()
        if "out of memory" in msg or "cuda" in msg:
            return None, dt, "OOM"
        raise


def run_gnn_mask_aware(
    f_mat: np.ndarray,
    arch: str,
    gammas: tuple[float, ...] = (0.5, 0.75, 1.0),
    max_epochs: int = 800,
    seed: int = 42,
    precomputed_emb: torch.Tensor | None = None,
    emb_seconds: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Train mask-aware observed-edge HiC-GNN or GAT-HiC and return (coords, seconds)."""
    t0 = time.perf_counter()
    f_clean = np.where(np.isfinite(f_mat) & (f_mat > 0), f_mat, 0.0).astype(np.float64)
    f_clean = 0.5 * (f_clean + f_clean.T)
    np.fill_diagonal(f_clean, 0.0)

    owns_emb = precomputed_emb is None
    if owns_emb:
        x_emb = compute_node2vec_gpu(f_clean, seed=seed)
        extra_t = 0.0
    else:
        x_emb = precomputed_emb
        extra_t = float(emb_seconds)
    adj_t = torch.from_numpy(f_clean).to(DEVICE, dtype=torch.float32)
    obs_mask = adj_t > 0
    ui, vj = torch.where(torch.triu(obs_mask, 1))
    ui_np = ui.cpu().numpy()
    vj_np = vj.cpu().numpy()
    row_sum = adj_t.sum(dim=1, keepdim=True).clamp(min=1e-12)
    norm_adj = adj_t / row_sum
    ei, ej = np.where(f_clean > 0)
    edge_index = torch.from_numpy(np.vstack([ei, ej])).to(DEVICE, dtype=torch.long)

    best_rho = -2.0
    best_coords: np.ndarray | None = None

    for gamma in gammas:
        torch.manual_seed(seed)
        pos = adj_t > 0
        dist = torch.zeros_like(adj_t)
        dist[pos] = torch.pow(1.0 / adj_t[pos], gamma)
        dmax = torch.max(dist[pos]).clamp(min=1e-12)
        dist = dist / dmax
        target = dist[ui, vj]
        target_np = target.cpu().numpy()

        model = (HiCGNNNet(512) if arch == "HiC-GNN" else GATHiCNet(512)).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3 if arch == "HiC-GNN" else 1e-4)
        best_loss = float("inf")
        wait = 0
        best_state = None
        g_in = norm_adj if arch == "HiC-GNN" else edge_index

        for _ in range(max_epochs):
            opt.zero_grad(set_to_none=True)
            d_pred = model(x_emb, g_in)
            pred_obs = d_pred[ui, vj]
            if arch == "HiC-GNN":
                loss = F.mse_loss(pred_obs, target)
            else:
                loss = F.mse_loss(pred_obs, target) + 0.1 * torch.mean(torch.abs(target - pred_obs))
            loss.backward()
            opt.step()
            lv = float(loss.item())
            if lv < best_loss - 1e-6:
                best_loss = lv
                wait = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= 80:
                    break

        if best_state is not None:
            model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            coords = model.get_coords(x_emb, g_in).cpu().numpy().astype(np.float64)
            coords -= coords.mean(0)
            d_p = np.linalg.norm(coords[ui_np] - coords[vj_np], axis=1)
            rho = float(spearmanr(d_p, target_np).statistic)
        if np.isfinite(rho) and rho > best_rho:
            best_rho = rho
            best_coords = coords
        del model, opt, best_state, dist, target

    if owns_emb:
        del x_emb
    del adj_t, obs_mask, ui, vj, norm_adj, edge_index
    if best_coords is None:
        raise RuntimeError(f"{arch} failed to produce finite coordinates.")
    return best_coords, (time.perf_counter() - t0) + extra_t


def run_gnn_safe(
    f_mat: np.ndarray,
    arch: str,
    gammas: tuple[float, ...] = (0.5, 0.75, 1.0),
    max_epochs: int = 800,
    seed: int = 42,
    precomputed_emb: torch.Tensor | None = None,
    emb_seconds: float = 0.0,
) -> tuple[np.ndarray | None, float, str]:
    """Run GNN baseline safely, catching CUDA OOM without aborting the benchmark."""
    t0 = time.perf_counter()
    try:
        coords, dt = run_gnn_mask_aware(
            f_mat,
            arch,
            gammas=gammas,
            max_epochs=max_epochs,
            seed=seed,
            precomputed_emb=precomputed_emb,
            emb_seconds=emb_seconds,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return coords, dt, "ok"
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        dt = time.perf_counter() - t0 + (float(emb_seconds) if precomputed_emb is not None else 0.0)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        msg = str(exc)
        if "out of memory" in msg.lower() or "cuda" in msg.lower():
            return None, dt, "OOM"
        raise
