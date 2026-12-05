"""Unified TopoRMDS & TopoRMDS+ Solver for 3D Chromatin Reconstruction.

Combines:
  1. Inverse-variance Cauchy-IRLS stress on observed edges (never overwritten by shortest paths)
  2. Sparsity-gated anti-shortcut soft-path prior (engages smoothly at low coverage)
  3. Conservative non-collision repulsion hinge (cKDTree-accelerated for large N)
  4. Topology/TAD-aware & O/E loop-enriched adaptive graph Laplacian
  5. Scalable solver: exact dense solve (N <= 350) / Jacobi-preconditioned Sparse CG (N > 350)
  6. TopoRMDS+: automatic bounded Brent estimation of power-law conversion factor alpha

Strictly leak-free: no solver ever accesses ground-truth coordinates.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import eigh
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree, shortest_path
from scipy.stats import pearsonr, spearmanr


# ---------------------------------------------------------------------------
# Geometry, alignment, filtering, and evaluation
# ---------------------------------------------------------------------------

def center(a: np.ndarray) -> np.ndarray:
    """Double-center a square matrix."""
    return a - a.mean(0, keepdims=True) - a.mean(1, keepdims=True) + a.mean()


def squared_dist(x: np.ndarray) -> np.ndarray:
    """Pairwise squared Euclidean distance matrix for N x 3 coordinates."""
    q = np.sum(x * x, axis=1)
    return np.maximum(q[:, None] + q[None, :] - 2.0 * (x @ x.T), 0.0)


def pairwise_dist(x: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Pairwise Euclidean distance matrix."""
    sq = squared_dist(x)
    return np.sqrt(sq + eps * eps) if eps > 0 else np.sqrt(sq)


def align(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """Procrustes alignment (translation, rotation/reflection, uniform scaling)."""
    a = pred - pred.mean(0)
    b = true - true.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    scale = s.sum() / max(float(np.sum(a * a)), 1e-30)
    return a @ (u @ vt) * scale + true.mean(0)


def observed_edges(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return upper-triangular observed edge indices (i < j)."""
    return np.where(np.triu(f > 0, 1))


def filter_loci(f: np.ndarray, min_degree: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Match ShNeigh/matFilter.m: drop zero/low-degree unmappable bins and keep largest component."""
    n = f.shape[0]
    f_clean = np.where(np.isfinite(f) & (f > 0), f, 0.0)
    f_clean = 0.5 * (f_clean + f_clean.T)
    np.fill_diagonal(f_clean, 0.0)

    deg = np.count_nonzero(f_clean, axis=0)
    selected = np.flatnonzero(deg > min_degree)
    if len(selected) < max(4, n // 3):
        selected = np.flatnonzero(deg > 0)
    if len(selected) < 4:
        return f_clean, np.arange(n)

    sub = f_clean[np.ix_(selected, selected)]
    count, labels = connected_components(sub > 0, directed=False)
    if count > 1:
        keep_label = int(np.argmax(np.bincount(labels)))
        selected = selected[labels == keep_label]
        sub = f_clean[np.ix_(selected, selected)]
    return sub, selected


def filter_dual_enzyme(f1: np.ndarray, f2: np.ndarray, min_degree: int = 2):
    """Intersect valid connected bins of two enzyme contact maps for strict 1-to-1 3D alignment."""
    assert f1.shape == f2.shape
    _, sel1 = filter_loci(f1, min_degree=min_degree)
    _, sel2 = filter_loci(f2, min_degree=min_degree)
    common = np.intersect1d(sel1, sel2)
    if len(common) < 4:
        common = np.intersect1d(
            np.flatnonzero(np.count_nonzero(f1 > 0, axis=0) > 0),
            np.flatnonzero(np.count_nonzero(f2 > 0, axis=0) > 0),
        )
    sub1 = np.where(np.isfinite(f1) & (f1 > 0), f1, 0.0)[np.ix_(common, common)]
    sub2 = np.where(np.isfinite(f2) & (f2 > 0), f2, 0.0)[np.ix_(common, common)]
    sub1 = 0.5 * (sub1 + sub1.T)
    sub2 = 0.5 * (sub2 + sub2.T)
    np.fill_diagonal(sub1, 0.0)
    np.fill_diagonal(sub2, 0.0)

    # Ensure both subgraphs are connected on common bins
    c1, l1 = connected_components(sub1 > 0, directed=False)
    c2, l2 = connected_components(sub2 > 0, directed=False)
    if c1 > 1 or c2 > 1:
        k1 = np.argmax(np.bincount(l1))
        k2 = np.argmax(np.bincount(l2))
        keep = (l1 == k1) & (l2 == k2)
        common = common[keep]
        sub1 = sub1[np.ix_(keep, keep)]
        sub2 = sub2[np.ix_(keep, keep)]
    return sub1, sub2, common


def normalize_observed(f: np.ndarray, alpha: float = 1.0):
    """Extract observed edges and median-normalized inverse-frequency distances."""
    n = f.shape[0]
    i, j = observed_edges(f)
    f_obs = f[i, j].astype(np.float64)
    d_raw = f_obs ** (-alpha)
    med_d = float(np.median(d_raw))
    d_obs = d_raw / max(med_d, 1e-30)
    cov = 2.0 * len(i) / max(n * (n - 1), 1)
    return i, j, f_obs, d_obs, med_d, cov


def evaluate_prediction(x: np.ndarray, truth: np.ndarray, f: np.ndarray, alpha: float = 1.0) -> dict:
    """Compute nRMSD, aligned RMSD, all/unobserved distance SCC against ground-truth coordinates."""
    x_c = x - x.mean(0)
    t_c = truth - truth.mean(0)
    aligned = align(x_c, t_c)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - t_c) ** 2, axis=1))))
    true_radius = float(np.sqrt(np.mean(np.sum(t_c ** 2, axis=1))))
    nrmsd = rmsd / max(true_radius, 1e-30)

    q_pred = squared_dist(x_c)
    q_true = squared_dist(t_c)
    pairs = np.triu_indices(len(x), 1)
    obs_mask = (f > 0)
    unseen = ~obs_mask[pairs]

    def _scc(a, b):
        if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
            return None
        val = float(spearmanr(a, b).statistic)
        return val if np.isfinite(val) else None

    return {
        "aligned_rmsd": rmsd,
        "normalized_rmsd": nrmsd,
        "distance_scc_all": _scc(q_pred[pairs], q_true[pairs]),
        "distance_scc_unobserved": _scc(q_pred[pairs][unseen], q_true[pairs][unseen]),
    }


def evaluate_hic_fit(x: np.ndarray, f: np.ndarray, eval_i: np.ndarray | None = None, eval_j: np.ndarray | None = None) -> float:
    """Compute Spearman correlation between reconstructed spatial distances and 1/F on specified edges."""
    if eval_i is None or eval_j is None:
        eval_i, eval_j = observed_edges(f)
    if len(eval_i) < 3:
        return float("nan")
    d_pred = np.linalg.norm(x[eval_i] - x[eval_j], axis=1)
    d_target = 1.0 / np.maximum(f[eval_i, eval_j], 1e-30)
    val = float(spearmanr(d_pred, d_target).statistic)
    return val if np.isfinite(val) else float("nan")


def evaluate_self_fit(x: np.ndarray, f: np.ndarray) -> dict:
    """Evaluate how faithfully reconstructed 3D distances match the input Hi-C matrix F (result vs. expected)."""
    obs_i, obs_j = observed_edges(f)
    if len(obs_i) < 3:
        return {"self_dscc": float("nan"), "self_pcc_log": float("nan")}
    d_pred = np.linalg.norm(x[obs_i] - x[obs_j], axis=1)
    d_target = 1.0 / np.maximum(f[obs_i, obs_j], 1e-30)
    dscc = float(spearmanr(d_pred, d_target).statistic)
    pos = (d_pred > 1e-12) & (d_target > 1e-12)
    if int(np.sum(pos)) >= 3 and np.ptp(np.log(d_pred[pos])) > 0 and np.ptp(np.log(d_target[pos])) > 0:
        pcc_log = float(pearsonr(np.log(d_pred[pos]), np.log(d_target[pos])).statistic)
    else:
        pcc_log = float("nan")
    return {
        "self_dscc": dscc if np.isfinite(dscc) else float("nan"),
        "self_pcc_log": pcc_log if np.isfinite(pcc_log) else float("nan"),
    }


def holdout_mask(f: np.ndarray, frac: float = 0.10, seed: int = 2026):
    """Create a connectivity-preserving 10% held-out edge split via spanning tree protection."""
    n = f.shape[0]
    i, j = observed_edges(f)
    m = len(i)
    if m < 20:
        return f.copy(), np.array([], dtype=int), np.array([], dtype=int)

    # Protect a spanning tree (preferring strong/backbone edges) so f_train is guaranteed connected
    adj = sp.csr_matrix((np.ones(m, dtype=np.float64), (i, j)), shape=(n, n))
    adj = adj + adj.T
    mst = minimum_spanning_tree(adj).tocoo()
    tree_keys = set(
        int(min(u, v)) * n + int(max(u, v))
        for u, v in zip(mst.row.tolist(), mst.col.tolist())
    )
    edge_keys = i.astype(np.int64) * n + j.astype(np.int64)
    removable = np.flatnonzero(~np.isin(edge_keys, list(tree_keys)))
    if len(removable) == 0:
        return f.copy(), np.array([], dtype=int), np.array([], dtype=int)

    rng = np.random.default_rng(seed)
    n_hold = min(int(round(frac * m)), len(removable))
    chosen = rng.choice(removable, size=n_hold, replace=False)
    hold_i, hold_j = i[chosen], j[chosen]
    f_train = f.copy()
    f_train[hold_i, hold_j] = f_train[hold_j, hold_i] = 0.0
    return f_train, hold_i, hold_j


# ---------------------------------------------------------------------------
# Baseline solvers: ShRec3D, ShNeigh1/2, LorDG
# ---------------------------------------------------------------------------

def build_gaussian_laplacian(n: int, indices: np.ndarray | None = None, sigma: float | None = None):
    """ShNeigh Gaussian adjacency affinity and graph Laplacian."""
    if sigma is None:
        sigma = 0.023 * n
    idx = np.arange(n, dtype=np.float64) if indices is None else indices.astype(np.float64)
    sep = idx[:, None] - idx[None, :]
    affinity = np.exp(-0.5 * (sep / sigma) ** 2)
    np.fill_diagonal(affinity, 0.0)
    lap = np.diag(affinity.sum(axis=1)) - affinity
    return lap, affinity


def shrec3d(f: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Classical ShRec3D: Floyd-Warshall shortest path + classical MDS."""
    n = f.shape[0]
    i, j, f_obs, _, _, _ = normalize_observed(f, alpha=alpha)
    graph = np.zeros((n, n), dtype=np.float64)
    graph[i, j] = graph[j, i] = f_obs ** (-alpha)
    dist = shortest_path(graph, directed=False, method="FW")
    if not np.isfinite(dist).all():
        finite_max = float(np.max(dist[np.isfinite(dist)])) if np.any(np.isfinite(dist)) else 1.0
        dist = np.where(np.isfinite(dist), dist, 2.0 * finite_max)
    gram = -0.5 * center(dist ** 2)
    eigvals, eigvecs = eigh(gram, subset_by_index=(n - 3, n - 1), check_finite=False)
    xyz = eigvecs * np.sqrt(np.maximum(eigvals, 0.0))
    return xyz - xyz.mean(0)


def shneigh(
    f: np.ndarray,
    mode: int = 1,
    custom_laplacian: np.ndarray | None = None,
    filter_low_degree: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Port of ShNeigh (mode 1 or 2), matching fangzhen-li/ShNeigh."""
    n_orig = f.shape[0]
    if filter_low_degree:
        selected = np.flatnonzero(np.count_nonzero(f, axis=0) > 2)
        if len(selected) < max(4, n_orig // 3):
            selected = np.flatnonzero(np.count_nonzero(f, axis=0) > 0)
    else:
        selected = np.arange(n_orig)

    filtered = f[np.ix_(selected, selected)]
    count, labels = connected_components(filtered > 0, directed=False)
    if count > 1:
        selected = selected[labels == np.argmax(np.bincount(labels))]
        filtered = f[np.ix_(selected, selected)]
    n = len(selected)
    if n < 4:
        raise ValueError("Too few connected loci for ShNeigh")

    i, j = observed_edges(filtered)
    observed = filtered[i, j].astype(np.float64)
    sigma = 0.023 * n
    if custom_laplacian is None:
        laplacian, _ = build_gaussian_laplacian(n, indices=selected, sigma=sigma)
    else:
        laplacian = custom_laplacian[np.ix_(selected, selected)]

    norm_l = max(1e-6, float(np.linalg.norm(laplacian)))
    coverage = (np.count_nonzero(filtered) - n) / max(n * (n - 1), 1)
    rho_start = max((1.0 - coverage) * np.sqrt(n), min(3.0, 0.2 * np.sqrt(n)))
    log_freq = np.log(observed)

    def reconstruct(alpha, rho):
        graph = np.zeros_like(filtered, dtype=np.float64)
        graph[i, j] = graph[j, i] = np.exp(-alpha * log_freq)
        distances = shortest_path(graph, directed=False, method="FW")
        if not np.isfinite(distances).all():
            fin_max = float(np.max(distances[np.isfinite(distances)])) if np.any(np.isfinite(distances)) else 1.0
            distances = np.where(np.isfinite(distances), distances, 2.0 * fin_max)
        gram = -0.5 * center(distances ** 2)
        adjusted = gram - (rho * np.linalg.norm(gram) / norm_l) * laplacian
        eigenvalues, vectors = eigh(adjusted, subset_by_index=(n - 3, n - 1), check_finite=False)
        xyz = vectors * np.sqrt(np.maximum(eigenvalues, 0.0))
        return xyz, eigenvalues

    def frequency_error(parameters):
        alpha, rho = parameters
        if not (0 < alpha <= 20 and abs(rho) <= 1e5):
            return np.inf
        xyz, eigenvalues = reconstruct(alpha, rho)
        if not np.any(eigenvalues > 0):
            return np.inf
        distances = np.linalg.norm(xyz[i] - xyz[j], axis=1)
        positive = distances > 0
        if not np.any(positive):
            return np.inf
        log_prediction = -np.log(distances[positive]) / alpha
        prediction = np.exp(log_prediction - log_prediction.max())
        expected = observed[positive]
        prediction *= np.linalg.norm(expected) / max(np.linalg.norm(prediction), 1e-30)
        return float(2.0 * np.abs(prediction - expected).sum())

    parameters = np.array([1.0, rho_start], dtype=np.float64)
    solver = {"selected_loci": selected.tolist(), "sigma": sigma}
    if mode == 2:
        fitted = minimize(
            frequency_error,
            parameters,
            method="Nelder-Mead",
            options={"maxfev": 600, "maxiter": 300, "xatol": 1e-4, "fatol": 1e-4},
        )
        parameters = fitted.x
        solver.update(
            optimizer_converged=bool(fitted.success),
            evaluations=int(fitted.nfev),
            frequency_l1=float(fitted.fun),
        )

    xyz, eigenvalues = reconstruct(*parameters)
    xyz = xyz - xyz.mean(0)
    solver.update(
        alpha=float(parameters[0]),
        rho=float(parameters[1]),
        positive_eigenvalues=int(np.count_nonzero(eigenvalues > 0)),
    )
    return xyz, selected, solver


def lordg_gd(f: np.ndarray, alpha: float = 1.0, max_iter: int = 200) -> np.ndarray:
    """Lorentzian objective 3D coordinate optimization baseline (Trieu & Cheng, 2017)."""
    n = f.shape[0]
    i, j, _, d_obs, _, _ = normalize_observed(f, alpha=alpha)
    x0 = shrec3d(f, alpha=alpha)
    pred = np.linalg.norm(x0[i] - x0[j], axis=1)
    med_p = float(np.median(pred[pred > 1e-12])) if np.any(pred > 1e-12) else 1.0
    x0 = x0 / max(med_p, 1e-12)
    c_val = float(np.median(d_obs)) * 0.5
    c2 = max(c_val * c_val, 1e-4)
    m = len(i)

    def obj_and_grad(v):
        x = v.reshape(n, 3)
        diff = x[i] - x[j]
        dist = np.sqrt(np.sum(diff * diff, axis=1) + 1e-8)
        res = dist - d_obs
        denom = c2 + res * res
        # Maximize sum c^2 / (c^2 + res^2) <=> minimize sum 1 - c^2 / (c^2 + res^2)
        val = float(np.mean(1.0 - c2 / denom))
        dval_ddist = (2.0 * c2 * res / (denom * denom)) / m
        g_e = (dval_ddist / dist)[:, None] * diff
        grad = np.zeros_like(x)
        np.add.at(grad, i, g_e)
        np.add.at(grad, j, -g_e)
        return val, grad.ravel()

    res = minimize(obj_and_grad, x0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    x_opt = res.x.reshape(n, 3)
    return x_opt - x_opt.mean(0)


# ---------------------------------------------------------------------------
# TopoRMDS Internal Components (Scalable Dense / Sparse-CG + cKDTree)
# ---------------------------------------------------------------------------

def build_topo_laplacian_sparse(f: np.ndarray, sigma: float | None = None):
    """Topology/TAD-aware & loop-enriched adaptive graph Laplacian (CSR sparse + normalized)."""
    n = f.shape[0]
    if sigma is None:
        sigma = 0.023 * n

    pos = f[f > 0]
    med_f = float(np.median(pos)) if len(pos) > 0 else 1.0
    p = np.log1p(f / max(med_f, 1e-12))
    row_max = np.maximum(p.max(axis=1), 1.0)
    np.fill_diagonal(p, row_max)
    norms = np.linalg.norm(p, axis=1, keepdims=True)
    p_norm = p / np.maximum(norms, 1e-12)

    # Local banded cosine similarity & Gaussian affinity (|i-j| <= band)
    band = min(n - 1, max(6, int(np.ceil(3.5 * sigma))))
    rows_l, cols_l, vals_l = [], [], []
    idx = np.arange(n)
    for offset in range(1, band + 1):
        u = idx[:-offset]
        v = idx[offset:]
        g_w = np.exp(-0.5 * (offset / sigma) ** 2)
        sim_uv = np.clip(np.sum(p_norm[u] * p_norm[v], axis=1), 0.0, 1.0)
        w_uv = g_w * (0.15 + 0.85 * (sim_uv ** 2))
        rows_l.extend([u, v])
        cols_l.extend([v, u])
        vals_l.extend([w_uv, w_uv])

    # O/E chromatin loop detection (verified with 3x3 smoothed ratio)
    pad = np.pad(f, 1, mode="edge")
    f_smooth = (
        pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
        + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
        + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
    ) / 9.0

    exp_by_sep = np.full(n, med_f, dtype=np.float64)
    for g in range(1, n):
        diag_vals = np.diagonal(f, offset=g)
        nz = diag_vals[diag_vals > 0]
        if len(nz) >= 3:
            exp_by_sep[g] = float(np.median(nz))
        elif g > 1:
            exp_by_sep[g] = exp_by_sep[g - 1]

    ui, vj = observed_edges(f)
    seps = vj - ui
    long_mask = seps >= 4
    if np.any(long_mask):
        lu, lv = ui[long_mask], vj[long_mask]
        lsep = seps[long_mask]
        exp_val = np.maximum(exp_by_sep[lsep], 1e-12)
        ratio = f[lu, lv] / exp_val
        ratio_sm = f_smooth[lu, lv] / exp_val
        sim_l = np.clip(np.sum(p_norm[lu] * p_norm[lv], axis=1), 0.0, 1.0)
        l_keep = (ratio > 2.5) & (ratio_sm > 1.8) & (sim_l > 0.5)
        if np.any(l_keep):
            w_loop = 0.35 * np.minimum(1.0, np.log(ratio[l_keep]) / 2.0) * sim_l[l_keep]
            rows_l.extend([lu[l_keep], lv[l_keep]])
            cols_l.extend([lv[l_keep], lu[l_keep]])
            vals_l.extend([w_loop, w_loop])

    if rows_l:
        r_all = np.concatenate(rows_l)
        c_all = np.concatenate(cols_l)
        v_all = np.concatenate(vals_l)
        m_sp = sp.csr_matrix((v_all, (r_all, c_all)), shape=(n, n))
        # Combine duplicate (band + loop) entries cleanly
        m_sp.sum_duplicates()
    else:
        m_sp = sp.csr_matrix((n, n), dtype=np.float64)

    deg_m = np.asarray(m_sp.sum(axis=1)).ravel()
    l_sp = sp.diags(deg_m) - m_sp
    tr_l = float(deg_m.sum())
    l_norm_sp = l_sp / max(tr_l, 1e-12)
    return l_sp, l_norm_sp


def _init_classical_mds(f: np.ndarray, i: np.ndarray, j: np.ndarray, alpha: float) -> np.ndarray:
    """Standard Torgerson Classical MDS initialization normalized to median observed distance."""
    xyz = shrec3d(f, alpha=alpha)
    pred = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    med_p = float(np.median(pred[pred > 1e-12])) if np.any(pred > 1e-12) else 1.0
    return xyz / max(med_p, 1e-12)


def _guttman_step_unified(
    x: np.ndarray,
    u_idx: np.ndarray,
    v_idx: np.ndarray,
    w_edge: np.ndarray,
    d_edge: np.ndarray,
    rho_lap_sp: sp.csr_matrix,
    use_cg: bool,
    eps: float = 1e-8,
) -> np.ndarray:
    """Exact Guttman update via dense solve (N <= 350) or Jacobi-preconditioned Sparse CG (N > 350)."""
    n = x.shape[0]
    diff = x[u_idx] - x[v_idx]
    dist = np.sqrt(np.sum(diff * diff, axis=1))
    inv_d = np.where(dist > 1e-10, 1.0 / np.maximum(dist, 1e-10), 0.0)
    b_val = w_edge * d_edge * inv_d  # positive off-diag coefficient for B = diag(b_sum) - B_off

    # Sparse/dense V and B_off share identical sparsity pattern (u_idx, v_idx)
    if not use_cg:
        w_mat = np.zeros((n, n), dtype=np.float64)
        b_mat = np.zeros((n, n), dtype=np.float64)
        w_mat[u_idx, v_idx] = w_mat[v_idx, u_idx] = w_edge
        b_mat[u_idx, v_idx] = b_mat[v_idx, u_idx] = -b_val
        v_mat = np.diag(w_mat.sum(axis=1)) - w_mat
        np.fill_diagonal(b_mat, -b_mat.sum(axis=1))
        lhs = v_mat + rho_lap_sp.toarray()
        lhs[np.diag_indices(n)] += eps
        rhs = b_mat @ x
        x_new = np.linalg.solve(lhs, rhs)
        return x_new - x_new.mean(0)

    # Sparse CG path for large N
    deg_w = np.zeros(n, dtype=np.float64)
    np.add.at(deg_w, u_idx, w_edge)
    np.add.at(deg_w, v_idx, w_edge)

    deg_b = np.zeros(n, dtype=np.float64)
    np.add.at(deg_b, u_idx, b_val)
    np.add.at(deg_b, v_idx, b_val)

    r_all = np.concatenate([u_idx, v_idx])
    c_all = np.concatenate([v_idx, u_idx])
    w_all = np.concatenate([-w_edge, -w_edge])
    b_all = np.concatenate([-b_val, -b_val])

    v_sp = sp.diags(deg_w) + sp.csr_matrix((w_all, (r_all, c_all)), shape=(n, n))
    b_sp = sp.diags(deg_b) + sp.csr_matrix((b_all, (r_all, c_all)), shape=(n, n))
    lhs_sp = (v_sp + rho_lap_sp + sp.eye(n, format="csr") * eps).tocsr()
    rhs = b_sp @ x

    diag_lhs = np.maximum(lhs_sp.diagonal(), 1e-12)
    m_pre = spla.LinearOperator((n, n), matvec=lambda vec: vec / diag_lhs)

    x_new = np.empty_like(x)
    for col in range(3):
        sol, _ = spla.cg(lhs_sp, rhs[:, col], x0=x[:, col], M=m_pre, rtol=1e-5, maxiter=120)
        x_new[:, col] = sol
    return x_new - x_new.mean(0)


def _compute_soft_path_prior(
    n: int,
    i_obs: np.ndarray,
    j_obs: np.ndarray,
    d_obs: np.ndarray,
    cov: float,
    r_med: float,
    gamma_scale: float = 1.0,
):
    """Sparsity-gated anti-shortcut soft shortest path prior for unobserved pairs."""
    # Smooth coverage gate: minimal (0.015) at high coverage, ramps up smoothly when cov < 0.35
    if cov >= 0.35:
        gamma_base = 0.015 if r_med >= 0.012 else 0.0
    else:
        gamma_base = 0.015 + 0.35 * (((0.35 - cov) / 0.35) ** 2)
    gamma_eff = gamma_base * gamma_scale
    if gamma_eff <= 1e-9 or cov >= 0.99:
        return None, None, None

    if n <= 300:
        d_full = np.full((n, n), np.inf, dtype=np.float64)
        d_full[i_obs, j_obs] = d_full[j_obs, i_obs] = d_obs
        np.fill_diagonal(d_full, 0.0)
        idx = np.arange(n)
        d_ik = d_full[:, None, :]
        d_kj = d_full[None, :, :]
        valid_tri = np.isfinite(d_ik) & np.isfinite(d_kj)
        valid_tri[idx, :, idx] = False
        valid_tri[:, idx, idx] = False
        valid_tri[idx, idx, :] = False

        d_prop = d_full.copy()
        for u, v, d_uv in zip(i_obs, j_obs, d_obs):
            mask_k = valid_tri[u, v]
            if int(mask_k.sum()) >= 2:
                du = d_full[u, mask_k]
                dv = d_full[v, mask_k]
                u25 = float(np.quantile(du + dv, 0.25))
                l75 = float(np.quantile(np.abs(du - dv), 0.75))
                if d_uv < 0.75 * l75:
                    d_prop[u, v] = d_prop[v, u] = 0.5 * d_uv + 0.5 * l75
                elif d_uv > 1.25 * u25:
                    d_prop[u, v] = d_prop[v, u] = 0.5 * d_uv + 0.5 * u25

        graph_prop = np.where(np.isfinite(d_prop), d_prop, 0.0)
        d_fw = shortest_path(graph_prop, directed=False, method="FW")
        obs_adj = np.zeros((n, n), dtype=np.float64)
        obs_adj[i_obs, j_obs] = obs_adj[j_obs, i_obs] = 1.0
        hops = shortest_path(obs_adj, directed=False, unweighted=True)

        path_sums = d_fw[:, None, :] + d_fw[None, :, :]
        self_mask = np.zeros((n, n, n), dtype=bool)
        self_mask[idx, :, idx] = True
        self_mask[:, idx, idx] = True
        path_sums = np.where(self_mask, np.inf, path_sums)
        m_ij = np.min(path_sums, axis=2)
        tau_sp = max(0.15, 0.25 * float(np.median(d_obs)))
        logits = np.where(np.isfinite(path_sums), -(path_sums - m_ij[:, :, None]) / tau_sp, -1e9)
        weights = np.where(self_mask, 0.0, np.exp(np.clip(logits, -50.0, 0.0)))
        d_soft = np.sum(weights * np.where(self_mask, 0.0, path_sums), axis=2) / np.maximum(weights.sum(axis=2), 1e-30)
        np.fill_diagonal(d_soft, 0.0)

        obs_mask = np.zeros((n, n), dtype=bool)
        obs_mask[i_obs, j_obs] = obs_mask[j_obs, i_obs] = True
        np.fill_diagonal(obs_mask, True)
        miss_i, miss_j = np.where(np.triu(~obs_mask, 1))
        if len(miss_i) == 0:
            return None, None, None
        h_miss = np.maximum(hops[miss_i, miss_j], 2.0)
        d_miss = d_soft[miss_i, miss_j]
        if not np.all(np.isfinite(d_miss)):
            fin_max = float(np.max(d_fw[np.isfinite(d_fw)])) if np.any(np.isfinite(d_fw)) else 2.0
            d_miss = np.where(np.isfinite(d_miss), d_miss, fin_max)
            h_miss = np.where(np.isfinite(h_miss), h_miss, 5.0)
    else:
        # Memory-safe vectorized sparse shortest path via landmark anchors for N > 300
        r_all = np.concatenate([i_obs, j_obs])
        c_all = np.concatenate([j_obs, i_obs])
        d_all = np.concatenate([d_obs, d_obs])
        g_sp = sp.csr_matrix((d_all, (r_all, c_all)), shape=(n, n))
        n_land = min(40, n)
        landmarks = np.linspace(0, n - 1, n_land, dtype=int)
        d_land = shortest_path(g_sp, directed=False, indices=landmarks)

        # Vectorized extraction of finite unobserved landmark-to-node pairs
        u_grid = np.broadcast_to(landmarks[:, None], (n_land, n))
        v_grid = np.broadcast_to(np.arange(n)[None, :], (n_land, n))
        fin_mask = np.isfinite(d_land) & (u_grid != v_grid)
        u_raw = u_grid[fin_mask]
        v_raw = v_grid[fin_mask]
        d_raw = d_land[fin_mask]

        a_arr = np.minimum(u_raw, v_raw)
        b_arr = np.maximum(u_raw, v_raw)
        pair_keys = a_arr.astype(np.int64) * n + b_arr.astype(np.int64)
        obs_keys = np.sort(i_obs.astype(np.int64) * n + j_obs.astype(np.int64))
        is_unobs = ~np.isin(pair_keys, obs_keys, assume_unique=False)
        if not np.any(is_unobs):
            return None, None, None
        pair_keys = pair_keys[is_unobs]
        d_raw = d_raw[is_unobs]
        order = np.argsort(d_raw)
        pair_keys = pair_keys[order]
        d_raw = d_raw[order]
        uniq_keys, first_idx = np.unique(pair_keys, return_index=True)
        miss_i = (uniq_keys // n).astype(int)
        miss_j = (uniq_keys % n).astype(int)
        d_miss = d_raw[first_idx]
        h_miss = np.full(len(miss_i), 2.5, dtype=np.float64)

    avg_inv_var = float(np.mean(1.0 / (d_obs ** 2 + 0.05)))
    w_miss = ((gamma_eff / (h_miss ** 2)) / (d_miss ** 2 + 0.05)) / max(len(i_obs) * avg_inv_var, 1e-30)
    return miss_i, miss_j, (d_miss, w_miss)


def _compute_q80_cutoffs(n: int, i: np.ndarray, j: np.ndarray, d_obs: np.ndarray) -> np.ndarray:
    """Per-locus conservative 80th-percentile neighbor distance cutoff."""
    d_lists: list[list[float]] = [[] for _ in range(n)]
    for u, v, d in zip(i, j, d_obs):
        d_lists[u].append(float(d))
        d_lists[v].append(float(d))
    global_q80 = float(np.quantile(d_obs, 0.80))
    return 0.85 * np.array(
        [float(np.quantile(vals, 0.80)) if len(vals) >= 3 else global_q80 for vals in d_lists],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Public Unified Solvers: TopoRMDS and TopoRMDS+
# ---------------------------------------------------------------------------

def topormds(
    f: np.ndarray,
    alpha: float = 1.0,
    auto_filter: bool = True,
    use_inv_var: bool = True,
    use_cauchy: bool = True,
    use_soft_path: bool = True,
    use_repulsion: bool = True,
    use_topo_lap: bool = True,
    rho_scale: float = 1.0,
    tau_scale: float = 1.0,
    gamma_scale: float = 1.0,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Unified TopoRMDS solver (fixed alpha). Returns (xyz, selected_loci, info)."""
    if auto_filter:
        f_sub, selected = filter_loci(f)
    else:
        f_sub = np.where(np.isfinite(f) & (f > 0), f, 0.0)
        f_sub = 0.5 * (f_sub + f_sub.T)
        np.fill_diagonal(f_sub, 0.0)
        selected = np.arange(f.shape[0])

    n = f_sub.shape[0]
    i, j, _, d_obs, med_d, cov = normalize_observed(f_sub, alpha=alpha)
    m = len(i)
    use_cg = n > 650
    max_iter_eff = min(max_iter, 60) if use_cg else max_iter

    x = _init_classical_mds(f_sub, i, j, alpha=alpha)

    # Fast 25-step unregularized probe to estimate empirical noise residual r_med
    w_base = (1.0 / (d_obs ** 2 + 0.05)) if use_inv_var else np.ones_like(d_obs)
    w_base /= max(float(w_base.sum()), 1e-30)
    zero_lap = sp.csr_matrix((n, n), dtype=np.float64)
    x_probe = x.copy()
    for _ in range(25):
        x_probe = _guttman_step_unified(x_probe, i, j, w_base, d_obs, zero_lap, use_cg=use_cg)
    pred_p = np.linalg.norm(x_probe[i] - x_probe[j], axis=1)
    s_p = float(np.sum(w_base * pred_p * d_obs) / max(float(np.sum(w_base * pred_p * pred_p)), 1e-30))
    r_med = float(np.median(np.abs(s_p * pred_p - d_obs) / np.maximum(d_obs, 1e-12)))

    # Self-calibrated Laplacian strength with continuum-polymer resolution scaling
    if r_med < 0.012:
        rho_eff = 0.0 if cov >= 0.15 else 0.015 * ((1.0 - cov) ** 2)
    else:
        rho_eff = 1.2 * (r_med ** 2) * (0.5 + 2.0 * ((1.0 - cov) ** 2))
        if cov < 0.15:
            rho_eff += 0.025 * ((1.0 - cov) ** 2)
    res_scale = max(1.0, (n / 100.0) ** 1.25)
    rho_eff *= res_scale * rho_scale

    if use_topo_lap:
        _, lap_norm_sp = build_topo_laplacian_sparse(f_sub)
    else:
        lap_g, _ = build_gaussian_laplacian(n)
        lap_norm_sp = sp.csr_matrix(lap_g / max(float(np.trace(lap_g)), 1e-12))
    rho_lap_sp = rho_eff * lap_norm_sp

    # Sparsity-gated soft-path prior
    if use_soft_path:
        miss_i, miss_j, miss_data = _compute_soft_path_prior(n, i, j, d_obs, cov, r_med, gamma_scale=gamma_scale)
    else:
        miss_i = miss_j = miss_data = None

    # Conservative non-collision repulsion setup (disable at ultra-sparse cov < 0.15 where soft-path prior guides missing pairs)
    rep_active = use_repulsion and (0.15 <= cov < 0.90)
    if rep_active:
        q80_vec = _compute_q80_cutoffs(n, i, j, d_obs)
        max_cut = float(np.max(q80_vec))
        w_rep = 0.15 / max(m, 1)
        obs_keys_sorted = np.sort(i.astype(np.int64) * n + j.astype(np.int64))
        if n <= 400:
            obs_mask_full = np.zeros((n, n), dtype=bool)
            obs_mask_full[i, j] = obs_mask_full[j, i] = True
            np.fill_diagonal(obs_mask_full, True)
            unobs_mask_full = ~obs_mask_full
            d_cut_mat = np.minimum(q80_vec[:, None], q80_vec[None, :])
        else:
            obs_mask_full = unobs_mask_full = d_cut_mat = None
    else:
        q80_vec = max_cut = w_rep = obs_keys_sorted = obs_mask_full = unobs_mask_full = d_cut_mat = None

    w_curr = w_base.copy()
    cached_ru = cached_rv = cached_dc = None
    iters_run = 0
    for it in range(1, max_iter_eff + 1):
        iters_run = it
        if use_cauchy and (it == 1 or it % 5 == 0) and r_med >= 0.012:
            pred = np.linalg.norm(x[i] - x[j], axis=1)
            rel_u = np.abs(pred - d_obs) / np.maximum(d_obs, 1e-12)
            tau = max(0.15, 2.0 * float(np.median(rel_u))) * tau_scale
            cauchy = 1.0 / (1.0 + (rel_u / tau) ** 2)
            w_curr = w_base * cauchy
            w_curr /= max(float(w_curr.sum()), 1e-30)

        u_parts = [i]
        v_parts = [j]
        w_parts = [w_curr]
        d_parts = [d_obs]

        if miss_data is not None:
            d_miss, w_miss = miss_data
            u_parts.append(miss_i)
            v_parts.append(miss_j)
            w_parts.append(w_miss)
            d_parts.append(d_miss)

        if rep_active:
            if n <= 400:
                cur_dist = pairwise_dist(x)
                ru, rv = np.where(np.triu(unobs_mask_full & (cur_dist < d_cut_mat), 1))
                if len(ru) > 0:
                    u_parts.append(ru)
                    v_parts.append(rv)
                    w_parts.append(np.full(len(ru), w_rep))
                    d_parts.append(d_cut_mat[ru, rv])
            else:
                if it == 1 or it % 5 == 0:
                    tree = cKDTree(x)
                    pairs_cand = tree.query_pairs(r=max_cut, output_type="ndarray")
                    if len(pairs_cand) > 0:
                        ca = pairs_cand[:, 0]
                        cb = pairs_cand[:, 1]
                        ckeys = ca.astype(np.int64) * n + cb.astype(np.int64)
                        is_unobs = ~np.isin(ckeys, obs_keys_sorted, assume_unique=True)
                        if np.any(is_unobs):
                            ca, cb = ca[is_unobs], cb[is_unobs]
                            d_cand = np.linalg.norm(x[ca] - x[cb], axis=1)
                            dc_cand = np.minimum(q80_vec[ca], q80_vec[cb])
                            viol = d_cand < dc_cand
                            if np.any(viol):
                                cached_ru, cached_rv, cached_dc = ca[viol], cb[viol], dc_cand[viol]
                            else:
                                cached_ru = cached_rv = cached_dc = None
                        else:
                            cached_ru = cached_rv = cached_dc = None
                    else:
                        cached_ru = cached_rv = cached_dc = None
                if cached_ru is not None and len(cached_ru) > 0:
                    u_parts.append(cached_ru)
                    v_parts.append(cached_rv)
                    w_parts.append(np.full(len(cached_ru), w_rep))
                    d_parts.append(cached_dc)

        u_all = np.concatenate(u_parts)
        v_all = np.concatenate(v_parts)
        w_all = np.concatenate(w_parts)
        d_all = np.concatenate(d_parts)

        x_next = _guttman_step_unified(x, u_all, v_all, w_all, d_all, rho_lap_sp, use_cg=use_cg)
        step_rel = float(np.linalg.norm(x_next - x) / max(float(np.linalg.norm(x)), 1e-12))
        x = x_next
        if it >= 20 and step_rel < 1e-6:
            break

    info = {
        "n_loci": n,
        "coverage": cov,
        "r_med_est": r_med,
        "rho_eff": rho_eff,
        "alpha": float(alpha),
        "med_d": med_d,
        "iterations": iters_run,
        "used_cg": use_cg,
    }
    return x, selected, info


def topormds_plus(
    f: np.ndarray,
    auto_filter: bool = True,
    alpha_bounds: tuple[float, float] = (0.5, 1.5),
) -> tuple[np.ndarray, np.ndarray, dict]:
    """TopoRMDS+ with automatic bounded Brent estimation of power-law exponent alpha."""
    if auto_filter:
        f_sub, selected = filter_loci(f)
    else:
        f_sub = np.where(np.isfinite(f) & (f > 0), f, 0.0)
        f_sub = 0.5 * (f_sub + f_sub.T)
        np.fill_diagonal(f_sub, 0.0)
        selected = np.arange(f.shape[0])

    i, j = observed_edges(f_sub)
    f_obs = f_sub[i, j].astype(np.float64)
    log_f = np.log(f_obs)

    def _alpha_objective(a: float) -> float:
        x_a, _, _ = topormds(f_sub, alpha=float(a), auto_filter=False, max_iter=30)
        d_pred = np.linalg.norm(x_a[i] - x_a[j], axis=1)
        pos = d_pred > 1e-12
        if not np.any(pos):
            return 1e9
        log_f_pred = -np.log(d_pred[pos]) / a
        f_pred = np.exp(log_f_pred - np.max(log_f_pred))
        f_exp = f_obs[pos]
        f_pred *= np.linalg.norm(f_exp) / max(np.linalg.norm(f_pred), 1e-30)
        l1_normed = float(np.sum(np.abs(f_pred - f_exp)) / max(np.sum(f_exp), 1e-30))
        d_target = np.exp(-a * log_f[pos])
        med_t = float(np.median(d_target))
        d_target /= max(med_t, 1e-30)
        s = float(np.dot(d_pred[pos], d_target) / max(np.dot(d_pred[pos], d_pred[pos]), 1e-30))
        rel_l1 = float(np.median(np.abs(s * d_pred[pos] - d_target) / np.maximum(d_target, 1e-12)))
        return 0.5 * l1_normed + 0.5 * rel_l1 + 0.02 * ((a - 1.0) ** 2)

    opt = minimize_scalar(
        _alpha_objective,
        bounds=alpha_bounds,
        method="bounded",
        options={"maxiter": 6, "xatol": 0.04},
    )
    best_alpha = float(opt.x)
    x_best, _, info = topormds(f_sub, alpha=best_alpha, auto_filter=False, max_iter=100)
    info["alpha_opt_evals"] = int(opt.nfev)
    return x_best, selected, info
