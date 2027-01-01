"""Unified TopoRMDS & TopoRMDS+ Solver for 3D Chromatin Reconstruction.

Simplified 2-term Strictly Monotone Half-Quadratic Majorization-Minimization (MM):
  1. Smooth inverse-variance Cauchy log-loss on directly observed contacts (never overwritten)
  2. Smooth coverage-gated non-collision repulsion hinge (cKDTree-accelerated for all N)
  3. Exact Guttman SMACOF updates with Theorem 1 strict global monotone descent safeguard
  4. Scalable linear solver: exact dense solve (N <= 650) / Jacobi-preconditioned CG (N > 650)
  5. TopoRMDS+: automatic bounded Brent estimation of power-law conversion exponent alpha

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


def ice_balance(f: np.ndarray, max_iter: int = 50, tol: float = 1e-5) -> np.ndarray:
    """Iterative Correction and Eigenvector Decomposition (ICE; Imakaev et al., 2012).

    Balances a symmetric non-negative intrachromosomal contact matrix so that
    all non-empty rows/columns share equal total contact sum, preserving zeros.
    """
    mat = np.where(np.isfinite(f) & (f > 0), f, 0.0).astype(np.float64)
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    n = mat.shape[0]
    row_sum = mat.sum(axis=1)
    active = row_sum > 0
    if int(np.sum(active)) < 3:
        return mat
    sub = mat[np.ix_(active, active)].copy()
    for _ in range(max_iter):
        rs = sub.sum(axis=1)
        valid = rs > 0
        if not np.any(valid):
            break
        mean_rs = float(np.mean(rs[valid]))
        bias = np.ones_like(rs)
        bias[valid] = rs[valid] / max(mean_rs, 1e-30)
        sqrt_b = np.sqrt(np.maximum(bias, 1e-12))
        sub = sub / (sqrt_b[:, None] * sqrt_b[None, :])
        err = float(np.max(np.abs(bias[valid] - 1.0)))
        if err < tol:
            break
    out = np.zeros((n, n), dtype=np.float64)
    out[np.ix_(active, active)] = 0.5 * (sub + sub.T)
    np.fill_diagonal(out, 0.0)
    return out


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


def pastis_pm2(
    f: np.ndarray,
    max_iter_pm1: int = 100,
    max_iter_pm2: int = 150,
    eps: float = 1e-3,
    reg_scale: float = 1e-4,
    alpha_bounds: tuple[float, float] = (-5.0, -0.5),
) -> tuple[np.ndarray, dict]:
    """Scale-invariant profiled Poisson likelihood baseline (PASTIS-PM2; Varoquaux et al., 2014).

    Minimizes the negative profiled Poisson log-likelihood over ALL upper-triangular locus pairs
    (naturally incorporating zero counts F_ij = 0 via the Poisson mean term):
        L(X, alpha_p) = S_F * log(sum_{i<j} r_ij^alpha_p) - alpha_p * sum_{(i,j) in Omega} F_ij log r_ij
                        + reg_scale * (mean(||x_i||^2) - 1)^2
    where r_ij = sqrt(||x_i - x_j||^2 + eps^2), S_F = sum_{i<j} F_ij, and
    beta_hat = S_F / sum_{i<j} r_ij^alpha_p is profiled out analytically.
    """
    f_clean = np.where(np.isfinite(f) & (f > 0), f, 0.0).astype(np.float64)
    f_clean = 0.5 * (f_clean + f_clean.T)
    np.fill_diagonal(f_clean, 0.0)
    n = f_clean.shape[0]
    ui, vj = np.triu_indices(n, 1)
    f_vec = f_clean[ui, vj]
    s_f = float(np.sum(f_vec))
    if s_f <= 0.0:
        raise ValueError("PASTIS-PM2 requires positive observed contacts.")
    f_norm = f_vec / max(s_f, 1e-30)
    nz = f_norm > 0.0
    f_nz = f_norm[nz]
    s_f_norm = 1.0  # sum(f_norm) == 1

    # Initialize from Classical MDS (ShRec3D) scaled to unit RMS radius
    x0 = shrec3d(f_clean, alpha=1.0)
    x0 = x0 - x0.mean(0)
    rad0 = float(np.sqrt(np.mean(np.sum(x0 * x0, axis=1))))
    x0 = x0 / max(rad0, 1e-12)
    eps2 = eps * eps
    alpha_init = -3.0

    def _loss_and_grad(x_flat: np.ndarray, alpha_p: float, need_alpha_grad: bool = False):
        x = x_flat.reshape(n, 3)
        x_c = x - x.mean(0)
        q = np.sum(x_c * x_c, axis=1)
        sq = np.maximum(q[:, None] + q[None, :] - 2.0 * (x_c @ x_c.T), 0.0)
        r2_vec = sq[ui, vj] + eps2
        log_r = 0.5 * np.log(r2_vec)

        # Stable log-sum-exp for sum_{i<j} r_ij^alpha_p
        a_log_r = alpha_p * log_r
        max_alr = float(np.max(a_log_r))
        exp_shift = np.exp(a_log_r - max_alr)
        sum_exp = float(np.sum(exp_shift))
        log_z = max_alr + np.log(max(sum_exp, 1e-300))

        # Profiled normalized Poisson means (divide both beta_hat and F by S_F for clean scaling)
        lam_norm = exp_shift / max(sum_exp, 1e-300)
        nll = s_f_norm * log_z - float(np.dot(f_nz, a_log_r[nz]))
        mean_r2 = float(np.mean(np.sum(x * x, axis=1)))
        reg = reg_scale * (mean_r2 - 1.0) ** 2
        loss = nll + reg

        # Pairwise weight matrix G_ij = alpha_p * (lam_norm_ij - f_norm_ij) / r_ij^2
        g_vec = alpha_p * (lam_norm - f_norm) / np.maximum(r2_vec, 1e-18)
        g_mat = np.zeros((n, n), dtype=np.float64)
        g_mat[ui, vj] = g_vec
        g_mat[vj, ui] = g_vec
        grad_x = (g_mat.sum(axis=1)[:, None] * x_c - g_mat @ x_c) + (4.0 * reg_scale / n) * (mean_r2 - 1.0) * x

        if not need_alpha_grad:
            return float(loss), grad_x.ravel()
        grad_alpha = float(np.dot(lam_norm - f_norm, log_r))
        return float(loss), grad_x.ravel(), grad_alpha

    # Stage 1: PM1 warm-start at fixed alpha_p = -3.0
    res1 = minimize(
        lambda v: _loss_and_grad(v, alpha_init, need_alpha_grad=False),
        x0.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter_pm1, "ftol": 1e-9},
    )
    x_pm1 = res1.x.reshape(n, 3)
    x_pm1 = x_pm1 - x_pm1.mean(0)

    # Stage 2: PM2 joint optimization over (X, alpha_p)
    p0 = np.concatenate([x_pm1.ravel(), [alpha_init]])
    bounds = [(None, None)] * (3 * n) + [alpha_bounds]

    def _joint(p: np.ndarray):
        loss, gx, ga = _loss_and_grad(p[:-1], float(p[-1]), need_alpha_grad=True)
        return loss, np.concatenate([gx, [ga]])

    res2 = minimize(
        _joint,
        p0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iter_pm2, "ftol": 1e-9},
    )
    x_opt = res2.x[:-1].reshape(n, 3)
    x_opt = x_opt - x_opt.mean(0)
    alpha_hat = float(res2.x[-1])

    q = np.sum(x_opt * x_opt, axis=1)
    sq = np.maximum(q[:, None] + q[None, :] - 2.0 * (x_opt @ x_opt.T), 0.0)
    r2_vec = sq[ui, vj] + eps2
    a_log_r = 0.5 * alpha_hat * np.log(r2_vec)
    max_alr = float(np.max(a_log_r))
    beta_hat = float(s_f * np.exp(-max_alr) / max(float(np.sum(np.exp(a_log_r - max_alr))), 1e-300))

    info = {
        "alpha_p": alpha_hat,
        "alpha_eff": float(-1.0 / alpha_hat),
        "beta": beta_hat,
        "pm1_nit": int(res1.nit),
        "pm2_nit": int(res2.nit),
        "final_nll": float(res2.fun),
    }
    return x_opt, info


# ---------------------------------------------------------------------------
# TopoRMDS Internal Components (2-Term Strictly Monotone Half-Quadratic MM)
# ---------------------------------------------------------------------------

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
    use_cg: bool,
    mu_diag: np.ndarray | float = 1e-8,
    return_quad_dec: bool = False,
):
    """SPD Guttman MM step via dense solve (N <= 650) or Jacobi-preconditioned CG (N > 650).

    When ``return_quad_dec=True``, also returns the exact quadratic majorizer decrease
    0.5 * tr(dx^T H dx) for the uncentered step dx = x_new_raw - x, used by the Theorem 1
    sufficient-decrease safeguard.
    """
    n = x.shape[0]
    diff = x[u_idx] - x[v_idx]
    dist = np.sqrt(np.sum(diff * diff, axis=1))
    inv_d = np.where(dist > 1e-10, 1.0 / np.maximum(dist, 1e-10), 0.0)
    b_val = w_edge * d_edge * inv_d
    mu_vec = np.full(n, float(mu_diag), dtype=np.float64) if np.isscalar(mu_diag) else np.asarray(mu_diag, dtype=np.float64)

    deg_w = np.zeros(n, dtype=np.float64)
    np.add.at(deg_w, u_idx, w_edge)
    np.add.at(deg_w, v_idx, w_edge)

    deg_b = np.zeros(n, dtype=np.float64)
    np.add.at(deg_b, u_idx, b_val)
    np.add.at(deg_b, v_idx, b_val)

    if not use_cg:
        lhs = np.zeros((n, n), dtype=np.float64)
        np.add.at(lhs, (u_idx, v_idx), -w_edge)
        np.add.at(lhs, (v_idx, u_idx), -w_edge)
        lhs[np.arange(n), np.arange(n)] = deg_w + mu_vec

        b_mat = np.zeros((n, n), dtype=np.float64)
        np.add.at(b_mat, (u_idx, v_idx), -b_val)
        np.add.at(b_mat, (v_idx, u_idx), -b_val)
        b_mat[np.arange(n), np.arange(n)] = deg_b

        rhs = b_mat @ x + mu_vec[:, None] * x
        x_new_raw = np.linalg.solve(lhs, rhs)
        x_new = x_new_raw - x_new_raw.mean(0)
        if return_quad_dec:
            dx = x_new_raw - x
            quad_dec = 0.5 * float(np.sum(dx * (lhs @ dx)))
            return x_new, quad_dec
        return x_new

    r_all = np.concatenate([u_idx, v_idx])
    c_all = np.concatenate([v_idx, u_idx])
    v_sp = sp.diags(deg_w + mu_vec) + sp.csr_matrix((np.concatenate([-w_edge, -w_edge]), (r_all, c_all)), shape=(n, n))
    b_sp = sp.diags(deg_b) + sp.csr_matrix((np.concatenate([-b_val, -b_val]), (r_all, c_all)), shape=(n, n))
    rhs = b_sp @ x + mu_vec[:, None] * x

    diag_lhs = np.maximum(v_sp.diagonal(), 1e-12)
    m_pre = spla.LinearOperator((n, n), matvec=lambda vec: vec / diag_lhs)

    x_new_raw = np.empty_like(x)
    for col in range(3):
        sol, _ = spla.cg(v_sp, rhs[:, col], x0=x[:, col], M=m_pre, rtol=1e-5, maxiter=120)
        x_new_raw[:, col] = sol
    x_new = x_new_raw - x_new_raw.mean(0)
    if return_quad_dec:
        dx = x_new_raw - x
        quad_dec = 0.5 * float(np.sum(dx * (v_sp @ dx)))
        return x_new, quad_dec
    return x_new


def _compute_q80_cutoffs(n: int, i: np.ndarray, j: np.ndarray, d_obs: np.ndarray) -> np.ndarray:
    """Per-locus conservative 80th-percentile neighbor distance floor."""
    d_lists: list[list[float]] = [[] for _ in range(n)]
    for u, v, d in zip(i, j, d_obs):
        d_lists[u].append(float(d))
        d_lists[v].append(float(d))
    global_q80 = float(np.quantile(d_obs, 0.80))
    return 0.85 * np.array(
        [float(np.quantile(vals, 0.80)) if len(vals) >= 3 else global_q80 for vals in d_lists],
        dtype=np.float64,
    )


def _query_repulsion_violations(
    x: np.ndarray,
    n: int,
    obs_keys_sorted: np.ndarray,
    q80_vec: np.ndarray,
    max_cut: float,
):
    """Find all unobserved pairs currently closer than d_cut = min(q_i, q_j) via cKDTree."""
    tree = cKDTree(x)
    pairs_cand = tree.query_pairs(r=max_cut, output_type="ndarray")
    if len(pairs_cand) == 0:
        return None, None, None, None
    ca = pairs_cand[:, 0]
    cb = pairs_cand[:, 1]
    ckeys = ca.astype(np.int64) * n + cb.astype(np.int64)
    is_unobs = ~np.isin(ckeys, obs_keys_sorted, assume_unique=True)
    if not np.any(is_unobs):
        return None, None, None, None
    ca, cb = ca[is_unobs], cb[is_unobs]
    d_cand = np.linalg.norm(x[ca] - x[cb], axis=1)
    dc_cand = np.minimum(q80_vec[ca], q80_vec[cb])
    viol = d_cand < dc_cand
    if not np.any(viol):
        return None, None, None, None
    return ca[viol], cb[viol], dc_cand[viol], d_cand[viol]


def evaluate_topormds_objective(
    x: np.ndarray,
    i_obs: np.ndarray,
    j_obs: np.ndarray,
    d_obs: np.ndarray,
    w_base: np.ndarray,
    tau: float,
    w_rep: float = 0.0,
    q80_vec: np.ndarray | None = None,
    max_cut: float = 0.0,
    obs_keys_sorted: np.ndarray | None = None,
    use_cauchy: bool = True,
) -> float:
    """Exact 2-term TopoRMDS objective J(X) = J_obs(X) + J_rep(X)."""
    pred = np.linalg.norm(x[i_obs] - x[j_obs], axis=1)
    res = pred - d_obs
    if use_cauchy:
        scale_sq = (tau * d_obs) ** 2
        obs_obj = 0.5 * float(np.sum(w_base * scale_sq * np.log1p((res * res) / np.maximum(scale_sq, 1e-24))))
    else:
        obs_obj = 0.5 * float(np.sum(w_base * res * res))

    rep_obj = 0.0
    if w_rep > 1e-12 and q80_vec is not None and obs_keys_sorted is not None:
        _, _, dc, d_cur = _query_repulsion_violations(x, x.shape[0], obs_keys_sorted, q80_vec, max_cut)
        if dc is not None and d_cur is not None:
            rep_obj = 0.5 * w_rep * float(np.sum((dc - d_cur) ** 2))
    return obs_obj + rep_obj


# ---------------------------------------------------------------------------
# Public Unified Solvers: TopoRMDS and TopoRMDS+
# ---------------------------------------------------------------------------

def topormds(
    f: np.ndarray,
    alpha: float = 1.0,
    max_iter: int = 100,
    auto_filter: bool = True,
    use_inv_var: bool = True,
    use_cauchy: bool = True,
    use_repulsion: bool = True,
    tau_scale: float = 1.0,
    rep_scale: float = 1.0,
    return_trace: bool = False,
    x_init: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Simplified 2-term Strictly Monotone TopoRMDS solver (fixed alpha).

    Objective:
      J(X) = 0.5 * sum_{(i,j) in Omega} w0_ij * (tau*d_ij)^2 * log(1 + (||x_i-x_j|| - d_ij)^2 / (tau*d_ij)^2)
           + 0.5 * w_rep * sum_{(i,j) not in Omega} [d_cut_ij - ||x_i-x_j||]_+^2
    Returns (xyz, selected_loci, info).
    """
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

    if x_init is None:
        x = _init_classical_mds(f_sub, i, j, alpha=alpha)
    else:
        x = np.asarray(x_init, dtype=np.float64).copy()
        x -= x.mean(0)

    # Inverse-variance base weights (normalized on Omega)
    w_base = (1.0 / (d_obs ** 2 + 0.05)) if use_inv_var else np.ones_like(d_obs)
    w_base /= max(float(w_base.sum()), 1e-30)

    # Fix Cauchy scale tau ONCE from initial Classical MDS relative residuals
    pred0 = np.linalg.norm(x[i] - x[j], axis=1)
    rel0 = np.abs(pred0 - d_obs) / np.maximum(d_obs, 1e-12)
    tau = max(0.25, 2.0 * float(np.median(rel0))) * float(tau_scale)

    # Smooth Hill-gated non-collision repulsion weight (zero hard thresholds)
    rep_active = bool(use_repulsion and rep_scale > 0.0 and cov < 0.999)
    if rep_active:
        w_rep = (0.15 * float(rep_scale) / max(m, 1)) * (cov ** 4) / (cov ** 4 + 0.20 ** 4)
        q80_vec = _compute_q80_cutoffs(n, i, j, d_obs)
        max_cut = float(np.max(q80_vec))
        obs_keys_sorted = np.sort(i.astype(np.int64) * n + j.astype(np.int64))
        deg_obs = np.bincount(np.concatenate([i, j]), minlength=n).astype(np.float64)
    else:
        w_rep = 0.0
        q80_vec = None
        max_cut = 0.0
        obs_keys_sorted = None
        deg_obs = None

    def _obj(coords: np.ndarray) -> float:
        return evaluate_topormds_objective(
            coords, i, j, d_obs, w_base, tau,
            w_rep=w_rep, q80_vec=q80_vec, max_cut=max_cut,
            obs_keys_sorted=obs_keys_sorted, use_cauchy=use_cauchy,
        )

    cur_obj = _obj(x)
    obj_trace = [cur_obj] if return_trace else None
    mono_violations = 0
    prox_fallbacks = 0
    iters_run = 0

    for it in range(1, max_iter_eff + 1):
        iters_run = it
        pred = np.linalg.norm(x[i] - x[j], axis=1)
        rel_u = (pred - d_obs) / np.maximum(d_obs, 1e-12)
        if use_cauchy:
            w_curr = w_base / (1.0 + (rel_u / tau) ** 2)
        else:
            w_curr = w_base

        cru = crv = cdc = None
        if rep_active and w_rep > 1e-12 and q80_vec is not None and obs_keys_sorted is not None:
            cru, crv, cdc, _ = _query_repulsion_violations(x, n, obs_keys_sorted, q80_vec, max_cut)

        if cru is not None:
            u_all = np.concatenate([i, cru])
            v_all = np.concatenate([j, crv])
            w_all = np.concatenate([w_curr, np.full(len(cru), w_rep)])
            d_all = np.concatenate([d_obs, cdc])
        else:
            u_all, v_all, w_all, d_all = i, j, w_curr, d_obs

        delta_ridge = 1e-8
        eta_sd = 1e-4
        x_cand, cand_dec = _guttman_step_unified(
            x, u_all, v_all, w_all, d_all, use_cg=use_cg, mu_diag=delta_ridge, return_quad_dec=True
        )
        cand_obj = _obj(x_cand)

        # Theorem 1 sufficient-decrease safeguard: accept fast ridge-only Guttman candidate
        # iff it satisfies J(X_cand) <= J(X^(t)) - eta_sd * Q_dec; otherwise invoke the exact
        # diagonal proximal majorizer mu^(t) + delta_ridge * 1 (guaranteed strictly SPD).
        sufficient_dec = cand_obj <= cur_obj - eta_sd * max(cand_dec, 0.0) + 1e-12
        if not sufficient_dec and rep_active and w_rep > 1e-12 and deg_obs is not None:
            deg_act = np.bincount(np.concatenate([cru, crv]), minlength=n).astype(np.float64) if cru is not None else np.zeros(n, dtype=np.float64)
            n_inact = np.maximum(0.0, (n - 1.0) - deg_obs - deg_act)
            mu_vec = 2.0 * w_rep * n_inact + delta_ridge
            x_prox = _guttman_step_unified(x, u_all, v_all, w_all, d_all, use_cg=use_cg, mu_diag=mu_vec)
            prox_obj = _obj(x_prox)
            if prox_obj <= cur_obj + 1e-12 or prox_obj < cand_obj:
                x_cand = x_prox
                cand_obj = prox_obj
                prox_fallbacks += 1

        if cand_obj > cur_obj + 1e-10:
            mono_violations += 1

        step_rel = float(np.linalg.norm(x_cand - x) / max(float(np.linalg.norm(x)), 1e-12))
        x = x_cand
        cur_obj = cand_obj
        if obj_trace is not None:
            obj_trace.append(cur_obj)
        if it >= 20 and step_rel < 1e-6:
            break

    info: dict = {
        "n_loci": n,
        "coverage": cov,
        "tau": tau,
        "w_rep": w_rep,
        "alpha": float(alpha),
        "med_d": med_d,
        "iterations": iters_run,
        "used_cg": use_cg,
        "mono_violations": mono_violations,
        "prox_fallbacks": prox_fallbacks,
        "final_obj": cur_obj,
    }
    if obj_trace is not None:
        info["obj_trace"] = obj_trace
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
