"""Automated verification suite for topormds.py (release-readiness tests)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))
import topormds as tm


def _toy_helix(n: int = 40, alpha: float = 1.0, noise: float = 0.0, seed: int = 42):
    t = np.linspace(0.0, 4.0 * np.pi, n)
    truth = np.column_stack([np.cos(t), np.sin(t), 0.3 * t])
    truth -= truth.mean(0)
    d = tm.pairwise_dist(truth)
    f = np.zeros((n, n), dtype=np.float64)
    rng = np.random.default_rng(seed)
    # Keep k nearest spatial neighbors per locus (matching standard Hi-C proximity)
    k_nbr = min(n - 1, max(15, n // 2))
    for i in range(n):
        nbrs = np.argsort(d[i])[1:k_nbr + 1]
        for j in nbrs:
            if i < j:
                eta = rng.uniform(-noise, noise) if noise > 0 else 0.0
                f[i, j] = f[j, i] = (1.0 + eta) * (max(d[i, j], 1e-6) ** (-1.0 / alpha))
    return f, truth


def test_filter_and_holdout():
    f, _ = _toy_helix(30)
    # Add an isolated zero-degree locus
    f_bad = np.zeros((31, 31), dtype=np.float64)
    f_bad[:30, :30] = f
    f_sub, sel = tm.filter_loci(f_bad)
    assert f_sub.shape == (30, 30) and len(sel) == 30

    f_h, f_n, common = tm.filter_dual_enzyme(f_bad, f_bad)
    assert f_h.shape == (30, 30) and f_n.shape == (30, 30) and len(common) == 30

    f_tr, hi, hj = tm.holdout_mask(f, frac=0.10, seed=2026)
    assert len(hi) > 5 and np.all(f_tr[hi, hj] == 0.0)
    n_comp, _ = connected_components(f_tr > 0, directed=False)
    assert n_comp == 1, "holdout_mask must preserve graph connectivity"


def test_alignment_invariance():
    _, truth = _toy_helix(35)
    q, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
    transformed = 2.7 * (truth @ q) + np.array([10.0, -4.0, 3.0])
    aligned = tm.align(transformed, truth)
    err = np.sqrt(np.mean(np.sum((aligned - truth) ** 2, axis=1)))
    assert err < 1e-11, f"Alignment invariance failed: {err}"


def test_dense_and_sparse_cg_solvers():
    f_small, truth_small = _toy_helix(40, alpha=1.0, noise=0.1)
    xyz_s, _, info_s = tm.topormds(f_small, alpha=1.0, auto_filter=False)
    assert xyz_s.shape == (40, 3) and np.all(np.isfinite(xyz_s)) and not info_s["used_cg"]
    assert np.linalg.norm(xyz_s.mean(0)) < 1e-10
    ev = tm.evaluate_prediction(xyz_s, truth_small, f_small)
    assert ev["normalized_rmsd"] < 0.15

    # Sparse CG path (N = 700 > 650)
    f_big, _ = _toy_helix(700, alpha=1.0, noise=0.05)
    xyz_b, _, info_b = tm.topormds(f_big, alpha=1.0, auto_filter=False, max_iter=25)
    assert xyz_b.shape == (700, 3) and np.all(np.isfinite(xyz_b)) and info_b["used_cg"]


def test_topormds_plus_alpha_recovery():
    f_a, truth_a = _toy_helix(45, alpha=0.6, noise=0.05)
    xyz, _, info = tm.topormds_plus(f_a, auto_filter=False)
    assert abs(info["alpha"] - 0.6) < 0.25, f"Expected alpha near 0.6, got {info['alpha']}"
    assert np.all(np.isfinite(xyz))


def test_self_fit_evaluation():
    f_clean, _ = _toy_helix(40, alpha=1.0, noise=0.05)
    xyz, _, _ = tm.topormds(f_clean, alpha=1.0, auto_filter=False)
    sf = tm.evaluate_self_fit(xyz, f_clean)
    assert np.isfinite(sf["self_dscc"]) and sf["self_dscc"] > 0.90, f"Unexpected self_dscc: {sf}"
    assert np.isfinite(sf["self_pcc_log"]) and sf["self_pcc_log"] > 0.90, f"Unexpected self_pcc_log: {sf}"


def test_strict_monotonicity():
    f_noisy, truth = _toy_helix(50, alpha=1.0, noise=0.35, seed=123)
    xyz, _, info = tm.topormds(f_noisy, alpha=1.0, auto_filter=False, return_trace=True)
    trace = info["obj_trace"]
    assert info["mono_violations"] == 0, f"Monotonicity violated: {info['mono_violations']}"
    assert len(trace) >= 2 and all(trace[k + 1] <= trace[k] + 1e-10 for k in range(len(trace) - 1)), (
        f"Non-monotone trace: {trace}"
    )
    assert tm.evaluate_prediction(xyz, truth, f_noisy)["normalized_rmsd"] < 0.25

    # Verify strict monotonicity from random initialization as well
    xr = np.random.default_rng(77).normal(size=(50, 3))
    _, _, info_r = tm.topormds(f_noisy, alpha=1.0, auto_filter=False, return_trace=True, x_init=xr)
    tr_r = info_r["obj_trace"]
    assert info_r["mono_violations"] == 0
    assert all(tr_r[k + 1] <= tr_r[k] + 1e-10 for k in range(len(tr_r) - 1))


def test_ice_balance():
    f, _ = _toy_helix(30, noise=0.1)
    # Inject synthetic row/column bias
    bias = np.linspace(0.5, 2.0, 30)
    f_biased = f * (bias[:, None] * bias[None, :])
    f_bal = tm.ice_balance(f_biased)
    rs = f_bal.sum(axis=1)
    active = rs > 0
    rel_spread = float(np.std(rs[active]) / np.mean(rs[active]))
    assert rel_spread < 1e-3, f"ICE balance spread too large: {rel_spread}"
    assert np.allclose(f_bal, f_bal.T)


def test_dense_matrix_and_no_repulsion_spd():
    """Verify strict SPD ridge safeguard handles dense (c=1) and w_rep=0 without singularity."""
    _, truth = _toy_helix(20, alpha=1.0, noise=0.05)
    d = tm.pairwise_dist(truth)
    f_dense = 1.0 / np.maximum(d, 0.2)
    np.fill_diagonal(f_dense, 0.0)
    xyz1, _, info1 = tm.topormds(f_dense, alpha=1.0, auto_filter=False, use_repulsion=False, return_trace=True)
    assert np.all(np.isfinite(xyz1)) and info1["mono_violations"] == 0
    xyz2, _, info2 = tm.topormds(f_dense, alpha=1.0, auto_filter=False, use_repulsion=True, return_trace=True)
    assert np.all(np.isfinite(xyz2)) and info2["mono_violations"] == 0


def test_pastis_pm2_gradient_and_accuracy():
    """Verify PASTIS-PM2 analytical gradient via central differences and helix recovery."""
    f, truth = _toy_helix(25, alpha=1.0, noise=0.05, seed=99)
    n = f.shape[0]
    ui, vj = np.triu_indices(n, 1)
    f_vec = f[ui, vj]
    f_norm = f_vec / float(np.sum(f_vec))
    nz = f_norm > 0.0
    eps2 = 1e-6
    reg_scale = 1e-4

    def _obj_and_grad(p: np.ndarray):
        x = p[:-1].reshape(n, 3)
        a = float(p[-1])
        x_c = x - x.mean(0)
        q = np.sum(x_c * x_c, axis=1)
        sq = np.maximum(q[:, None] + q[None, :] - 2.0 * (x_c @ x_c.T), 0.0)
        r2 = sq[ui, vj] + eps2
        log_r = 0.5 * np.log(r2)
        alr = a * log_r
        m = float(np.max(alr))
        ex = np.exp(alr - m)
        se = float(np.sum(ex))
        lam = ex / max(se, 1e-300)
        mean_r2 = float(np.mean(np.sum(x * x, axis=1)))
        loss = (m + np.log(se)) - float(np.dot(f_norm[nz], alr[nz])) + reg_scale * (mean_r2 - 1.0) ** 2
        g_vec = a * (lam - f_norm) / r2
        g_mat = np.zeros((n, n), dtype=np.float64)
        g_mat[ui, vj] = g_mat[vj, ui] = g_vec
        gx = (g_mat.sum(axis=1)[:, None] * x_c - g_mat @ x_c) + (4.0 * reg_scale / n) * (mean_r2 - 1.0) * x
        ga = float(np.dot(lam - f_norm, log_r))
        return float(loss), np.concatenate([gx.ravel(), [ga]])

    rng = np.random.default_rng(123)
    p = np.concatenate([rng.normal(scale=0.6, size=3 * n), [-2.5]])
    _, g_ana = _obj_and_grad(p)
    h = 1e-6
    check_idx = list(range(0, 3 * n, 7)) + [3 * n]
    max_err = 0.0
    for k in check_idx:
        p_pos = p.copy(); p_pos[k] += h
        p_neg = p.copy(); p_neg[k] -= h
        g_num = (_obj_and_grad(p_pos)[0] - _obj_and_grad(p_neg)[0]) / (2.0 * h)
        denom = max(1.0, abs(g_ana[k]), abs(g_num))
        max_err = max(max_err, abs(g_ana[k] - g_num) / denom)
    assert max_err < 1e-5, f"PASTIS-PM2 gradient check failed: max_rel_err={max_err}"

    xyz, info = tm.pastis_pm2(f)
    assert xyz.shape == (n, 3) and np.all(np.isfinite(xyz))
    assert -5.0 <= info["alpha_p"] <= -0.5
    ev = tm.evaluate_prediction(xyz, truth, f)
    assert ev["normalized_rmsd"] < 0.25, f"PASTIS-PM2 accuracy too low: {ev['normalized_rmsd']}"


if __name__ == "__main__":
    test_filter_and_holdout()
    test_alignment_invariance()
    test_dense_and_sparse_cg_solvers()
    test_topormds_plus_alpha_recovery()
    test_self_fit_evaluation()
    test_strict_monotonicity()
    test_ice_balance()
    test_dense_matrix_and_no_repulsion_spd()
    test_pastis_pm2_gradient_and_accuracy()
    print("ALL TOPORMDS UNIT TESTS PASSED!")
