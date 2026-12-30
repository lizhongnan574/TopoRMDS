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


if __name__ == "__main__":
    test_filter_and_holdout()
    test_alignment_invariance()
    test_dense_and_sparse_cg_solvers()
    test_topormds_plus_alpha_recovery()
    test_self_fit_evaluation()
    test_strict_monotonicity()
    test_ice_balance()
    print("ALL TOPORMDS UNIT TESTS PASSED!")
