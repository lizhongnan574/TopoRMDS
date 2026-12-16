"""Unified, self-contained benchmark suite for TopoRMDS & TopoRMDS+.

Runs all 5 experimental suites in a single hardware environment with relative paths only:
  Exp 1: 152 simulated cases (Main 72, TAD 20, Ultra-Sparse 20, Blind 40) + Stress Tests
         (5% 20x Outliers, Sigmoid+NB non-1/d forward model, alpha misspecification, shortcut FP)
  Exp 2: Real human GM06990 Hi-C across all 23 chromosomes (1000k, 500k, 200k) for ALL 5 methods,
         including 23-chromosome Self-Fit Validation, Cross-Enzyme Consistency,
         10% Held-Out Edge dSCC (1000k & 500k), and Cross-Enzyme 3D A/B Compartment Purity (500k)
  Exp 3: Bintu et al. (2018) 3D-FISH microscopy (IMR90, A549, HCT116) + 30 single-cell chr21
  Exp 4: GM12878 multi-resolution 10% held-out edge generalization (chr4, chr18, chr19)
  Exp 5: Component ablation, +/-50% sensitivity, MM monotonic convergence, and scalability (N=100..2500)

Usage:
    python run_unified_benchmark.py --skip-gnn --workers 10 --output unified_results.json
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import scipy
from scipy.stats import pearsonr, spearmanr, wilcoxon

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "real_data"
sys.path.insert(0, str(BASE_DIR))

import topormds as tm
from simulators import Scenario, simulate_archive_style, simulate_tad_polymer, simulate_ultra_sparse


# ---------------------------------------------------------------------------
# Statistical & Solver Helpers
# ---------------------------------------------------------------------------

def timed_run(fn):
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    if isinstance(out, tuple):
        return out[0], out[-1] if isinstance(out[-1], dict) else {}, dt
    return out, {}, dt


def safe_wilcoxon(a: list[float], b: list[float]) -> float | None:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if len(arr_a) < 3 or np.allclose(arr_a - arr_b, 0.0):
        return 1.0
    try:
        return float(wilcoxon(arr_a, arr_b, alternative="two-sided").pvalue)
    except Exception:
        return None


def bh_fdr(p_values: list[float | None]) -> list[float | None]:
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    if not valid_idx:
        return out
    m = len(valid_idx)
    order = sorted(valid_idx, key=lambda i: p_values[i])  # type: ignore[index]
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, float(p_values[idx]) * m / (rank_rev + 1))  # type: ignore[arg-type]
        out[idx] = val
        prev = val
    return out


def bootstrap_ci(vals: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summary_stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=np.float64)
    lo, hi = bootstrap_ci(vals)
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "ci95_lo": lo,
        "ci95_hi": hi,
    }


def run_w_smacof(f: np.ndarray) -> np.ndarray:
    xyz, _, _ = tm.topormds(
        f,
        alpha=1.0,
        auto_filter=False,
        use_inv_var=True,
        use_cauchy=False,
        use_soft_path=False,
        use_repulsion=False,
        rho_scale=0.0,
    )
    return xyz


def solve_cpu_method(mat: np.ndarray, mname: str) -> tuple[np.ndarray, dict]:
    if mname == "ShRec3D":
        return tm.shrec3d(mat, alpha=1.0), {}
    if mname == "ShNeigh1":
        xyz, _, info = tm.shneigh(mat, mode=1, filter_low_degree=False)
        return xyz, info
    if mname == "ShNeigh2":
        xyz, _, info = tm.shneigh(mat, mode=2, filter_low_degree=False)
        return xyz, info
    if mname == "LorDG":
        return tm.lordg_gd(mat, alpha=1.0), {}
    if mname == "W-SMACOF":
        return run_w_smacof(mat), {}
    if mname == "TopoRMDS":
        xyz, _, info = tm.topormds(mat, alpha=1.0, auto_filter=False)
        return xyz, info
    if mname == "TopoRMDS+":
        xyz, _, info = tm.topormds_plus(mat, auto_filter=False)
        return xyz, info
    raise ValueError(f"Unknown method: {mname}")


# ---------------------------------------------------------------------------
# Data Loaders (relative to DATA_DIR)
# ---------------------------------------------------------------------------

def load_gm06990_matrix(enzyme: str, res_str: str, chrom: str) -> np.ndarray:
    folder_map = {
        ("HindIII", "1000k"): "ICE_matrix_clean_HIndIII_1000k",
        ("NcoI", "1000k"): "ICE_matrix_clean_Ncol_1000k",
        ("HindIII", "500k"): "ICE_matrix_clean_HindIII_500k",
        ("NcoI", "500k"): "ICE_matrix_clean_Ncol_500k",
        ("HindIII", "200k"): "ICE_matrix_clean_HindIII_200k",
        ("NcoI", "200k"): "ICE_matrix_clean_Ncol_200k",
    }
    base = DATA_DIR / "GM06990" / folder_map[(enzyme, res_str)]
    file_chrom = "chr23" if chrom == "chrX" else chrom
    matches = list(base.rglob(f"{file_chrom}_ICE_matrix_clean.mat"))
    if not matches:
        raise FileNotFoundError(f"Missing GM06990 file: {enzyme} {res_str} {chrom} under {base}")
    return np.loadtxt(matches[0], dtype=np.float64)


def load_gm12878_matrix(res_str: str, chrom: str) -> np.ndarray:
    res_bp = {"1mb": 1_000_000, "500kb": 500_000, "250kb": 250_000}[res_str]
    if chrom == "chr19":
        fname = f"GM12878_{res_str}_chr19_list.txt"
    else:
        fname = f"{chrom}_1mb_RAWobserved.txt" if res_str == "1mb" else f"{chrom}_{res_str}.RAWobserved.txt"
    fpath = DATA_DIR / "GM12878" / res_str / fname
    raw = np.loadtxt(fpath, dtype=np.float64)
    if chrom == "chr19" and raw.shape[1] >= 3 and np.max(raw[:, :2]) < 5000:
        bins_i = np.round(raw[:, 0]).astype(int)
        bins_j = np.round(raw[:, 1]).astype(int)
    else:
        bins_i = np.round(raw[:, 0] / res_bp).astype(int)
        bins_j = np.round(raw[:, 1] / res_bp).astype(int)
    vals = raw[:, 2]
    n = int(max(bins_i.max(), bins_j.max())) + 1
    mat = np.zeros((n, n), dtype=np.float64)
    mat[bins_i, bins_j] = vals
    mat[bins_j, bins_i] = vals
    np.fill_diagonal(mat, 0.0)
    return mat


def load_bintu_fish(cell_line: str) -> tuple[np.ndarray, list[np.ndarray]]:
    fname_map = {
        "IMR90": "IMR90_chr21-28-30Mb.csv",
        "A549": "A549_chr21-28-30Mb.csv",
        "HCT116": "HCT116_chr21-28-30Mb_untreated.csv",
    }
    fpath = DATA_DIR / "Bintu_FISH" / fname_map[cell_line]
    by_cell: dict[int, np.ndarray] = {}
    with fpath.open("r", encoding="utf-8") as fh:
        next(fh)
        for row in csv.DictReader(fh):
            cid = int(row["Chromosome index"])
            seg = int(row["Segment index"]) - 1
            if cid not in by_cell:
                by_cell[cid] = np.full((65, 3), np.nan, dtype=np.float64)
            try:
                z, x, y = float(row["Z"]), float(row["X"]), float(row["Y"])
                by_cell[cid][seg] = [x, y, z]
            except ValueError:
                pass
    all_cells = np.stack(list(by_cell.values()), axis=0)
    complete_cells = [c for c in by_cell.values() if np.all(np.isfinite(c))]
    return all_cells, complete_cells


# ---------------------------------------------------------------------------
# Module-Level Picklable Workers for ProcessPoolExecutor
# ---------------------------------------------------------------------------

def _eval_sim_case(f: np.ndarray, truth: np.ndarray, methods: list[str]) -> dict:
    out = {}
    for mname in methods:
        xyz, _, dt = timed_run(lambda m=mname: solve_cpu_method(f, m))
        res = tm.evaluate_prediction(xyz, truth, f)
        res["seconds"] = dt
        out[mname] = res
    return out


def _worker_main_or_blind(args: tuple[Scenario, int, list[str]]) -> dict:
    sc, seed, sim_methods = args
    f, truth = simulate_archive_style(sc, seed=seed)
    cov = 2.0 * len(tm.observed_edges(f)[0]) / (100 * 99)
    return {"id": f"{sc.id}_s{seed}", "scenario": sc.id, "seed": seed, "coverage": cov, "methods": _eval_sim_case(f, truth, sim_methods)}


def _worker_tad(args: tuple[str, float, int, int, list[str]]) -> dict:
    sn, nz, ps, sd, sim_methods = args
    f, truth = simulate_tad_polymer(n=100, noise=nz, poisson_scale=ps, seed=sd)
    cov = 2.0 * len(tm.observed_edges(f)[0]) / (100 * 99)
    return {"scenario": sn, "seed": sd, "coverage": cov, "methods": _eval_sim_case(f, truth, sim_methods)}


def _worker_sparse(args: tuple[str, str, float, int, list[str]]) -> dict:
    sn, kd, tc, sd, sim_methods = args
    f, truth = simulate_ultra_sparse(kind=kd, target_cov=tc, noise=0.25, seed=sd)
    cov = 2.0 * len(tm.observed_edges(f)[0]) / (100 * 99)
    return {"scenario": sn, "seed": sd, "coverage": cov, "methods": _eval_sim_case(f, truth, sim_methods)}


def _worker_outlier(args: tuple[Scenario, int, list[str]]) -> dict:
    sc, seed, sim_methods = args
    f, truth = simulate_archive_style(sc, seed=seed)
    oi, oj = tm.observed_edges(f)
    rng = np.random.default_rng(seed + 777)
    pick = rng.choice(len(oi), size=max(1, int(0.05 * len(oi))), replace=False)
    f_out = f.copy()
    f_out[oi[pick], oj[pick]] *= 20.0
    f_out[oj[pick], oi[pick]] *= 20.0
    return {"scenario": sc.id, "seed": seed, "methods": _eval_sim_case(f_out, truth, sim_methods)}


def _worker_non1d(args: tuple[int, list[str]]) -> dict:
    idx_case, sim_methods = args
    seed = 5000 + idx_case
    rng = np.random.default_rng(seed)
    if idx_case < 10:
        truth = np.cumsum(np.vstack([np.zeros((1, 3)), rng.normal(size=(99, 3))]), axis=0)
        truth -= truth.mean(0)
    else:
        _, truth = simulate_tad_polymer(n=100, noise=0.0, poisson_scale=0, seed=seed)
    d_true = tm.pairwise_dist(truth)
    pairs = np.triu_indices(100, 1)
    d_vec = d_true[pairs]
    d0 = float(np.median(d_vec)) * 0.45
    p_cont = 1.0 / (1.0 + (d_vec / max(d0, 1e-6)) ** 3.0)
    mu = 80.0 * p_cont
    r_disp = 8.0
    counts = rng.negative_binomial(r_disp, r_disp / (r_disp + mu)).astype(np.float64)
    f_nb = np.zeros((100, 100), dtype=np.float64)
    f_nb[pairs[0], pairs[1]] = f_nb[pairs[1], pairs[0]] = counts
    for b in range(99):
        if f_nb[b, b + 1] == 0:
            f_nb[b, b + 1] = f_nb[b + 1, b] = 1.0
    return {"seed": seed, "methods": _eval_sim_case(f_nb, truth, sim_methods)}


def _worker_alpha_misspec(args: tuple[float, Scenario, int, list[str]]) -> tuple[float, dict, dict]:
    a_true, sc, seed, alpha_methods = args
    f_base, truth = simulate_archive_style(sc, seed=seed)
    oi, oj = tm.observed_edges(f_base)
    d_true = tm.pairwise_dist(truth)
    rng = np.random.default_rng(seed + int(round(a_true * 1000)))
    eta = rng.uniform(-sc.noise, sc.noise, size=len(oi))
    f_new = np.zeros_like(f_base)
    vals = (1.0 + eta) * (np.maximum(d_true[oi, oj], 1e-6) ** (-1.0 / a_true))
    f_new[oi, oj] = f_new[oj, oi] = vals
    sc_out, err_out = {}, {}
    for m in alpha_methods:
        xyz, info = solve_cpu_method(f_new, m)
        sc_out[m] = tm.evaluate_prediction(xyz, truth, f_new)["normalized_rmsd"]
        if m in ("ShNeigh2", "TopoRMDS+") and "alpha" in info:
            err_out[m] = abs(info["alpha"] - a_true)
    return a_true, sc_out, err_out


def _worker_shortcut(args: tuple[float, Scenario, int, list[str]]) -> tuple[float, dict]:
    fp, sc, seed, fp_methods = args
    f_base, truth = simulate_archive_style(sc, seed=seed)
    f_fp = f_base.copy()
    if fp > 0:
        ui, vj = np.where(np.triu(f_base == 0, 1))
        long_unobs = np.flatnonzero((vj - ui) >= 15)
        n_add = max(1, int(round(fp * len(tm.observed_edges(f_base)[0]))))
        rng = np.random.default_rng(seed + int(round(fp * 10000)))
        pick = rng.choice(long_unobs, size=min(n_add, len(long_unobs)), replace=False)
        hi_val = float(np.quantile(f_base[f_base > 0], 0.90))
        f_fp[ui[pick], vj[pick]] = f_fp[vj[pick], ui[pick]] = hi_val
    out = {}
    for m in fp_methods:
        xyz, _ = solve_cpu_method(f_fp, m)
        out[m] = tm.evaluate_prediction(xyz, truth, f_fp)["normalized_rmsd"]
    return fp, out


def _ab_labels_from_hic(f: np.ndarray) -> np.ndarray:
    n = f.shape[0]
    exp_by_sep = np.ones(n, dtype=np.float64)
    for g in range(1, n):
        vals = np.diagonal(f, offset=g)
        nz = vals[vals > 0]
        exp_by_sep[g] = float(np.mean(nz)) if len(nz) > 0 else exp_by_sep[g - 1]
    oe = np.ones((n, n), dtype=np.float64)
    for u in range(n):
        for v in range(u + 1, n):
            val = f[u, v] / max(exp_by_sep[v - u], 1e-12)
            oe[u, v] = oe[v, u] = val
    corr = np.nan_to_num(np.corrcoef(oe), nan=0.0)
    _, vecs = np.linalg.eigh(corr)
    return (vecs[:, -1] >= 0).astype(int)


def _knn_ab_purity(xyz: np.ndarray, labels: np.ndarray, k: int = 10) -> tuple[float, float]:
    d = tm.pairwise_dist(xyz)
    np.fill_diagonal(d, np.inf)
    n = len(labels)
    k_eff = min(k, n - 1)
    nn_idx = np.argpartition(d, k_eff, axis=1)[:, :k_eff]
    purities = [float(np.mean(labels[nn_idx[i]] == labels[i])) for i in range(n)]
    pairs = np.triu_indices(n, 1)
    same = labels[pairs[0]] == labels[pairs[1]]
    d_vec = d[pairs]
    intra = float(np.mean(d_vec[same])) if np.any(same) else 1.0
    inter = float(np.mean(d_vec[~same])) if np.any(~same) else 1.0
    return float(np.mean(purities)), inter / max(intra, 1e-12)


def _worker_gm06990_chrom(args: tuple[str, str, list[str]]) -> tuple[dict, dict, dict]:
    res_str, chrom, methods = args
    f_h, f_n, _ = tm.filter_dual_enzyme(
        load_gm06990_matrix("HindIII", res_str, chrom),
        load_gm06990_matrix("NcoI", res_str, chrom),
    )
    n = f_h.shape[0]
    cov_h = 2.0 * len(tm.observed_edges(f_h)[0]) / max(n * (n - 1), 1)
    cov_n = 2.0 * len(tm.observed_edges(f_n)[0]) / max(n * (n - 1), 1)
    f_h_train, hi, hj = tm.holdout_mask(f_h, frac=0.10, seed=2026) if res_str in ("1000k", "500k") else (None, None, None)

    row = {"chrom": chrom, "n_loci": int(n), "cov_hindiii": cov_h, "cov_ncoi": cov_n, "methods": {}}
    overlay_local = {}
    ab_local = {}
    ab_labels = _ab_labels_from_hic(f_n) if res_str == "500k" else None

    for mname in methods:
        xyz_h, info_h, dt_h = timed_run(lambda m=mname: solve_cpu_method(f_h, m))
        xyz_n, _, dt_n = timed_run(lambda m=mname: solve_cpu_method(f_n, m))

        sf_h = tm.evaluate_self_fit(xyz_h, f_h)
        sf_n = tm.evaluate_self_fit(xyz_n, f_n)
        self_h = sf_h["self_dscc"]
        self_n = sf_n["self_dscc"]
        self_mean = 0.5 * (self_h + self_n)

        aligned_n = tm.align(xyz_n, xyz_h)
        h_c = xyz_h - xyz_h.mean(0)
        rmsd = float(np.sqrt(np.mean(np.sum((aligned_n - h_c) ** 2, axis=1))))
        rad_h = float(np.sqrt(np.mean(np.sum(h_c ** 2, axis=1))))
        cross_nrmsd = rmsd / max(rad_h, 1e-30)

        pairs = np.triu_indices(n, 1)
        d_h = np.linalg.norm(h_c[pairs[0]] - h_c[pairs[1]], axis=1)
        n_c = xyz_n - xyz_n.mean(0)
        d_n = np.linalg.norm(n_c[pairs[0]] - n_c[pairs[1]], axis=1)
        cross_dscc = float(spearmanr(d_h, d_n).statistic)

        heldout_dscc = None
        if f_h_train is not None and hi is not None and len(hi) >= 5:
            if mname == "TopoRMDS+" and "alpha" in info_h:
                xyz_tr, _, _ = timed_run(lambda: tm.topormds(f_h_train, alpha=info_h["alpha"], auto_filter=False))
            else:
                xyz_tr, _, _ = timed_run(lambda m=mname: solve_cpu_method(f_h_train, m))
            heldout_dscc = tm.evaluate_hic_fit(xyz_tr, f_h, hi, hj)

        row["methods"][mname] = {
            "cross_nrmsd": cross_nrmsd,
            "cross_dscc": cross_dscc,
            "self_dscc_hindiii": self_h,
            "self_dscc_ncoi": self_n,
            "self_dscc_mean": self_mean,
            "heldout_dscc": heldout_dscc,
            "seconds": 0.5 * (dt_h + dt_n),
        }

        if res_str == "200k" and chrom == "chrX" and mname in ("ShRec3D", "ShNeigh1", "TopoRMDS"):
            overlay_local[mname] = {
                "hindiii": h_c.tolist(),
                "ncoi_aligned": aligned_n.tolist(),
                "cross_nrmsd": cross_nrmsd,
                "cross_dscc": cross_dscc,
            }

        if ab_labels is not None and mname in ("ShRec3D", "ShNeigh1", "TopoRMDS"):
            p5, _ = _knn_ab_purity(xyz_h, ab_labels, k=5)
            p10, ratio = _knn_ab_purity(xyz_h, ab_labels, k=10)
            p20, _ = _knn_ab_purity(xyz_h, ab_labels, k=20)
            ab_local[mname] = {"k5": p5, "k10": p10, "k20": p20, "inter_intra_ratio": ratio}

    return row, overlay_local, ab_local


def _worker_ablation(args: tuple[str, dict, list[tuple[Scenario, int]], list[tuple[str, float, int, int]], list[tuple[str, str, float, int]]]) -> tuple[str, dict]:
    aname, kwargs, main_specs, tad_specs, sp_specs = args

    def _eval_batch(mats):
        vals = []
        for f, truth in mats:
            xyz, _, _ = tm.topormds(f, alpha=1.0, auto_filter=False, **kwargs)
            vals.append(tm.evaluate_prediction(xyz, truth, f)["normalized_rmsd"])
        return float(np.mean(vals))

    main_mats = [simulate_archive_style(sc, seed=sd) for sc, sd in main_specs]
    tad_mats = [simulate_tad_polymer(n=100, noise=nz, poisson_scale=ps, seed=sd) for _, nz, ps, sd in tad_specs]
    sp_mats = [simulate_ultra_sparse(kind=kd, target_cov=tc, noise=0.25, seed=sd) for _, kd, tc, sd in sp_specs]

    outlier_mats = []
    for sc in [Scenario("helixdata2", 50, 0.25), Scenario("helixdata2", 25, 0.25), Scenario("randwalkdata", 50, 0.25), Scenario("randwalkdata2", 25, 0.25)]:
        for seed in range(2026, 2031):
            f, truth = simulate_archive_style(sc, seed=seed)
            oi, oj = tm.observed_edges(f)
            rng = np.random.default_rng(seed + 777)
            pick = rng.choice(len(oi), size=max(1, int(0.05 * len(oi))), replace=False)
            f_out = f.copy()
            f_out[oi[pick], oj[pick]] *= 20.0
            f_out[oj[pick], oi[pick]] *= 20.0
            outlier_mats.append((f_out, truth))

    chroms = [f"chr{k}" for k in range(1, 23)] + ["chrX"]
    gm_vals = []
    for c in chroms:
        fh, fn_m, _ = tm.filter_dual_enzyme(load_gm06990_matrix("HindIII", "1000k", c), load_gm06990_matrix("NcoI", "1000k", c))
        xh, _, _ = tm.topormds(fh, alpha=1.0, auto_filter=False, **kwargs)
        xn, _, _ = tm.topormds(fn_m, alpha=1.0, auto_filter=False, **kwargs)
        an = tm.align(xn, xh)
        hc = xh - xh.mean(0)
        gm_vals.append(float(np.sqrt(np.mean(np.sum((an - hc) ** 2, axis=1))) / np.sqrt(np.mean(np.sum(hc ** 2, axis=1)))))

    return aname, {
        "main_mean": _eval_batch(main_mats),
        "outlier_mean": _eval_batch(outlier_mats),
        "gm06990_1000k_mean": float(np.mean(gm_vals)),
        "tad_mean": _eval_batch(tad_mats),
        "sparse_mean": _eval_batch(sp_mats),
    }


def _worker_sensitivity(args: tuple[str, float, list[tuple[Scenario, int]]]) -> tuple[str, float, float]:
    pname, mult, sens_specs = args
    vals = []
    for sc, sd in sens_specs:
        f, truth = simulate_archive_style(sc, seed=sd)
        xyz, _, _ = tm.topormds(f, alpha=1.0, auto_filter=False, **{pname: mult})
        vals.append(tm.evaluate_prediction(xyz, truth, f)["normalized_rmsd"])
    return pname, mult, float(np.mean(vals))


# ---------------------------------------------------------------------------
# Exp 1: 152 Simulated Benchmarks + Stress Tests
# ---------------------------------------------------------------------------

def _summarize_suite(cases: list[dict], methods: list[str]) -> dict:
    out = {}
    t_vals = [c["methods"]["TopoRMDS"]["normalized_rmsd"] for c in cases]
    raw_ps = []
    for m in methods:
        vals = [c["methods"][m]["normalized_rmsd"] for c in cases]
        secs = [c["methods"][m]["seconds"] for c in cases]
        st = summary_stats(vals)
        st["mean_nrmsd"] = st["mean"]
        st["median_nrmsd"] = st["median"]
        st["mean_seconds"] = float(np.mean(secs))
        st["topormds_wins_vs_m"] = int(sum(1 for tv, mv in zip(t_vals, vals) if tv < mv))
        st["total"] = len(cases)
        p = None if m == "TopoRMDS" else safe_wilcoxon(t_vals, vals)
        st["wilcoxon_p_vs_topormds"] = p
        raw_ps.append(p)
        out[m] = st
    for m, q in zip(methods, bh_fdr(raw_ps)):
        out[m]["bh_q_vs_topormds"] = q
    return out


def _get_main_specs() -> list[tuple[Scenario, int]]:
    main_scenarios = [
        Scenario("helixdata2", 50, 0.0),
        Scenario("helixdata2", 50, 0.25),
        Scenario("helixdata2", 50, 0.50),
        Scenario("helixdata2", 25, 0.0),
        Scenario("helixdata2", 25, 0.25),
        Scenario("helixdata2", 25, 0.50),
        Scenario("randwalkdata", 50, 0.0),
        Scenario("randwalkdata", 50, 0.25),
        Scenario("randwalkdata", 50, 0.50),
        Scenario("randwalkdata2", 25, 0.0),
        Scenario("randwalkdata2", 25, 0.25),
        Scenario("randwalkdata2", 25, 0.50),
        Scenario("helixpois", poisson_scale=12),
        Scenario("helixpois", poisson_scale=80),
        Scenario("randwalkpois", poisson_scale=12),
        Scenario("randwalkpois", poisson_scale=80),
    ]
    specs = []
    for sc in main_scenarios:
        seeds = [1001] if (sc.filename == "helixdata2" and sc.noise == 0.0 and sc.poisson_scale == 0) else list(range(1001, 1006))
        for seed in seeds:
            specs.append((sc, seed))
    return specs


def run_exp1_simulated(workers: int = 8) -> dict:
    print("\n=== Exp 1: Simulated Benchmarks (152 cases) + Stress Tests ===", flush=True)
    sim_methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "W-SMACOF", "TopoRMDS", "TopoRMDS+"]

    main_specs = _get_main_specs()
    tad_specs = [(sn, nz, ps, sd) for sn, nz, ps in [("tad_clean", 0.0, 0), ("tad_noise0.25", 0.25, 0), ("tad_noise0.50", 0.50, 0), ("tad_poisson30", 0.0, 30)] for sd in range(2026, 2031)]
    sp_specs = [(sn, kd, tc, sd) for sn, kd, tc in [("helix_cov0.06", "helix", 0.06), ("helix_cov0.10", "helix", 0.10), ("randwalk_cov0.06", "randwalk", 0.06), ("randwalk_cov0.10", "randwalk", 0.10)] for sd in range(2026, 2031)]
    blind_scenarios = [
        Scenario("helixdata2", 50, 0.25), Scenario("helixdata2", 50, 0.50), Scenario("helixdata2", 25, 0.50),
        Scenario("randwalkdata", 50, 0.25), Scenario("randwalkdata", 50, 0.50), Scenario("randwalkdata2", 25, 0.25),
        Scenario("helixpois", poisson_scale=12), Scenario("randwalkpois", poisson_scale=80),
    ]
    blind_specs = [(sc, sd) for sc in blind_scenarios for sd in range(3001, 3006)]

    out_specs = [(sc, sd, sim_methods) for sc in [Scenario("helixdata2", 50, 0.25), Scenario("helixdata2", 25, 0.25), Scenario("randwalkdata", 50, 0.25), Scenario("randwalkdata2", 25, 0.25)] for sd in range(2026, 2031)]
    nb_specs = [(i, sim_methods) for i in range(20)]

    alphas = [0.5, 0.75, 1.0, 1.25, 1.5]
    alpha_methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "TopoRMDS", "TopoRMDS+"]
    am_specs = [(a, sc, sd, alpha_methods) for a in alphas for sc in (Scenario("helixdata2", 50, 0.25), Scenario("randwalkdata", 50, 0.25)) for sd in range(4001, 4006)]

    fp_rates = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    fp_methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "W-SMACOF", "TopoRMDS"]
    fp_specs = [(fp, sc, sd, fp_methods) for fp in fp_rates for sc in (Scenario("helixdata2", 35, 0.25), Scenario("randwalkdata", 35, 0.25), Scenario("helixdata2", 25, 0.25), Scenario("randwalkdata2", 25, 0.25)) for sd in range(6001, 6006)]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        main_cases = list(ex.map(_worker_main_or_blind, [(sc, sd, sim_methods) for sc, sd in main_specs]))
        tad_cases = list(ex.map(_worker_tad, [(sn, nz, ps, sd, sim_methods) for sn, nz, ps, sd in tad_specs]))
        sparse_cases = list(ex.map(_worker_sparse, [(sn, kd, tc, sd, sim_methods) for sn, kd, tc, sd in sp_specs]))
        blind_cases = list(ex.map(_worker_main_or_blind, [(sc, sd, sim_methods) for sc, sd in blind_specs]))
        outlier_cases = list(ex.map(_worker_outlier, out_specs))
        non1d_cases = list(ex.map(_worker_non1d, nb_specs))
        am_raw = list(ex.map(_worker_alpha_misspec, am_specs))
        fp_raw = list(ex.map(_worker_shortcut, fp_specs))

    all_152 = main_cases + tad_cases + sparse_cases + blind_cases
    main_summary = _summarize_suite(main_cases, sim_methods)
    tad_summary = _summarize_suite(tad_cases, sim_methods)
    sparse_summary = _summarize_suite(sparse_cases, sim_methods)
    blind_summary = _summarize_suite(blind_cases, sim_methods)
    pooled_summary = _summarize_suite(all_152, sim_methods)
    outlier_summary = _summarize_suite(outlier_cases, sim_methods)
    non1d_summary = _summarize_suite(non1d_cases, sim_methods)

    alpha_misspec = {"alphas": alphas, "by_alpha": {}}
    for a in alphas:
        rows_a = [r for r in am_raw if r[0] == a]
        alpha_misspec["by_alpha"][str(a)] = {
            m: {"mean": float(np.mean([r[1][m] for r in rows_a])), "sd": float(np.std([r[1][m] for r in rows_a], ddof=1))}
            for m in alpha_methods
        }
        alpha_misspec["by_alpha"][str(a)]["alpha_mae"] = {
            k: float(np.mean([r[2][k] for r in rows_a if k in r[2]])) for k in ("ShNeigh2", "TopoRMDS+")
        }

    shortcut_stress = {"fp_rates": fp_rates, "by_rate": {}}
    for fp in fp_rates:
        rows_f = [r[1] for r in fp_raw if r[0] == fp]
        shortcut_stress["by_rate"][str(fp)] = {
            m: {"mean": float(np.mean([rf[m] for rf in rows_f])), "sd": float(np.std([rf[m] for rf in rows_f], ddof=1))}
            for m in fp_methods
        }

    print("  Main 72 mean:", {m: round(main_summary[m]["mean_nrmsd"], 4) for m in sim_methods}, flush=True)
    print("  TAD 20 mean: ", {m: round(tad_summary[m]["mean_nrmsd"], 4) for m in sim_methods}, flush=True)
    print("  Pooled 152:  ", {m: round(pooled_summary[m]["mean_nrmsd"], 4) for m in sim_methods}, flush=True)
    print("  Outlier 20:  ", {m: round(outlier_summary[m]["mean_nrmsd"], 4) for m in sim_methods}, flush=True)
    print("  Non-1/d 20:  ", {m: round(non1d_summary[m]["mean_nrmsd"], 4) for m in sim_methods}, flush=True)

    return {
        "main_summary": main_summary,
        "tad_summary": tad_summary,
        "sparse_summary": sparse_summary,
        "blind_summary": blind_summary,
        "pooled_summary": pooled_summary,
        "outlier_summary": outlier_summary,
        "non1d_summary": non1d_summary,
        "alpha_misspec": alpha_misspec,
        "shortcut_stress": shortcut_stress,
        "main_cases": main_cases,
        "tad_cases": tad_cases,
        "sparse_cases": sparse_cases,
        "blind_cases": blind_cases,
    }


# ---------------------------------------------------------------------------
# Exp 2: Real Dual-Enzyme GM06990 (23 chromosomes x 3 resolutions, ALL 5 methods)
# ---------------------------------------------------------------------------

def run_exp2_gm06990(workers: int = 8) -> dict:
    print("\n=== Exp 2: GM06990 23 Chromosomes (1000k/500k/200k, ALL 5 methods + Self-Fit) ===", flush=True)
    chroms = [f"chr{k}" for k in range(1, 23)] + ["chrX"]
    methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "TopoRMDS", "TopoRMDS+"]
    res_results = {}
    chrx_200k_coords = {}
    ab_compartment_500k = {}

    for res_str in ("1000k", "500k", "200k"):
        print(f"  Running GM06990 {res_str} across 23 chromosomes...", flush=True)
        with ProcessPoolExecutor(max_workers=workers) as ex:
            done = list(ex.map(_worker_gm06990_chrom, [(res_str, ch, methods) for ch in chroms]))

        rows = [d[0] for d in done]
        for _, ov, _ in done:
            chrx_200k_coords.update(ov)

        if res_str == "500k":
            for mname in ("ShRec3D", "ShNeigh1", "TopoRMDS"):
                k10s = [d[2][mname]["k10"] for d in done]
                ab_compartment_500k[mname] = {
                    "k5_mean": float(np.mean([d[2][mname]["k5"] for d in done])),
                    "k10_mean": float(np.mean(k10s)),
                    "k20_mean": float(np.mean([d[2][mname]["k20"] for d in done])),
                    "inter_intra_mean": float(np.mean([d[2][mname]["inter_intra_ratio"] for d in done])),
                    "k10_values": k10s,
                }
            t_k10 = ab_compartment_500k["TopoRMDS"]["k10_values"]
            for mname in ("ShRec3D", "ShNeigh1"):
                ab_compartment_500k[mname]["p_k10_vs_topormds"] = safe_wilcoxon(t_k10, ab_compartment_500k[mname]["k10_values"])

        summary = {}
        t_cn = [r["methods"]["TopoRMDS"]["cross_nrmsd"] for r in rows]
        t_cd = [r["methods"]["TopoRMDS"]["cross_dscc"] for r in rows]
        t_sf = [r["methods"]["TopoRMDS"]["self_dscc_mean"] for r in rows]
        p_cn_list, p_sf_list = [], []
        for mname in methods:
            cn = [r["methods"][mname]["cross_nrmsd"] for r in rows]
            cd = [r["methods"][mname]["cross_dscc"] for r in rows]
            sf_h = [r["methods"][mname]["self_dscc_hindiii"] for r in rows]
            sf_n = [r["methods"][mname]["self_dscc_ncoi"] for r in rows]
            sf_m = [r["methods"][mname]["self_dscc_mean"] for r in rows]
            hd = [r["methods"][mname]["heldout_dscc"] for r in rows if r["methods"][mname]["heldout_dscc"] is not None]
            secs = [r["methods"][mname]["seconds"] for r in rows]
            p_cn = None if mname == "TopoRMDS" else safe_wilcoxon(t_cn, cn)
            p_sf = None if mname == "TopoRMDS" else safe_wilcoxon(t_sf, sf_m)
            p_cn_list.append(p_cn)
            p_sf_list.append(p_sf)
            summary[mname] = {
                "mean_cross_nrmsd": float(np.mean(cn)),
                "sd_cross_nrmsd": float(np.std(cn, ddof=1)),
                "median_cross_nrmsd": float(np.median(cn)),
                "mean_cross_dscc": float(np.mean(cd)),
                "mean_self_dscc_hindiii": float(np.mean(sf_h)),
                "sd_self_dscc_hindiii": float(np.std(sf_h, ddof=1)),
                "mean_self_dscc_ncoi": float(np.mean(sf_n)),
                "mean_self_dscc": float(np.mean(sf_m)),
                "sd_self_dscc": float(np.std(sf_m, ddof=1)),
                "mean_heldout_dscc": float(np.mean(hd)) if hd else None,
                "mean_seconds": float(np.mean(secs)),
                "wilcoxon_p_nrmsd_vs_topormds": p_cn,
                "wilcoxon_p_dscc_vs_topormds": None if mname == "TopoRMDS" else safe_wilcoxon(t_cd, cd),
                "wilcoxon_p_self_vs_topormds": p_sf,
            }
        for mname, q_cn, q_sf in zip(methods, bh_fdr(p_cn_list), bh_fdr(p_sf_list)):
            summary[mname]["bh_q_nrmsd_vs_topormds"] = q_cn
            summary[mname]["bh_q_self_vs_topormds"] = q_sf

        print(
            f"  GM06990 {res_str}: "
            + " | ".join(
                f"{m}: cross={summary[m]['mean_cross_nrmsd']:.4f}, self={summary[m]['mean_self_dscc']:.4f}"
                for m in methods
            ),
            flush=True,
        )
        res_results[res_str] = {"summary": summary, "chromosomes": rows}

    return {"resolutions": res_results, "chrx_200k_overlay": chrx_200k_coords, "ab_compartment_500k": ab_compartment_500k}


# ---------------------------------------------------------------------------
# Exp 3: Bintu et al. (2018) 3D-FISH + Distance-Stratified + 30 Single Cells
# ---------------------------------------------------------------------------

def run_exp3_bintu_fish(gnn_runner=None) -> dict:
    print("\n=== Exp 3: Real 3D-FISH Microscopy (Bintu et al. 2018) ===", flush=True)
    methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "TopoRMDS", "TopoRMDS+"]
    all_methods = methods + (["HiC-GNN", "GAT-HiC"] if gnn_runner is not None else [])

    ensemble_res = {}
    sc_cases = []
    sc_gallery = None

    for cl in ("IMR90", "A549", "HCT116"):
        all_cells, complete_cells = load_bintu_fish(cl)
        n = 65
        diffs = all_cells[:, :, None, :] - all_cells[:, None, :, :]
        dists = np.sqrt(np.sum(diffs * diffs, axis=-1))
        valid = np.isfinite(dists)
        p_mat = np.zeros((n, n), dtype=np.float64)
        d_med_true = np.zeros((n, n), dtype=np.float64)
        for u in range(n):
            for v in range(u + 1, n):
                vals = dists[valid[:, u, v], u, v]
                if len(vals) > 0:
                    p_mat[u, v] = p_mat[v, u] = float(np.mean(vals <= 250.0))
                    d_med_true[u, v] = d_med_true[v, u] = float(np.median(vals))
        for b in range(n - 1):
            if p_mat[b, b + 1] == 0:
                p_mat[b, b + 1] = p_mat[b + 1, b] = 1e-4

        pairs = np.triu_indices(n, 1)
        seps = pairs[1] - pairs[0]
        d_true_vec = d_med_true[pairs]
        d_null = seps.astype(np.float64)

        cl_ens = {
            "n_cells": int(all_cells.shape[0]),
            "n_complete": len(complete_cells),
            "decay_null": {
                "all": float(spearmanr(d_null, d_true_vec).statistic),
                "short_1_5": float(spearmanr(d_null[seps <= 5], d_true_vec[seps <= 5]).statistic),
                "med_6_20": float(spearmanr(d_null[(seps >= 6) & (seps <= 20)], d_true_vec[(seps >= 6) & (seps <= 20)]).statistic),
                "long_21_64": float(spearmanr(d_null[seps >= 21], d_true_vec[seps >= 21]).statistic),
            },
            "methods": {},
        }
        for mname in all_methods:
            if mname in ("HiC-GNN", "GAT-HiC"):
                xyz, dt = gnn_runner(p_mat, mname)
            else:
                xyz, _, dt = timed_run(lambda m=mname: solve_cpu_method(p_mat, m))
            d_pred_vec = np.linalg.norm(xyz[pairs[0]] - xyz[pairs[1]], axis=1)
            cl_ens["methods"][mname] = {
                "fish_dscc": float(spearmanr(d_pred_vec, d_true_vec).statistic),
                "fish_pcc": float(pearsonr(d_pred_vec, d_true_vec).statistic),
                "short_1_5": float(spearmanr(d_pred_vec[seps <= 5], d_true_vec[seps <= 5]).statistic),
                "med_6_20": float(spearmanr(d_pred_vec[(seps >= 6) & (seps <= 20)], d_true_vec[(seps >= 6) & (seps <= 20)]).statistic),
                "long_21_64": float(spearmanr(d_pred_vec[seps >= 21], d_true_vec[seps >= 21]).statistic),
                "seconds": dt,
            }
        ensemble_res[cl] = cl_ens
        print(f"  Ensemble {cl:6s}: " + " | ".join(f"{m}={cl_ens['methods'][m]['fish_dscc']:.4f}" for m in all_methods), flush=True)

        rng = np.random.default_rng(2026 + len(sc_cases))
        chosen_idx = rng.choice(len(complete_cells), size=min(10, len(complete_cells)), replace=False)
        for idx_c in chosen_idx:
            truth = complete_cells[idx_c] - complete_cells[idx_c].mean(0)
            d_true = tm.pairwise_dist(truth)
            med_d = float(np.median(d_true[pairs]))
            d_norm = d_true / max(med_d, 1e-12)
            f_sc = np.zeros((n, n), dtype=np.float64)
            counts = rng.poisson(12.0 / np.maximum(d_norm[pairs], 0.1)).astype(np.float64)
            f_sc[pairs[0], pairs[1]] = f_sc[pairs[1], pairs[0]] = counts
            for b in range(n - 1):
                if f_sc[b, b + 1] == 0:
                    f_sc[b, b + 1] = f_sc[b + 1, b] = 1.0
            cov = 2.0 * len(tm.observed_edges(f_sc)[0]) / (n * (n - 1))

            m_res = {}
            preds_sc = {}
            for mname in all_methods:
                if mname in ("HiC-GNN", "GAT-HiC"):
                    xyz, dt = gnn_runner(f_sc, mname)
                else:
                    xyz, _, dt = timed_run(lambda m=mname: solve_cpu_method(f_sc, m))
                ev = tm.evaluate_prediction(xyz, truth, f_sc)
                ev["seconds"] = dt
                m_res[mname] = ev
                preds_sc[mname] = xyz
            sc_cases.append({"cell_line": cl, "coverage": cov, "methods": m_res})
            if sc_gallery is None and cl == "IMR90":
                sc_gallery = {
                    "truth": truth.tolist(),
                    "ShNeigh1": tm.align(preds_sc["ShNeigh1"], truth).tolist(),
                    "TopoRMDS": tm.align(preds_sc["TopoRMDS"], truth).tolist(),
                    "sn1_nrmsd": m_res["ShNeigh1"]["normalized_rmsd"],
                    "topo_nrmsd": m_res["TopoRMDS"]["normalized_rmsd"],
                }

    gnn_source = "unified_live" if gnn_runner is not None else "none"
    colab_path = BASE_DIR / "colab_tierA_results.json"
    if gnn_runner is None and colab_path.exists():
        colab = json.loads(colab_path.read_text(encoding="utf-8"))
        ens_c = colab.get("expA2_bintu_gnn", {}).get("ensemble", {})
        sc_c = colab.get("expA2_bintu_gnn", {}).get("single_cell_cases", [])
        if ens_c and len(sc_c) == len(sc_cases):
            for cl in ("IMR90", "A549", "HCT116"):
                for mname in ("HiC-GNN", "GAT-HiC"):
                    ensemble_res[cl]["methods"][mname] = ens_c[cl]["methods"][mname]
            for i in range(len(sc_cases)):
                for mname in ("HiC-GNN", "GAT-HiC"):
                    sc_cases[i]["methods"][mname] = sc_c[i]["methods"][mname]
            all_methods = methods + ["HiC-GNN", "GAT-HiC"]
            gnn_source = "prior_colab_pending_unified_rerun"

    sc_summary = {}
    t_vals = [c["methods"]["TopoRMDS"]["normalized_rmsd"] for c in sc_cases]
    raw_ps = []
    for mname in all_methods:
        vals = [c["methods"][mname]["normalized_rmsd"] for c in sc_cases]
        st = summary_stats(vals)
        p = None if mname == "TopoRMDS" else safe_wilcoxon(t_vals, vals)
        raw_ps.append(p)
        sc_summary[mname] = {
            "mean_nrmsd": st["mean"],
            "sd_nrmsd": st["sd"],
            "median_nrmsd": st["median"],
            "wilcoxon_p_vs_topormds": p,
        }
    for mname, q in zip(all_methods, bh_fdr(raw_ps)):
        sc_summary[mname]["bh_q_vs_topormds"] = q

    print("  30 single-cell chr21 median nRMSD:", {k: round(v["median_nrmsd"], 4) for k, v in sc_summary.items()}, flush=True)
    return {"ensemble": ensemble_res, "single_cell_summary": sc_summary, "single_cell_cases": sc_cases, "gallery": sc_gallery, "gnn_source": gnn_source}


# ---------------------------------------------------------------------------
# Exp 4: GM12878 Multi-Resolution 10% Held-Out Edge dSCC
# ---------------------------------------------------------------------------

def run_exp4_gm12878(gnn_ma_runner=None) -> dict:
    print("\n=== Exp 4: Real GM12878 Multi-Resolution Hi-C ===", flush=True)
    methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "TopoRMDS", "TopoRMDS+"]
    targets = [
        ("1mb", "chr4"), ("1mb", "chr18"),
        ("500kb", "chr4"), ("500kb", "chr18"),
        ("250kb", "chr4"), ("250kb", "chr18"),
        ("1mb", "chr19"), ("500kb", "chr19"),
    ]
    records = []
    for res_str, chrom in targets:
        fname = (
            f"GM12878_{res_str}_chr19_list.txt"
            if chrom == "chr19"
            else (f"{chrom}_1mb_RAWobserved.txt" if res_str == "1mb" else f"{chrom}_{res_str}.RAWobserved.txt")
        )
        fpath = DATA_DIR / "GM12878" / res_str / fname
        if not fpath.exists():
            continue
        f_raw = load_gm12878_matrix(res_str, chrom)
        f_clean, _ = tm.filter_loci(f_raw)
        n = f_clean.shape[0]
        cov = 2.0 * len(tm.observed_edges(f_clean)[0]) / max(n * (n - 1), 1)
        f_train, hi, hj = tm.holdout_mask(f_clean, frac=0.10, seed=2026)

        row = {"resolution": res_str, "chrom": chrom, "n_loci": int(n), "coverage": cov, "methods": {}}
        for mname in methods:
            xyz_full, info_full, dt_full = timed_run(lambda m=mname: solve_cpu_method(f_clean, m))
            obs_dscc = tm.evaluate_hic_fit(xyz_full, f_clean)
            if mname == "TopoRMDS+" and "alpha" in info_full:
                xyz_tr, _, _ = timed_run(lambda: tm.topormds(f_train, alpha=info_full["alpha"], auto_filter=False))
            else:
                xyz_tr, _, _ = timed_run(lambda m=mname: solve_cpu_method(f_train, m))
            hold_dscc = tm.evaluate_hic_fit(xyz_tr, f_clean, hi, hj)
            row["methods"][mname] = {"obs_dscc": obs_dscc, "heldout_dscc": hold_dscc, "seconds": dt_full}

        if gnn_ma_runner is not None and chrom in ("chr4", "chr18", "chr19"):
            for gname in ("HiC-GNN", "GAT-HiC"):
                xyz_tr, dt_g = gnn_ma_runner(f_train, gname)
                hold_g = tm.evaluate_hic_fit(xyz_tr, f_clean, hi, hj)
                row["methods"][gname] = {"obs_dscc": None, "heldout_dscc": hold_g, "seconds": dt_g, "mask_aware": True}

        records.append(row)
        print(f"  GM12878 {chrom:5s} {res_str:5s} (N={n:3d}): " + " | ".join(f"{m}={row['methods'][m]['heldout_dscc']:.4f}" for m in row["methods"]), flush=True)

    gnn_source = "unified_live" if gnn_ma_runner is not None else "none"
    ma_path = BASE_DIR / "mask_aware_gnn_results.json"
    if gnn_ma_runner is None and ma_path.exists():
        ma_list = json.loads(ma_path.read_text(encoding="utf-8"))
        ma_map = {(r["resolution"], r["chrom"]): r for r in ma_list}
        rec_map = {(r["resolution"], r["chrom"]): r for r in records}
        for (res_str, chrom), ma_rec in ma_map.items():
            if (res_str, chrom) in rec_map:
                rec = rec_map[(res_str, chrom)]
                rec["methods"]["HiC-GNN"] = {
                    "obs_dscc": ma_rec["methods"]["HiC-GNN_MaskAware"]["train_dscc"],
                    "heldout_dscc": ma_rec["methods"]["HiC-GNN_MaskAware"]["heldout_dscc"],
                    "seconds": ma_rec["methods"]["HiC-GNN_MaskAware"]["seconds"],
                    "mask_aware": True,
                }
                rec["methods"]["GAT-HiC"] = {
                    "obs_dscc": ma_rec["methods"]["GAT-HiC_MaskAware"]["train_dscc"],
                    "heldout_dscc": ma_rec["methods"]["GAT-HiC_MaskAware"]["heldout_dscc"],
                    "seconds": ma_rec["methods"]["GAT-HiC_MaskAware"]["seconds"],
                    "mask_aware": True,
                }
        gnn_source = "prior_colab_pending_unified_rerun"

    return {"records": records, "gnn_source": gnn_source}


# ---------------------------------------------------------------------------
# Exp 5: Ablation, Sensitivity, MM Convergence, Scalability
# ---------------------------------------------------------------------------

def run_exp5_ablation_and_scale(workers: int = 8) -> dict:
    print("\n=== Exp 5: Ablation, Sensitivity, Convergence & Scalability ===", flush=True)
    main_specs = _get_main_specs()
    tad_specs = [(sn, nz, ps, sd) for sn, nz, ps in [("tad_clean", 0.0, 0), ("tad_noise0.25", 0.25, 0), ("tad_noise0.50", 0.50, 0), ("tad_poisson30", 0.0, 30)] for sd in range(2026, 2031)]
    sp_specs = [(sn, kd, tc, sd) for sn, kd, tc in [("helix_cov0.06", "helix", 0.06), ("helix_cov0.10", "helix", 0.10), ("randwalk_cov0.06", "randwalk", 0.06), ("randwalk_cov0.10", "randwalk", 0.10)] for sd in range(2026, 2031)]

    ablation_configs = {
        "Full TopoRMDS": {},
        "w/o InvVar": {"use_inv_var": False},
        "w/o Cauchy": {"use_cauchy": False},
        "w/o SoftPath": {"use_soft_path": False},
        "w/o Repulsion": {"use_repulsion": False},
        "w/o TopoLap (Gauss)": {"use_topo_lap": False},
    }

    sens_ids = {"helixdata2_k50_noise0.5", "randwalkdata_k50_noise0.25", "randwalkdata2_k25_noise0.25", "randwalkpois_count80"}
    sens_specs = [(sc, sd) for sc, sd in main_specs if sc.id in sens_ids]

    shortcut2_mats = []
    for sc in [Scenario("helixdata2", 50, 0.25), Scenario("helixdata2", 25, 0.25), Scenario("randwalkdata", 50, 0.25), Scenario("randwalkdata2", 25, 0.25)]:
        for sd in range(2026, 2031):
            f_base, truth = simulate_archive_style(sc, seed=sd)
            oi, _ = tm.observed_edges(f_base)
            ui, vj = np.where(np.triu(f_base == 0, 1))
            long_unobs = np.flatnonzero((vj - ui) >= 15)
            n_add = max(1, int(round(0.02 * len(oi))))
            rng_sc = np.random.default_rng(sd + 200)
            pick = rng_sc.choice(long_unobs, size=min(n_add, len(long_unobs)), replace=False)
            f_fp = f_base.copy()
            hi_val = float(np.quantile(f_base[f_base > 0], 0.90))
            f_fp[ui[pick], vj[pick]] = f_fp[vj[pick], ui[pick]] = hi_val
            shortcut2_mats.append((f_fp, truth))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        abl_res = list(ex.map(_worker_ablation, [(an, kw, main_specs, tad_specs, sp_specs) for an, kw in ablation_configs.items()]))
        sens_res = list(ex.map(_worker_sensitivity, [(pn, mult, sens_specs) for pn in ("rho_scale", "tau_scale", "gamma_scale") for mult in (0.5, 0.75, 1.0, 1.25, 1.5)]))

    ablation_out = {an: val for an, val in abl_res}
    for an, val in ablation_out.items():
        print(f"  Ablation {an:20s}: main={val['main_mean']:.4f}, outlier={val['outlier_mean']:.4f}, gm1000k={val['gm06990_1000k_mean']:.4f}", flush=True)

    sensitivity_out: dict = {pn: {} for pn in ("rho_scale", "tau_scale", "gamma_scale", "tau_scale_shortcut2pct")}
    for pn, mult, val in sens_res:
        sensitivity_out[pn][str(mult)] = val
    for mult in (0.5, 0.75, 1.0, 1.25, 1.5):
        vals_sc = [tm.evaluate_prediction(tm.topormds(f_fp, alpha=1.0, auto_filter=False, tau_scale=mult)[0], truth, f_fp)["normalized_rmsd"] for f_fp, truth in shortcut2_mats]
        sensitivity_out["tau_scale_shortcut2pct"][str(mult)] = float(np.mean(vals_sc))

    # Monotonic MM Convergence trace on GM06990 chr10 1000k (Classical MDS Init vs 5 Random Starts)
    fh_c10, _, _ = tm.filter_dual_enzyme(load_gm06990_matrix("HindIII", "1000k", "chr10"), load_gm06990_matrix("NcoI", "1000k", "chr10"))
    i10, j10, _, d10, _, _ = tm.normalize_observed(fh_c10, alpha=1.0)
    n10 = fh_c10.shape[0]
    w10 = 1.0 / (d10 ** 2 + 0.05)
    w10 /= float(w10.sum())
    _, lap10 = tm.build_topo_laplacian_sparse(fh_c10)
    rho_lap10 = 0.01 * lap10

    def _trace_mm(x_init: np.ndarray, n_iters: int = 60) -> list[float]:
        x = x_init.copy()
        objs = []
        for _ in range(n_iters + 1):
            pred = np.linalg.norm(x[i10] - x[j10], axis=1)
            stress = 0.5 * float(np.sum(w10 * (pred - d10) ** 2))
            reg = float(np.sum(x * (rho_lap10 @ x)))
            objs.append(stress + reg)
            x = tm._guttman_step_unified(x, i10, j10, w10, d10, rho_lap10, use_cg=False)
        return objs

    cmds_trace = _trace_mm(tm._init_classical_mds(fh_c10, i10, j10, alpha=1.0))
    rand_traces = []
    for rseed in range(5):
        xr = np.random.default_rng(900 + rseed).normal(size=(n10, 3))
        xr -= xr.mean(0)
        rand_traces.append(_trace_mm(xr))

    # Scalability benchmark N = 100 -> 2500 (strictly sequential single-thread!)
    scalability_out = []
    for n_sz in (100, 300, 500, 1000, 1500, 2500):
        rng = np.random.default_rng(42 + n_sz)
        t = np.linspace(0, 10 * np.pi, n_sz)
        x_syn = np.column_stack([np.sin(t), np.cos(t), t / 10.0])
        f_syn = np.zeros((n_sz, n_sz), dtype=np.float64)
        for off in range(1, min(26, n_sz)):
            u = np.arange(n_sz - off)
            v = u + off
            d_uv = np.linalg.norm(x_syn[u] - x_syn[v], axis=1)
            w_uv = (1.0 + rng.uniform(-0.2, 0.2, len(u))) / np.maximum(d_uv, 0.05)
            f_syn[u, v] = f_syn[v, u] = w_uv

        row_t: dict = {"N": n_sz}
        _, _, row_t["ShRec3D"] = timed_run(lambda: tm.shrec3d(f_syn))
        _, _, row_t["ShNeigh1"] = timed_run(lambda: tm.shneigh(f_syn, mode=1, filter_low_degree=False))
        row_t["ShNeigh2"] = timed_run(lambda: tm.shneigh(f_syn, mode=2, filter_low_degree=False))[2] if n_sz <= 500 else None
        _, _, row_t["TopoRMDS"] = timed_run(lambda: tm.topormds(f_syn, alpha=1.0, auto_filter=False))
        scalability_out.append(row_t)
        print(f"  Scale N={n_sz:4d}: ShRec3D={row_t['ShRec3D']:.3f}s, SN1={row_t['ShNeigh1']:.3f}s, TopoRMDS={row_t['TopoRMDS']:.3f}s", flush=True)

    return {
        "ablation": ablation_out,
        "sensitivity": sensitivity_out,
        "convergence": {"cmds_trace": cmds_trace, "rand_traces": rand_traces},
        "scalability": scalability_out,
    }


def collect_hardware_metadata() -> dict:
    meta = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gpu": None,
    }
    try:
        import torch  # type: ignore
        meta["torch"] = torch.__version__
        if torch.cuda.is_available():
            meta["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return meta


def main():
    parser = argparse.ArgumentParser(description="Run unified TopoRMDS benchmark suite.")
    parser.add_argument("--skip-gnn", action="store_true", help="Skip live PyTorch GNN training (CPU-only run).")
    parser.add_argument("--workers", type=int, default=min(10, os.cpu_count() or 1), help="Worker processes.")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "unified_results.json", help="Output JSON path.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    hw = collect_hardware_metadata()
    print("Hardware:", hw, flush=True)

    exp1 = run_exp1_simulated(workers=args.workers)
    exp2 = run_exp2_gm06990(workers=args.workers)
    exp3 = run_exp3_bintu_fish(gnn_runner=None)
    exp4 = run_exp4_gm12878(gnn_ma_runner=None)
    exp5 = run_exp5_ablation_and_scale(workers=args.workers)

    results = {
        "hardware": hw,
        "exp1_simulated": exp1,
        "exp2_gm06990": exp2,
        "exp3_bintu_fish": exp3,
        "exp4_gm12878": exp4,
        "exp5_ablation_and_scale": exp5,
        "total_runtime_seconds": time.perf_counter() - t0,
    }
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n=== ALL UNIFIED EXPERIMENTS COMPLETED in {results['total_runtime_seconds']:.1f}s -> {args.output} ===", flush=True)


if __name__ == "__main__":
    main()
