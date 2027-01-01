"""Supplementary experiments for the IEEE TCBB revision of TopoRMDS.

Reuses the exact datasets, preprocessing, and random seeds of unified_results.json to add:
  1. Safeguard parity check (sufficient-decrease rule + SPD ridge delta=1e-8) vs unified_results.json
  2. PASTIS-PM2 (Varoquaux et al., 2014) baseline across Exp 1 simulations (Standard 72, TAD 20,
     Ultra-Sparse 20, 5% Outliers 20, Non-1/d Sigmoid+NB 20)
  3. PASTIS-PM2 & W-SMACOF + strictly leak-free TopoRMDS+ held-out dSCC across GM12878 (23 chroms x
     1000k/500k/250k ICE + 1000k RAW, plus 500k cross-enzyme A/B compartment purity)
  4. PASTIS-PM2 & W-SMACOF on Bintu et al. (2018) 3D-FISH (3 ensemble lines + 30 single cells)
  5. PASTIS-PM2, W-SMACOF, and leak-free TopoRMDS+ on GM12878 3x3 multi-resolution grid
  6. Expanded component ablation on GM12878 250 kb (23 chroms) and Bintu 3D-FISH (ensemble + 30 SC)

Does NOT overwrite unified_results.json. Saves output to tcbb_additions_results.json.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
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
from scipy.stats import spearmanr

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import topormds as tm
import run_unified_benchmark as rub
from simulators import Scenario, simulate_archive_style, simulate_tad_polymer, simulate_ultra_sparse


def _run_pastis(f: np.ndarray) -> tuple[np.ndarray, dict, float]:
    n = f.shape[0]
    pm1 = 50 if n > 1200 else (60 if n > 500 else 100)
    pm2 = 70 if n > 1200 else (80 if n > 500 else 150)
    t0 = time.perf_counter()
    xyz, info = tm.pastis_pm2(f, max_iter_pm1=pm1, max_iter_pm2=pm2)
    return xyz, info, time.perf_counter() - t0


def _run_w_smacof(f: np.ndarray) -> tuple[np.ndarray, dict, float]:
    t0 = time.perf_counter()
    xyz, _, info = tm.topormds(
        f,
        alpha=1.0,
        auto_filter=False,
        use_inv_var=True,
        use_cauchy=False,
        use_repulsion=False,
    )
    return xyz, info, time.perf_counter() - t0


def _signed_bh_table(topo_vals: list[float], by_method: dict[str, list[float]], higher_is_better: bool = False) -> dict:
    """Compute two-sided Wilcoxon p, BH-FDR q, and explicit direction flag vs TopoRMDS."""
    methods = list(by_method.keys())
    raw_ps: list[float | None] = []
    out: dict[str, dict] = {}
    t_arr = np.asarray(topo_vals, dtype=np.float64)
    for m in methods:
        if m == "TopoRMDS":
            raw_ps.append(None)
            out[m] = {"p": None, "q": None, "direction": "ref", "wins_for_topormds": 0, "total": len(t_arr)}
            continue
        m_arr = np.asarray(by_method[m], dtype=np.float64)
        p = rub.safe_wilcoxon(topo_vals, by_method[m])
        raw_ps.append(p)
        if higher_is_better:
            wins = int(np.sum(t_arr > m_arr))
            t_better = float(np.mean(t_arr)) > float(np.mean(m_arr))
        else:
            wins = int(np.sum(t_arr < m_arr))
            t_better = float(np.mean(t_arr)) < float(np.mean(m_arr))
        out[m] = {
            "p": p,
            "q": None,
            "direction": "TopoRMDS_better" if t_better else "competitor_better",
            "wins_for_topormds": wins,
            "total": int(len(t_arr)),
        }
    for m, q in zip(methods, rub.bh_fdr(raw_ps)):
        out[m]["q"] = q
    return out


# ---------------------------------------------------------------------------
# 1. Safeguard Parity Check
# ---------------------------------------------------------------------------

def run_safeguard_parity(unified: dict) -> dict:
    print("\n=== [1/6] Safeguard Parity Check (eta_sd=1e-4, delta=1e-8) ===", flush=True)
    main_specs = rub._get_main_specs()
    main_cases_ref = unified["exp1_simulated"]["main_cases"]
    max_diff_main = 0.0
    total_viols = 0
    total_fallbacks = 0
    new_main_vals = []
    for (sc, sd), ref_c in zip(main_specs, main_cases_ref):
        f, truth = simulate_archive_style(sc, seed=sd)
        xyz, _, info = tm.topormds(f, alpha=1.0, auto_filter=False)
        nrmsd = tm.evaluate_prediction(xyz, truth, f)["normalized_rmsd"]
        ref_val = ref_c["methods"]["TopoRMDS"]["normalized_rmsd"]
        max_diff_main = max(max_diff_main, abs(nrmsd - ref_val))
        total_viols += int(info["mono_violations"])
        total_fallbacks += int(info["prox_fallbacks"])
        new_main_vals.append(nrmsd)

    # 5% outlier suite parity
    out_vals = []
    for sc in [Scenario("helixdata2", 50, 0.25), Scenario("helixdata2", 25, 0.25), Scenario("randwalkdata", 50, 0.25), Scenario("randwalkdata2", 25, 0.25)]:
        for seed in range(2026, 2031):
            f, truth = simulate_archive_style(sc, seed=seed)
            oi, oj = tm.observed_edges(f)
            rng = np.random.default_rng(seed + 777)
            pick = rng.choice(len(oi), size=max(1, int(0.05 * len(oi))), replace=False)
            f_out = f.copy()
            f_out[oi[pick], oj[pick]] *= 20.0
            f_out[oj[pick], oi[pick]] *= 20.0
            xyz, _, info = tm.topormds(f_out, alpha=1.0, auto_filter=False)
            out_vals.append(tm.evaluate_prediction(xyz, truth, f_out)["normalized_rmsd"])
            total_viols += int(info["mono_violations"])
            total_fallbacks += int(info["prox_fallbacks"])

    # GM12878 chr10 1000k convergence check (CMDS + 5 random starts)
    fm_c10, _, _ = tm.filter_dual_enzyme(
        rub.load_gm12878_dual_matrix("MboI", "1000k", "chr10"),
        rub.load_gm12878_dual_matrix("DpnII", "1000k", "chr10"),
    )
    n10 = fm_c10.shape[0]
    _, _, info_cmds = tm.topormds(fm_c10, alpha=1.0, auto_filter=False, max_iter=60, return_trace=True)
    rand_viols = 0
    rand_fb = 0
    for rseed in range(5):
        xr = np.random.default_rng(900 + rseed).normal(size=(n10, 3))
        xr -= xr.mean(0)
        _, _, info_r = tm.topormds(fm_c10, alpha=1.0, auto_filter=False, max_iter=60, return_trace=True, x_init=xr)
        rand_viols += int(info_r["mono_violations"])
        rand_fb += int(info_r["prox_fallbacks"])

    ref_main_mean = float(unified["exp1_simulated"]["main_summary"]["TopoRMDS"]["mean"])
    ref_out_mean = float(unified["exp1_simulated"]["outlier_summary"]["TopoRMDS"]["mean"])
    out = {
        "main72_new_mean": float(np.mean(new_main_vals)),
        "main72_ref_mean": ref_main_mean,
        "main72_abs_mean_diff": abs(float(np.mean(new_main_vals)) - ref_main_mean),
        "main72_max_case_diff": float(max_diff_main),
        "outlier20_new_mean": float(np.mean(out_vals)),
        "outlier20_ref_mean": ref_out_mean,
        "outlier20_abs_mean_diff": abs(float(np.mean(out_vals)) - ref_out_mean),
        "sim_total_mono_violations": total_viols,
        "sim_total_prox_fallbacks": total_fallbacks,
        "chr10_cmds_final": float(info_cmds["final_obj"]),
        "chr10_cmds_viols": int(info_cmds["mono_violations"]),
        "chr10_cmds_fallbacks": int(info_cmds["prox_fallbacks"]),
        "chr10_rand_viols": rand_viols,
        "chr10_rand_fallbacks": rand_fb,
    }
    print(f"  Main72 mean: new={out['main72_new_mean']:.6f} vs ref={ref_main_mean:.6f} (diff={out['main72_abs_mean_diff']:.2e}, max_case={max_diff_main:.2e})", flush=True)
    print(f"  Outlier20 mean: new={out['outlier20_new_mean']:.6f} vs ref={ref_out_mean:.6f} (diff={out['outlier20_abs_mean_diff']:.2e})", flush=True)
    print(f"  Monotone violations: sim={total_viols}, chr10_cmds={info_cmds['mono_violations']}, chr10_rand={rand_viols} | fallbacks: sim={total_fallbacks}, cmds={info_cmds['prox_fallbacks']}, rand={rand_fb}", flush=True)
    return out


# ---------------------------------------------------------------------------
# 2. PASTIS-PM2 on Exp 1 Simulations (with TopoRMDS paired comparison)
# ---------------------------------------------------------------------------

def _worker_pastis_sim(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, float, float, float]:
    tag, f, truth = args
    xyz, info, dt = _run_pastis(f)
    nrmsd = tm.evaluate_prediction(xyz, truth, f)["normalized_rmsd"]
    return tag, nrmsd, dt, float(info["alpha_p"])


def _build_exp1_tasks() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Build the exact 152 Exp 1 simulation tasks shared by PASTIS-PM2 (Stage 2) and GNNs (Stage 7)."""
    main_specs = rub._get_main_specs()
    tad_specs = [(sn, nz, ps, sd) for sn, nz, ps in [("tad_clean", 0.0, 0), ("tad_noise0.25", 0.25, 0), ("tad_noise0.50", 0.50, 0), ("tad_poisson30", 0.0, 30)] for sd in range(2026, 2031)]
    sp_specs = [(sn, kd, tc, sd) for sn, kd, tc in [("helix_cov0.06", "helix", 0.06), ("helix_cov0.10", "helix", 0.10), ("randwalk_cov0.06", "randwalk", 0.06), ("randwalk_cov0.10", "randwalk", 0.10)] for sd in range(2026, 2031)]

    tasks: list[tuple[str, np.ndarray, np.ndarray]] = []
    for sc, sd in main_specs:
        f, tr = simulate_archive_style(sc, seed=sd)
        tasks.append(("main", f, tr))
    for _, nz, ps, sd in tad_specs:
        f, tr = simulate_tad_polymer(n=100, noise=nz, poisson_scale=ps, seed=sd)
        tasks.append(("tad", f, tr))
    for _, kd, tc, sd in sp_specs:
        f, tr = simulate_ultra_sparse(kind=kd, target_cov=tc, noise=0.25, seed=sd)
        tasks.append(("sparse", f, tr))
    for sc in [Scenario("helixdata2", 50, 0.25), Scenario("helixdata2", 25, 0.25), Scenario("randwalkdata", 50, 0.25), Scenario("randwalkdata2", 25, 0.25)]:
        for seed in range(2026, 2031):
            f, tr = simulate_archive_style(sc, seed=seed)
            oi, oj = tm.observed_edges(f)
            rng = np.random.default_rng(seed + 777)
            pick = rng.choice(len(oi), size=max(1, int(0.05 * len(oi))), replace=False)
            f_out = f.copy()
            f_out[oi[pick], oj[pick]] *= 20.0
            f_out[oj[pick], oi[pick]] *= 20.0
            tasks.append(("outlier", f_out, tr))
    for idx_case in range(20):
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
        tasks.append(("non1d", f_nb, truth))
    return tasks


def run_exp1_pastis(unified: dict, workers: int = 6) -> dict:
    print("\n=== [2/9] PASTIS-PM2 on Exp 1 Simulations (5 regimes) ===", flush=True)
    tasks = _build_exp1_tasks()

    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_workers=workers) as ex:
        done = list(ex.map(_worker_pastis_sim, tasks))

    by_suite: dict[str, list[float]] = {k: [] for k in ("main", "tad", "sparse", "outlier", "non1d")}
    times_by_suite: dict[str, list[float]] = {k: [] for k in ("main", "tad", "sparse", "outlier", "non1d")}
    for tag, nrmsd, dt, _ in done:
        by_suite[tag].append(nrmsd)
        times_by_suite[tag].append(dt)

    # Compute paired stats vs TopoRMDS (matching exact unified cases for main/tad/sparse; recompute TopoRMDS for outlier/non1d)
    topo_by_suite: dict[str, list[float]] = {
        "main": [c["methods"]["TopoRMDS"]["normalized_rmsd"] for c in unified["exp1_simulated"]["main_cases"]],
        "tad": [c["methods"]["TopoRMDS"]["normalized_rmsd"] for c in unified["exp1_simulated"]["tad_cases"]],
        "sparse": [c["methods"]["TopoRMDS"]["normalized_rmsd"] for c in unified["exp1_simulated"]["sparse_cases"]],
        "outlier": [],
        "non1d": [],
    }
    for tag, f, tr in tasks:
        if tag in ("outlier", "non1d"):
            xyz_t, _, _ = tm.topormds(f, alpha=1.0, auto_filter=False)
            topo_by_suite[tag].append(tm.evaluate_prediction(xyz_t, tr, f)["normalized_rmsd"])

    out = {}
    for k in ("main", "tad", "sparse", "outlier", "non1d"):
        st = rub.summary_stats(by_suite[k])
        p = rub.safe_wilcoxon(topo_by_suite[k], by_suite[k])
        t_arr = np.asarray(topo_by_suite[k])
        p_arr = np.asarray(by_suite[k])
        st["mean_seconds"] = float(np.mean(times_by_suite[k]))
        st["wilcoxon_p_vs_topormds"] = p
        st["topormds_wins_vs_pastis"] = int(np.sum(t_arr < p_arr))
        st["direction"] = "TopoRMDS_better" if float(np.mean(t_arr)) < float(np.mean(p_arr)) else "competitor_better"
        st["per_case_nrmsd"] = by_suite[k]
        out[k] = st
        print(f"  PASTIS-PM2 [{k:7s}]: mean={st['mean']:.4f} +- {st['sd']:.4f} / med={st['median']:.4f} | t={st['mean_seconds']:.3f}s | TR wins={st['topormds_wins_vs_pastis']}/{st['n']} | p={p:.3e} ({st['direction']})", flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. GM12878 23 Chromosomes: W-SMACOF, PASTIS-PM2, Leak-Free TopoRMDS+ Held-Out
# ---------------------------------------------------------------------------

def _worker_gm12878_add(args: tuple[str, str, bool]) -> tuple[str, str, bool, dict, dict]:
    res_str, chrom, use_ice = args
    f_m, f_d, _ = tm.filter_dual_enzyme(
        rub.load_gm12878_dual_matrix("MboI", res_str, chrom, use_ice=use_ice),
        rub.load_gm12878_dual_matrix("DpnII", res_str, chrom, use_ice=use_ice),
    )
    n = f_m.shape[0]
    f_m_train, hi, hj = tm.holdout_mask(f_m, frac=0.10, seed=2026)
    ab_labels = rub._ab_labels_from_hic(f_d) if (use_ice and res_str == "500k") else None
    pairs = np.triu_indices(n, 1)

    m_out: dict[str, dict] = {}
    ab_out: dict[str, dict] = {}

    for mname in ("W-SMACOF", "PASTIS-PM2"):
        if mname == "W-SMACOF":
            xm, _, dtm = _run_w_smacof(f_m)
            xd, _, dtd = _run_w_smacof(f_d)
        else:
            xm, _, dtm = _run_pastis(f_m)
            xd, _, dtd = _run_pastis(f_d)

        sf_m = tm.evaluate_self_fit(xm, f_m)["self_dscc"]
        sf_d = tm.evaluate_self_fit(xd, f_d)["self_dscc"]
        ad = tm.align(xd, xm)
        mc = xm - xm.mean(0)
        rad_m = float(np.sqrt(np.mean(np.sum(mc ** 2, axis=1))))
        cross_nrmsd = float(np.sqrt(np.mean(np.sum((ad - mc) ** 2, axis=1))) / max(rad_m, 1e-30))
        d_m = np.linalg.norm(mc[pairs[0]] - mc[pairs[1]], axis=1)
        dc = xd - xd.mean(0)
        d_d = np.linalg.norm(dc[pairs[0]] - dc[pairs[1]], axis=1)
        cross_dscc = float(spearmanr(d_m, d_d).statistic)

        heldout_dscc = None
        if len(hi) >= 5:
            if mname == "W-SMACOF":
                xtr, _, _ = _run_w_smacof(f_m_train)
            else:
                xtr, _, _ = _run_pastis(f_m_train)
            heldout_dscc = tm.evaluate_hic_fit(xtr, f_m, hi, hj)

        m_out[mname] = {
            "cross_nrmsd": cross_nrmsd,
            "cross_dscc": cross_dscc,
            "self_dscc_mboi": sf_m,
            "self_dscc_dpnii": sf_d,
            "self_dscc_mean": 0.5 * (sf_m + sf_d),
            "heldout_dscc": heldout_dscc,
            "seconds": 0.5 * (dtm + dtd),
        }
        if ab_labels is not None:
            p10, ratio = rub._knn_ab_purity(xm, ab_labels, k=10)
            ab_out[mname] = {"k10": p10, "inter_intra_ratio": ratio}

    # Strictly leak-free TopoRMDS+ held-out dSCC (fits alpha solely on f_m_train)
    tp_ho = None
    if len(hi) >= 5:
        xtr_tp, _, info_tp = tm.topormds_plus(f_m_train, auto_filter=False)
        tp_ho = {"heldout_dscc": tm.evaluate_hic_fit(xtr_tp, f_m, hi, hj), "alpha_train": float(info_tp["alpha"])}
    m_out["TopoRMDS+_leakfree_ho"] = tp_ho
    if res_str == "250k":
        print(
            f"    [250k {'ICE' if use_ice else 'RAW'}] {chrom:5s} (N={n:4d}): "
            f"WSM={m_out['W-SMACOF']['cross_nrmsd']:.4f} | PM2={m_out['PASTIS-PM2']['cross_nrmsd']:.4f} "
            f"({m_out['PASTIS-PM2']['seconds']:.1f}s) | TP+_ho={(tp_ho['heldout_dscc'] if tp_ho else float('nan')):.4f}",
            flush=True,
        )
    return res_str, chrom, use_ice, m_out, ab_out


def run_exp2_gm12878_add(unified: dict, workers: int = 6, existing: dict | None = None, save_fn=None) -> dict:
    print("\n=== [3/6] GM12878 23 Chromosomes: W-SMACOF, PASTIS-PM2, Leak-Free TopoRMDS+ ===", flush=True)
    chroms = [f"chr{k}" for k in range(1, 23)] + ["chrX"]
    settings = [("1000k", True), ("500k", True), ("250k", True), ("1000k", False)]
    out: dict = existing if existing is not None else {"settings": {}, "ab_compartment_500k": {}, "signed_fdr": {}}
    out.setdefault("settings", {})
    out.setdefault("ab_compartment_500k", {})
    out.setdefault("signed_fdr", {})

    for res_str, use_ice in settings:
        key = f"{res_str}_{'ICE' if use_ice else 'RAW'}"
        if key in out["settings"]:
            print(f"  [RESUME] Skipping completed GM12878 {key}", flush=True)
            continue
        with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_workers=workers) as ex:
            done = list(ex.map(_worker_gm12878_add, [(res_str, ch, use_ice) for ch in chroms]))

        # Summarize added methods & leak-free TopoRMDS+
        summ: dict[str, dict] = {}
        for mname in ("W-SMACOF", "PASTIS-PM2"):
            cn = [d[3][mname]["cross_nrmsd"] for d in done]
            cd = [d[3][mname]["cross_dscc"] for d in done]
            sf = [d[3][mname]["self_dscc_mean"] for d in done]
            sf_m = [d[3][mname]["self_dscc_mboi"] for d in done]
            hd = [d[3][mname]["heldout_dscc"] for d in done if d[3][mname]["heldout_dscc"] is not None]
            secs = [d[3][mname]["seconds"] for d in done]
            summ[mname] = {
                "mean_cross_nrmsd": float(np.mean(cn)),
                "sd_cross_nrmsd": float(np.std(cn, ddof=1)),
                "mean_cross_dscc": float(np.mean(cd)),
                "mean_self_dscc": float(np.mean(sf)),
                "sd_self_dscc": float(np.std(sf, ddof=1)),
                "mean_self_dscc_mboi": float(np.mean(sf_m)),
                "mean_heldout_dscc": float(np.mean(hd)) if hd else None,
                "mean_seconds": float(np.mean(secs)),
                "cross_nrmsd_vals": cn,
                "self_dscc_vals": sf,
                "self_dscc_mboi_vals": sf_m,
            }
        tp_ho_vals = [d[3]["TopoRMDS+_leakfree_ho"]["heldout_dscc"] for d in done if d[3]["TopoRMDS+_leakfree_ho"] is not None]
        summ["TopoRMDS+_leakfree_heldout_dscc"] = float(np.mean(tp_ho_vals)) if tp_ho_vals else None
        out["settings"][key] = {"summary": summ, "chromosomes": [{"chrom": d[1], "methods": d[3]} for d in done]}

        # Compute signed BH-FDR across ALL 7 methods vs TopoRMDS
        ref_rows = (unified["exp2_gm12878_dual"]["resolutions"][res_str]["chromosomes"]
                    if use_ice else unified["exp2_gm12878_dual"]["raw_1000k"]["chromosomes"])
        cn_by_m = {m: [r["methods"][m]["cross_nrmsd"] for r in ref_rows] for m in ("ShRec3D", "ShNeigh1", "LorDG", "TopoRMDS", "TopoRMDS+")}
        sf_by_m = {m: [r["methods"][m]["self_dscc_mean"] for r in ref_rows] for m in ("ShRec3D", "ShNeigh1", "LorDG", "TopoRMDS", "TopoRMDS+")}
        for mname in ("W-SMACOF", "PASTIS-PM2"):
            cn_by_m[mname] = summ[mname]["cross_nrmsd_vals"]
            sf_by_m[mname] = summ[mname]["self_dscc_vals"]
        out["signed_fdr"][key] = {
            "cross_nrmsd": _signed_bh_table(cn_by_m["TopoRMDS"], cn_by_m, higher_is_better=False),
            "self_dscc": _signed_bh_table(sf_by_m["TopoRMDS"], sf_by_m, higher_is_better=True),
        }

        if use_ice and res_str == "500k":
            ab_ref = unified["exp2_gm12878_dual"]["ab_compartment_500k"]
            ab_vals_by_m = {m: ab_ref[m]["k10_values"] for m in ("ShRec3D", "ShNeigh1", "LorDG", "TopoRMDS", "TopoRMDS+")}
            for mname in ("W-SMACOF", "PASTIS-PM2"):
                k10s = [d[4][mname]["k10"] for d in done]
                ratios = [d[4][mname]["inter_intra_ratio"] for d in done]
                out["ab_compartment_500k"][mname] = {
                    "k10_mean": float(np.mean(k10s)),
                    "inter_intra_mean": float(np.mean(ratios)),
                    "k10_values": k10s,
                }
                ab_vals_by_m[mname] = k10s
            out["ab_compartment_500k"]["signed_fdr"] = _signed_bh_table(ab_vals_by_m["TopoRMDS"], ab_vals_by_m, higher_is_better=True)
            print(
                f"  500k A/B k=10: W-SMACOF={out['ab_compartment_500k']['W-SMACOF']['k10_mean']:.4f} "
                f"(r={out['ab_compartment_500k']['W-SMACOF']['inter_intra_mean']:.4f}) | "
                f"PASTIS-PM2={out['ab_compartment_500k']['PASTIS-PM2']['k10_mean']:.4f} "
                f"(r={out['ab_compartment_500k']['PASTIS-PM2']['inter_intra_mean']:.4f})",
                flush=True,
            )

        print(
            f"  GM12878 {key:10s}: W-SMACOF cross={summ['W-SMACOF']['mean_cross_nrmsd']:.4f} self={summ['W-SMACOF']['mean_self_dscc']:.4f} ho={summ['W-SMACOF']['mean_heldout_dscc']:.4f} ({summ['W-SMACOF']['mean_seconds']:.2f}s) | "
            f"PASTIS cross={summ['PASTIS-PM2']['mean_cross_nrmsd']:.4f} self={summ['PASTIS-PM2']['mean_self_dscc']:.4f} ho={summ['PASTIS-PM2']['mean_heldout_dscc']:.4f} ({summ['PASTIS-PM2']['mean_seconds']:.2f}s) | "
            f"TP+ leakfree ho={summ['TopoRMDS+_leakfree_heldout_dscc']:.4f}",
            flush=True,
        )
        if save_fn is not None:
            save_fn(out)
    return out


# ---------------------------------------------------------------------------
# 4. Bintu et al. (2018) 3D-FISH: W-SMACOF & PASTIS-PM2
# ---------------------------------------------------------------------------

def run_exp3_fish_add(unified: dict) -> dict:
    print("\n=== [4/6] Bintu et al. (2018) 3D-FISH: W-SMACOF & PASTIS-PM2 ===", flush=True)
    ensemble_add: dict = {}
    sc_add: dict[str, list[float]] = {"W-SMACOF": [], "PASTIS-PM2": []}
    sc_times: dict[str, list[float]] = {"W-SMACOF": [], "PASTIS-PM2": []}

    for cl in ("IMR90", "A549", "HCT116"):
        all_cells, complete_cells = rub.load_bintu_fish(cl)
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

        ensemble_add[cl] = {}
        for mname, fn in (("W-SMACOF", _run_w_smacof), ("PASTIS-PM2", _run_pastis)):
            xyz, _, dt = fn(p_mat)
            d_pred_vec = np.linalg.norm(xyz[pairs[0]] - xyz[pairs[1]], axis=1)
            ensemble_add[cl][mname] = {
                "fish_dscc": float(spearmanr(d_pred_vec, d_true_vec).statistic),
                "short_1_5": float(spearmanr(d_pred_vec[seps <= 5], d_true_vec[seps <= 5]).statistic),
                "med_6_20": float(spearmanr(d_pred_vec[(seps >= 6) & (seps <= 20)], d_true_vec[(seps >= 6) & (seps <= 20)]).statistic),
                "long_21_64": float(spearmanr(d_pred_vec[seps >= 21], d_true_vec[seps >= 21]).statistic),
                "seconds": dt,
            }
        print(
            f"  Ensemble {cl:6s}: W-SMACOF={ensemble_add[cl]['W-SMACOF']['fish_dscc']:.4f}/{ensemble_add[cl]['W-SMACOF']['long_21_64']:.4f} | "
            f"PASTIS={ensemble_add[cl]['PASTIS-PM2']['fish_dscc']:.4f}/{ensemble_add[cl]['PASTIS-PM2']['long_21_64']:.4f}",
            flush=True,
        )

        # Exact same single-cell seed scheme as run_exp3_bintu_fish
        rng = np.random.default_rng(2026 + len(sc_add["W-SMACOF"]))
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
            for mname, fn in (("W-SMACOF", _run_w_smacof), ("PASTIS-PM2", _run_pastis)):
                xyz, _, dt = fn(f_sc)
                sc_add[mname].append(tm.evaluate_prediction(xyz, truth, f_sc)["normalized_rmsd"])
                sc_times[mname].append(dt)

    # Signed BH-FDR across all 9 methods vs TopoRMDS on 30 single cells
    sc_cases_ref = unified["exp3_bintu_fish"]["single_cell_cases"]
    sc_by_m = {m: [c["methods"][m]["normalized_rmsd"] for c in sc_cases_ref]
               for m in ("ShRec3D", "ShNeigh1", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+")}
    sc_by_m["W-SMACOF"] = sc_add["W-SMACOF"]
    sc_by_m["PASTIS-PM2"] = sc_add["PASTIS-PM2"]
    fdr_all9 = _signed_bh_table(sc_by_m["TopoRMDS"], sc_by_m, higher_is_better=False)

    sc_summary = {
        m: {
            "mean_nrmsd": float(np.mean(sc_add[m])),
            "sd_nrmsd": float(np.std(sc_add[m], ddof=1)),
            "median_nrmsd": float(np.median(sc_add[m])),
            "mean_seconds": float(np.mean(sc_times[m])),
            "values": sc_add[m],
        }
        for m in ("W-SMACOF", "PASTIS-PM2")
    }
    print(f"  30 SC: W-SMACOF med={sc_summary['W-SMACOF']['median_nrmsd']:.4f} / mean={sc_summary['W-SMACOF']['mean_nrmsd']:.4f} | PASTIS med={sc_summary['PASTIS-PM2']['median_nrmsd']:.4f} / mean={sc_summary['PASTIS-PM2']['mean_nrmsd']:.4f}", flush=True)
    return {"ensemble": ensemble_add, "single_cell_summary": sc_summary, "signed_fdr_all9": fdr_all9}


# ---------------------------------------------------------------------------
# 5. GM12878 3x3 Grid: W-SMACOF, PASTIS-PM2, Leak-Free TopoRMDS+
# ---------------------------------------------------------------------------

def run_exp4_grid_add() -> list[dict]:
    print("\n=== [5/6] GM12878 3x3 Grid: W-SMACOF, PASTIS-PM2, Leak-Free TopoRMDS+ ===", flush=True)
    targets = [
        ("1mb", "chr4"), ("1mb", "chr18"), ("1mb", "chr19"),
        ("500kb", "chr4"), ("500kb", "chr18"), ("500kb", "chr19"),
        ("250kb", "chr4"), ("250kb", "chr18"), ("250kb", "chr19"),
    ]
    records = []
    for res_str, chrom in targets:
        f_raw = rub.load_gm12878_matrix(res_str, chrom)
        f_clean, _ = tm.filter_loci(f_raw)
        f_train, hi, hj = tm.holdout_mask(f_clean, frac=0.10, seed=2026)

        row = {"resolution": res_str, "chrom": chrom, "n_loci": int(f_clean.shape[0]), "methods": {}}
        x_w, _, dt_w = _run_w_smacof(f_train)
        row["methods"]["W-SMACOF"] = {"heldout_dscc": tm.evaluate_hic_fit(x_w, f_clean, hi, hj), "seconds": dt_w}
        x_p, _, dt_p = _run_pastis(f_train)
        row["methods"]["PASTIS-PM2"] = {"heldout_dscc": tm.evaluate_hic_fit(x_p, f_clean, hi, hj), "seconds": dt_p}
        t0 = time.perf_counter()
        x_tp, _, info_tp = tm.topormds_plus(f_train, auto_filter=False)
        dt_tp = time.perf_counter() - t0
        row["methods"]["TopoRMDS+_leakfree"] = {
            "heldout_dscc": tm.evaluate_hic_fit(x_tp, f_clean, hi, hj),
            "alpha_train": float(info_tp["alpha"]),
            "seconds": dt_tp,
        }
        records.append(row)
        print(
            f"  {chrom:5s} {res_str:5s} (N={f_clean.shape[0]:3d}): "
            f"W-SMACOF={row['methods']['W-SMACOF']['heldout_dscc']:.4f} ({dt_w:.2f}s) | "
            f"PASTIS={row['methods']['PASTIS-PM2']['heldout_dscc']:.4f} ({dt_p:.2f}s) | "
            f"TP+_lf={row['methods']['TopoRMDS+_leakfree']['heldout_dscc']:.4f} (a={info_tp['alpha']:.3f}, {dt_tp:.2f}s)",
            flush=True,
        )
    print(
        "  9-Dataset Means: "
        f"W-SMACOF={np.mean([r['methods']['W-SMACOF']['heldout_dscc'] for r in records]):.4f} | "
        f"PASTIS={np.mean([r['methods']['PASTIS-PM2']['heldout_dscc'] for r in records]):.4f} | "
        f"TP+_lf={np.mean([r['methods']['TopoRMDS+_leakfree']['heldout_dscc'] for r in records]):.4f}",
        flush=True,
    )
    return records


# ---------------------------------------------------------------------------
# 6. Expanded Component Ablation on GM12878 250 kb (23 chrs) & Bintu 3D-FISH
# ---------------------------------------------------------------------------

def _worker_ablation_ext(args: tuple[str, dict]) -> tuple[str, dict]:
    aname, kwargs = args
    chroms = [f"chr{k}" for k in range(1, 23)] + ["chrX"]
    cn250, sf250 = [], []
    for ch in chroms:
        fm, fd, _ = tm.filter_dual_enzyme(
            rub.load_gm12878_dual_matrix("MboI", "250k", ch, use_ice=True),
            rub.load_gm12878_dual_matrix("DpnII", "250k", ch, use_ice=True),
        )
        xm, _, _ = tm.topormds(fm, alpha=1.0, auto_filter=False, **kwargs)
        xd, _, _ = tm.topormds(fd, alpha=1.0, auto_filter=False, **kwargs)
        ad = tm.align(xd, xm)
        mc = xm - xm.mean(0)
        rad = float(np.sqrt(np.mean(np.sum(mc ** 2, axis=1))))
        cn250.append(float(np.sqrt(np.mean(np.sum((ad - mc) ** 2, axis=1))) / max(rad, 1e-30)))
        sf250.append(0.5 * (tm.evaluate_self_fit(xm, fm)["self_dscc"] + tm.evaluate_self_fit(xd, fd)["self_dscc"]))

    # Bintu 3D-FISH ensemble long-range dSCC + 30 single-cell median nRMSD
    ens_long = []
    sc_nrmsds = []
    pairs = np.triu_indices(65, 1)
    seps = pairs[1] - pairs[0]
    for cl in ("IMR90", "A549", "HCT116"):
        all_cells, complete_cells = rub.load_bintu_fish(cl)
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
        xyz_e, _, _ = tm.topormds(p_mat, alpha=1.0, auto_filter=False, **kwargs)
        d_pred_e = np.linalg.norm(xyz_e[pairs[0]] - xyz_e[pairs[1]], axis=1)
        ens_long.append(float(spearmanr(d_pred_e[seps >= 21], d_med_true[pairs][seps >= 21]).statistic))

        rng = np.random.default_rng(2026 + len(sc_nrmsds))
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
            xyz_sc, _, _ = tm.topormds(f_sc, alpha=1.0, auto_filter=False, **kwargs)
            sc_nrmsds.append(tm.evaluate_prediction(xyz_sc, truth, f_sc)["normalized_rmsd"])

    return aname, {
        "gm12878_250k_cross_nrmsd": float(np.mean(cn250)),
        "gm12878_250k_self_dscc": float(np.mean(sf250)),
        "bintu_ens_long_dscc": float(np.mean(ens_long)),
        "bintu_sc30_median_nrmsd": float(np.median(sc_nrmsds)),
        "bintu_sc30_mean_nrmsd": float(np.mean(sc_nrmsds)),
    }


def run_ablation_ext(workers: int = 5) -> dict:
    print("\n=== [6/6] Expanded Ablation: GM12878 250 kb (23 chrs) & Bintu 3D-FISH ===", flush=True)
    configs = {
        "Full TopoRMDS": {},
        "w/o InvVar": {"use_inv_var": False},
        "w/o Cauchy": {"use_cauchy": False},
        "w/o Repulsion": {"use_repulsion": False},
        "Unweighted SMACOF": {"use_inv_var": False, "use_cauchy": False, "use_repulsion": False},
    }
    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_workers=min(workers, len(configs))) as ex:
        done = list(ex.map(_worker_ablation_ext, list(configs.items())))
    out = {k: v for k, v in done}
    for k, v in out.items():
        print(
            f"  {k:20s}: GM250 cross={v['gm12878_250k_cross_nrmsd']:.4f} self={v['gm12878_250k_self_dscc']:.4f} | "
            f"FISH long={v['bintu_ens_long_dscc']:.4f} | SC30 med={v['bintu_sc30_median_nrmsd']:.4f}",
            flush=True,
        )
    return out


# ---------------------------------------------------------------------------
# 7. GPU GNN Baselines (HiC-GNN & GAT-HiC) on Exp 1 Simulations (152 cases)
# ---------------------------------------------------------------------------

def run_exp1_gnn(unified: dict, existing: dict | None = None, save_fn=None, suites: list[str] | None = None) -> dict:
    active_suites = suites if suites is not None else ["main", "tad", "sparse", "outlier", "non1d"]
    print(f"\n=== [7/9] GPU GNN Baselines (HiC-GNN & GAT-HiC) on Exp 1 (suites={active_suites}) ===", flush=True)
    import torch
    import gnn_baselines as gb

    tasks = _build_exp1_tasks()
    by_suite: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in ("main", "tad", "sparse", "outlier", "non1d")}
    for tag, f, tr in tasks:
        by_suite[tag].append((f, tr))

    out: dict = existing if existing is not None else {}
    for suite in active_suites:
        if suite in out and "HiC-GNN" in out[suite] and "GAT-HiC" in out[suite]:
            print(f"  [RESUME] Skipping completed Exp 1 GNN suite [{suite}]", flush=True)
            continue
        cases = by_suite[suite]
        topo_vals = []
        if suite in ("main", "tad", "sparse"):
            topo_vals = [c["methods"]["TopoRMDS"]["normalized_rmsd"] for c in unified["exp1_simulated"][f"{suite}_cases"]]
        else:
            for f, tr in cases:
                xt, _, _ = tm.topormds(f, alpha=1.0, auto_filter=False)
                topo_vals.append(tm.evaluate_prediction(xt, tr, f)["normalized_rmsd"])

        partial = out.get("_partial", {})
        if partial.get("suite") == suite:
            vals_by_m = {a: list(partial[a]["vals"]) for a in ("HiC-GNN", "GAT-HiC")}
            secs_by_m = {a: list(partial[a]["secs"]) for a in ("HiC-GNN", "GAT-HiC")}
            oom_by_m = {a: int(partial[a]["oom"]) for a in ("HiC-GNN", "GAT-HiC")}
            start_idx = len(vals_by_m["HiC-GNN"])
            print(f"  [RESUME] Resuming Exp 1 GNN suite [{suite}] at case {start_idx}/{len(cases)}", flush=True)
        else:
            vals_by_m = {"HiC-GNN": [], "GAT-HiC": []}
            secs_by_m = {"HiC-GNN": [], "GAT-HiC": []}
            oom_by_m = {"HiC-GNN": 0, "GAT-HiC": 0}
            start_idx = 0

        for idx0 in range(start_idx, len(cases)):
            f, tr = cases[idx0]
            emb, emb_dt, emb_st = gb.compute_node2vec_timed(f, seed=42)
            for arch in ("HiC-GNN", "GAT-HiC"):
                if emb_st != "ok" or emb is None:
                    oom_by_m[arch] += 1
                    vals_by_m[arch].append(None)
                    secs_by_m[arch].append(emb_dt)
                    continue
                xyz, dt, status = gb.run_gnn_safe(
                    f, arch, precomputed_emb=emb, emb_seconds=emb_dt
                )
                secs_by_m[arch].append(dt)
                if status != "ok" or xyz is None:
                    oom_by_m[arch] += 1
                    vals_by_m[arch].append(None)
                else:
                    vals_by_m[arch].append(float(tm.evaluate_prediction(xyz, tr, f)["normalized_rmsd"]))
            if emb is not None:
                del emb
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            done_n = idx0 + 1
            if suite == "main" and (done_n % 12 == 0 or done_n == len(cases)):
                hg_ok = [v for v in vals_by_m["HiC-GNN"] if v is not None]
                gh_ok = [v for v in vals_by_m["GAT-HiC"] if v is not None]
                print(
                    f"    [Exp1 main {done_n:2d}/{len(cases)}] "
                    f"HiC-GNN={np.mean(hg_ok):.4f} ({np.mean(secs_by_m['HiC-GNN']):.1f}s) | "
                    f"GAT-HiC={np.mean(gh_ok):.4f} ({np.mean(secs_by_m['GAT-HiC']):.1f}s)",
                    flush=True,
                )
                out["_partial"] = {
                    "suite": suite,
                    "HiC-GNN": {"vals": vals_by_m["HiC-GNN"], "secs": secs_by_m["HiC-GNN"], "oom": oom_by_m["HiC-GNN"]},
                    "GAT-HiC": {"vals": vals_by_m["GAT-HiC"], "secs": secs_by_m["GAT-HiC"], "oom": oom_by_m["GAT-HiC"]},
                }
                if save_fn is not None:
                    save_fn(out)

        suite_out: dict[str, dict] = {}
        for arch in ("HiC-GNN", "GAT-HiC"):
            vals = vals_by_m[arch]
            secs = secs_by_m[arch]
            oom_cnt = oom_by_m[arch]
            valid_pairs = [(tv, mv) for tv, mv in zip(topo_vals, vals) if mv is not None and np.isfinite(mv)]
            valid_vals = [mv for _, mv in valid_pairs]
            wins = int(sum(1 for tv, mv in valid_pairs if tv < mv))
            suite_out[arch] = {
                "n": int(len(valid_vals)),
                "mean": float(np.mean(valid_vals)) if valid_vals else None,
                "sd": float(np.std(valid_vals, ddof=1)) if len(valid_vals) > 1 else 0.0,
                "median": float(np.median(valid_vals)) if valid_vals else None,
                "mean_seconds": float(np.mean(secs)),
                "topormds_wins_vs_m": wins,
                "per_case_nrmsd": vals,
                "oom_count": oom_cnt,
            }
            print(
                f"  Exp1 [{suite:7s}] {arch:8s}: mean={suite_out[arch]['mean']:.4f} +- {suite_out[arch]['sd']:.4f} "
                f"/ med={suite_out[arch]['median']:.4f} | t={suite_out[arch]['mean_seconds']:.2f}s | TR wins={wins}/{len(valid_pairs)} | oom={oom_cnt}",
                flush=True,
            )
        out[suite] = suite_out
        out.pop("_partial", None)
        if save_fn is not None:
            save_fn(out)
    return out


# ---------------------------------------------------------------------------
# 8. GPU GNN Baselines (HiC-GNN & GAT-HiC) on GM12878 1000k (23 chroms)
# ---------------------------------------------------------------------------

def run_exp2_gnn_1000k(unified: dict, existing: dict | None = None, save_fn=None) -> dict:
    print("\n=== [8/9] GPU GNN Baselines (HiC-GNN & GAT-HiC) on GM12878 1000k (23 chroms ICE) ===", flush=True)
    import torch
    import gnn_baselines as gb

    chroms = [f"chr{k}" for k in range(1, 23)] + ["chrX"]
    out: dict = existing if existing is not None else {"chromosomes": [], "summary": {}}
    done_map = {r["chrom"]: r for r in out.get("chromosomes", [])}

    for idx_ch, ch in enumerate(chroms, 1):
        if ch in done_map and "HiC-GNN" in done_map[ch]["methods"] and "GAT-HiC" in done_map[ch]["methods"]:
            print(f"  [RESUME] Skipping GM12878 1000k GNN {ch}", flush=True)
            continue
        f_m, f_d, _ = tm.filter_dual_enzyme(
            rub.load_gm12878_dual_matrix("MboI", "1000k", ch, use_ice=True),
            rub.load_gm12878_dual_matrix("DpnII", "1000k", ch, use_ice=True),
        )
        n = f_m.shape[0]
        pairs = np.triu_indices(n, 1)
        f_m_train, hi, hj = tm.holdout_mask(f_m, frac=0.10, seed=2026)

        emb_m, dt_emb_m, st_em = gb.compute_node2vec_timed(f_m, seed=42)
        emb_d, dt_emb_d, st_ed = gb.compute_node2vec_timed(f_d, seed=42)
        emb_t, dt_emb_t, st_et = (gb.compute_node2vec_timed(f_m_train, seed=42) if len(hi) >= 5 else (None, 0.0, "skip"))

        row: dict = {"chrom": ch, "n_loci": int(n), "methods": {}}
        for arch in ("HiC-GNN", "GAT-HiC"):
            if st_em != "ok" or st_ed != "ok" or emb_m is None or emb_d is None:
                row["methods"][arch] = {
                    "cross_nrmsd": None, "cross_dscc": None,
                    "self_dscc_mboi": None, "self_dscc_dpnii": None, "self_dscc_mean": None,
                    "heldout_dscc": None, "seconds": 0.5 * (dt_emb_m + dt_emb_d), "status": "OOM",
                }
                continue
            xm, dtm, stm = gb.run_gnn_safe(f_m, arch, precomputed_emb=emb_m, emb_seconds=dt_emb_m)
            xd, dtd, std = gb.run_gnn_safe(f_d, arch, precomputed_emb=emb_d, emb_seconds=dt_emb_d)
            if stm != "ok" or std != "ok" or xm is None or xd is None:
                row["methods"][arch] = {
                    "cross_nrmsd": None, "cross_dscc": None,
                    "self_dscc_mboi": None, "self_dscc_dpnii": None, "self_dscc_mean": None,
                    "heldout_dscc": None, "seconds": 0.5 * (dtm + dtd), "status": "OOM",
                }
                continue
            sf_m = tm.evaluate_self_fit(xm, f_m)["self_dscc"]
            sf_d = tm.evaluate_self_fit(xd, f_d)["self_dscc"]
            ad = tm.align(xd, xm)
            mc = xm - xm.mean(0)
            rad_m = float(np.sqrt(np.mean(np.sum(mc ** 2, axis=1))))
            cross_nrmsd = float(np.sqrt(np.mean(np.sum((ad - mc) ** 2, axis=1))) / max(rad_m, 1e-30))
            d_m = np.linalg.norm(mc[pairs[0]] - mc[pairs[1]], axis=1)
            dc = xd - xd.mean(0)
            d_d = np.linalg.norm(dc[pairs[0]] - dc[pairs[1]], axis=1)
            cross_dscc = float(spearmanr(d_m, d_d).statistic)

            heldout_dscc = None
            if len(hi) >= 5 and st_et == "ok" and emb_t is not None:
                xtr, _, stt = gb.run_gnn_safe(f_m_train, arch, precomputed_emb=emb_t, emb_seconds=dt_emb_t)
                if stt == "ok" and xtr is not None:
                    heldout_dscc = tm.evaluate_hic_fit(xtr, f_m, hi, hj)

            row["methods"][arch] = {
                "cross_nrmsd": cross_nrmsd,
                "cross_dscc": cross_dscc,
                "self_dscc_mboi": sf_m,
                "self_dscc_dpnii": sf_d,
                "self_dscc_mean": 0.5 * (sf_m + sf_d),
                "heldout_dscc": heldout_dscc,
                "seconds": 0.5 * (dtm + dtd),
                "status": "ok",
            }
        del emb_m, emb_d, emb_t
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        done_map[ch] = row
        h_g = row["methods"]["HiC-GNN"]
        g_h = row["methods"]["GAT-HiC"]
        print(
            f"  [1000k GNN {idx_ch:2d}/23] {ch:5s} (N={n:3d}): "
            f"HiC-GNN cross={h_g['cross_nrmsd']:.4f} self={h_g['self_dscc_mean']:.4f} ho={h_g['heldout_dscc']:.4f} ({h_g['seconds']:.1f}s) | "
            f"GAT-HiC cross={g_h['cross_nrmsd']:.4f} self={g_h['self_dscc_mean']:.4f} ho={g_h['heldout_dscc']:.4f} ({g_h['seconds']:.1f}s)",
            flush=True,
        )
        out["chromosomes"] = [done_map[c] for c in chroms if c in done_map]
        if save_fn is not None and (idx_ch % 3 == 0 or idx_ch == len(chroms)):
            save_fn(out)

    # Summarize across all 23 chromosomes
    rows = [done_map[c] for c in chroms if c in done_map]
    summary: dict[str, dict] = {}
    for arch in ("HiC-GNN", "GAT-HiC"):
        ok_rows = [r["methods"][arch] for r in rows if r["methods"][arch]["status"] == "ok"]
        cn = [m["cross_nrmsd"] for m in ok_rows if m["cross_nrmsd"] is not None]
        cd = [m["cross_dscc"] for m in ok_rows if m["cross_dscc"] is not None]
        sf = [m["self_dscc_mean"] for m in ok_rows if m["self_dscc_mean"] is not None]
        hd = [m["heldout_dscc"] for m in ok_rows if m["heldout_dscc"] is not None]
        sc = [m["seconds"] for m in ok_rows]
        summary[arch] = {
            "n_ok": len(ok_rows),
            "mean_cross_nrmsd": float(np.mean(cn)) if cn else None,
            "sd_cross_nrmsd": float(np.std(cn, ddof=1)) if len(cn) > 1 else 0.0,
            "mean_cross_dscc": float(np.mean(cd)) if cd else None,
            "mean_self_dscc": float(np.mean(sf)) if sf else None,
            "sd_self_dscc": float(np.std(sf, ddof=1)) if len(sf) > 1 else 0.0,
            "mean_heldout_dscc": float(np.mean(hd)) if hd else None,
            "mean_seconds": float(np.mean(sc)) if sc else None,
        }
        print(
            f"  GM12878 1000k Summary {arch:8s}: cross={summary[arch]['mean_cross_nrmsd']:.4f} +- {summary[arch]['sd_cross_nrmsd']:.4f} | "
            f"self={summary[arch]['mean_self_dscc']:.4f} | ho={summary[arch]['mean_heldout_dscc']:.4f} | t={summary[arch]['mean_seconds']:.2f}s",
            flush=True,
        )
    out["chromosomes"] = rows
    out["summary"] = summary
    if save_fn is not None:
        save_fn(out)
    return out


# ---------------------------------------------------------------------------
# 9. Full 100 kb GM12878 Dual-Enzyme (23 chrs) + 4x3 Grid 100 kb Row (incl. GNNs)
# ---------------------------------------------------------------------------

def _worker_gm12878_100k_chrom(chrom: str) -> dict:
    methods = ["ShRec3D", "ShNeigh1", "LorDG", "W-SMACOF", "PASTIS-PM2", "TopoRMDS", "TopoRMDS+"]
    f_m, f_d, _ = tm.filter_dual_enzyme(
        rub.load_gm12878_dual_matrix("MboI", "100k", chrom, use_ice=True),
        rub.load_gm12878_dual_matrix("DpnII", "100k", chrom, use_ice=True),
    )
    n = f_m.shape[0]
    cov_m = 2.0 * len(tm.observed_edges(f_m)[0]) / max(n * (n - 1), 1)
    cov_d = 2.0 * len(tm.observed_edges(f_d)[0]) / max(n * (n - 1), 1)
    f_m_train, hi, hj = tm.holdout_mask(f_m, frac=0.10, seed=2026)
    ab_labels = rub._ab_labels_from_hic(f_d)
    pairs = np.triu_indices(n, 1)

    row: dict = {"chrom": chrom, "n_loci": int(n), "cov_mboi": cov_m, "cov_dpnii": cov_d, "methods": {}}
    for mname in methods:
        if mname == "PASTIS-PM2":
            xm, _, dtm = _run_pastis(f_m)
            xd, _, dtd = _run_pastis(f_d)
        elif mname == "W-SMACOF":
            xm, _, dtm = _run_w_smacof(f_m)
            xd, _, dtd = _run_w_smacof(f_d)
        else:
            xm, _, dtm = rub.timed_run(lambda m=mname: rub.solve_cpu_method(f_m, m))
            xd, _, dtd = rub.timed_run(lambda m=mname: rub.solve_cpu_method(f_d, m))

        sf_m = tm.evaluate_self_fit(xm, f_m)["self_dscc"]
        sf_d = tm.evaluate_self_fit(xd, f_d)["self_dscc"]
        ad = tm.align(xd, xm)
        mc = xm - xm.mean(0)
        rad_m = float(np.sqrt(np.mean(np.sum(mc ** 2, axis=1))))
        cross_nrmsd = float(np.sqrt(np.mean(np.sum((ad - mc) ** 2, axis=1))) / max(rad_m, 1e-30))
        d_m = np.linalg.norm(mc[pairs[0]] - mc[pairs[1]], axis=1)
        dc = xd - xd.mean(0)
        d_d = np.linalg.norm(dc[pairs[0]] - dc[pairs[1]], axis=1)
        cross_dscc = float(spearmanr(d_m, d_d).statistic)

        heldout_dscc = None
        if len(hi) >= 5:
            if mname == "PASTIS-PM2":
                xtr, _, _ = _run_pastis(f_m_train)
            elif mname == "W-SMACOF":
                xtr, _, _ = _run_w_smacof(f_m_train)
            else:
                xtr, _, _ = rub.timed_run(lambda m=mname: rub.solve_cpu_method(f_m_train, m))
            heldout_dscc = tm.evaluate_hic_fit(xtr, f_m, hi, hj)

        p10, ratio = rub._knn_ab_purity(xm, ab_labels, k=10)
        row["methods"][mname] = {
            "cross_nrmsd": cross_nrmsd,
            "cross_dscc": cross_dscc,
            "self_dscc_mboi": sf_m,
            "self_dscc_dpnii": sf_d,
            "self_dscc_mean": 0.5 * (sf_m + sf_d),
            "heldout_dscc": heldout_dscc,
            "ab_k10": p10,
            "ab_ratio": ratio,
            "seconds": 0.5 * (dtm + dtd),
        }
    return row


def run_exp_100k(
    workers: int = 4,
    existing: dict | None = None,
    save_fn=None,
    only_9b: bool = False,
    chroms_9a: list[str] | None = None,
) -> dict:
    from concurrent.futures import as_completed
    import torch
    import gnn_baselines as gb

    print("\n=== [9/9] Full 100 kb GM12878 (9B: 4x3 Grid 100 kb incl. GNNs, then 9A: 23 chroms ICE) ===", flush=True)
    canon_chroms = [f"chr{k}" for k in range(1, 23)] + ["chrX"]
    asc_chroms = [
        "chr21", "chr22", "chr19", "chr20", "chr18", "chr17", "chr16", "chr15",
        "chr14", "chr13", "chr12", "chr11", "chr10", "chr9", "chr8", "chrX",
        "chr7", "chr6", "chr5", "chr4", "chr3", "chr2", "chr1",
    ]
    methods = ["ShRec3D", "ShNeigh1", "LorDG", "W-SMACOF", "PASTIS-PM2", "TopoRMDS", "TopoRMDS+"]

    out: dict = existing if existing is not None else {"dual_23chroms": {"chromosomes": [], "summary": {}}, "grid_100k": []}

    # 9B FIRST: 4x3 Grid 100 kb row (chr19, chr18, chr4) with all 7 CPU + 2 GPU GNN methods (~5-8 min)
    grid_done = {r["chrom"]: r for r in out.get("grid_100k", [])}
    for chrom in ("chr19", "chr18", "chr4"):
        if chrom in grid_done:
            print(f"  [RESUME] Skipping completed [9B] grid 100kb {chrom}", flush=True)
            continue
        f_raw = rub.load_gm12878_dual_matrix("MboI", "100k", chrom, use_ice=False)
        f_clean, _ = tm.filter_loci(f_raw)
        n = f_clean.shape[0]
        cov = 2.0 * len(tm.observed_edges(f_clean)[0]) / max(n * (n - 1), 1)
        f_train, hi, hj = tm.holdout_mask(f_clean, frac=0.10, seed=2026)

        g_row: dict = {"resolution": "100kb", "chrom": chrom, "n_loci": int(n), "coverage": cov, "methods": {}}
        for mname in ("ShRec3D", "ShNeigh1", "LorDG", "W-SMACOF", "PASTIS-PM2", "TopoRMDS"):
            if mname == "PASTIS-PM2":
                x_tr, _, dt = _run_pastis(f_train)
            elif mname == "W-SMACOF":
                x_tr, _, dt = _run_w_smacof(f_train)
            else:
                x_tr, _, dt = rub.timed_run(lambda m=mname: rub.solve_cpu_method(f_train, m))
            g_row["methods"][mname] = {
                "obs_dscc": tm.evaluate_hic_fit(x_tr, f_train),
                "heldout_dscc": tm.evaluate_hic_fit(x_tr, f_clean, hi, hj),
                "seconds": dt,
                "status": "ok",
            }
        t0 = time.perf_counter()
        x_tp, _, info_tp = tm.topormds_plus(f_train, auto_filter=False)
        dt_tp = time.perf_counter() - t0
        g_row["methods"]["TopoRMDS+_leakfree"] = {
            "obs_dscc": tm.evaluate_hic_fit(x_tp, f_train),
            "heldout_dscc": tm.evaluate_hic_fit(x_tp, f_clean, hi, hj),
            "alpha_train": float(info_tp["alpha"]),
            "seconds": dt_tp,
            "status": "ok",
        }
        emb_tr, dt_emb_tr, st_emb = gb.compute_node2vec_timed(f_train, seed=42)
        for arch in ("HiC-GNN", "GAT-HiC"):
            if st_emb != "ok" or emb_tr is None:
                g_row["methods"][arch] = {
                    "obs_dscc": None, "heldout_dscc": None,
                    "seconds": dt_emb_tr, "mask_aware": True, "status": "OOM",
                }
                continue
            x_g, dt_g, st_g = gb.run_gnn_safe(f_train, arch, precomputed_emb=emb_tr, emb_seconds=dt_emb_tr)
            if st_g == "ok" and x_g is not None:
                g_row["methods"][arch] = {
                    "obs_dscc": tm.evaluate_hic_fit(x_g, f_train),
                    "heldout_dscc": tm.evaluate_hic_fit(x_g, f_clean, hi, hj),
                    "seconds": dt_g,
                    "mask_aware": True,
                    "status": "ok",
                }
            else:
                g_row["methods"][arch] = {
                    "obs_dscc": None,
                    "heldout_dscc": None,
                    "seconds": dt_g,
                    "mask_aware": True,
                    "status": st_g,
                }
        if emb_tr is not None:
            del emb_tr
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        grid_done[chrom] = g_row
        out["grid_100k"] = [grid_done[c] for c in ("chr4", "chr18", "chr19") if c in grid_done]
        print(
            f"  [9B Grid 100kb] {chrom:5s} (N={n:4d}, cov={cov:.3f}): "
            + " | ".join(
                f"{m}={(f'{v['heldout_dscc']:.4f}' if v['heldout_dscc'] is not None else v['status'])}({v['seconds']:.1f}s)"
                for m, v in g_row["methods"].items()
            ),
            flush=True,
        )
        if save_fn is not None:
            save_fn(out)

    if only_9b:
        print("  [9B ONLY] Completed grid_100k; exiting Stage 9 early as requested.", flush=True)
        return out

    # 9A: All 23 GM12878 chromosomes at 100k ICE (7 CPU methods, RAM-aware worker count)
    dual_state = out.setdefault("dual_23chroms", {"chromosomes": [], "summary": {}})
    done_map = {r["chrom"]: r for r in dual_state.get("chromosomes", [])}
    target_order = [ch for ch in asc_chroms if (chroms_9a is None or ch in chroms_9a)]
    todo = [ch for ch in target_order if ch not in done_map]

    if todo:
        ram_gb = 0.0
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    ram_gb = int(line.split()[1]) / (1024 * 1024)
                    break
        except Exception:
            ram_gb = 0.0
        n_w = max(1, min(workers, 6 if ram_gb >= 25.0 else 2))
        print(f"  [9A] Running {len(todo)}/23 GM12878 100k chromosomes (ICE, 7 CPU methods, workers={n_w}, ram={ram_gb:.1f}GB)...", flush=True)
        with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"), max_workers=n_w) as ex:
            fut_map = {ex.submit(_worker_gm12878_100k_chrom, ch): ch for ch in todo}
            for fut in as_completed(fut_map):
                row = fut.result()
                done_map[row["chrom"]] = row
                tr = row["methods"]["TopoRMDS"]
                lg = row["methods"]["LorDG"]
                print(
                    f"    [100k ICE {len(done_map):2d}/23] {row['chrom']:5s} (N={row['n_loci']:4d}): "
                    f"LorDG={lg['cross_nrmsd']:.4f}/{lg['self_dscc_mean']:.4f} ({lg['seconds']:.1f}s) | "
                    f"TopoRMDS={tr['cross_nrmsd']:.4f}/{tr['self_dscc_mean']:.4f} ({tr['seconds']:.1f}s)",
                    flush=True,
                )
                dual_state["chromosomes"] = [done_map[c] for c in canon_chroms if c in done_map]
                if save_fn is not None:
                    save_fn(out)
    else:
        print("  [RESUME] Skipping completed [9A] GM12878 100k 23 chromosomes.", flush=True)

    rows = [done_map[c] for c in canon_chroms if c in done_map]
    dual_state["chromosomes"] = rows
    if len(rows) < len(canon_chroms):
        print(f"  [9A PARTIAL] Saved {len(rows)}/{len(canon_chroms)} GM12878 100k chromosomes.", flush=True)
        if save_fn is not None:
            save_fn(out)
        return out
    summary: dict[str, dict] = {}
    for mname in methods:
        cn = [r["methods"][mname]["cross_nrmsd"] for r in rows]
        cd = [r["methods"][mname]["cross_dscc"] for r in rows]
        sf = [r["methods"][mname]["self_dscc_mean"] for r in rows]
        hd = [r["methods"][mname]["heldout_dscc"] for r in rows if r["methods"][mname]["heldout_dscc"] is not None]
        ab = [r["methods"][mname]["ab_k10"] for r in rows]
        ar = [r["methods"][mname]["ab_ratio"] for r in rows]
        sc = [r["methods"][mname]["seconds"] for r in rows]
        summary[mname] = {
            "mean_cross_nrmsd": float(np.mean(cn)),
            "sd_cross_nrmsd": float(np.std(cn, ddof=1)) if len(cn) > 1 else 0.0,
            "mean_cross_dscc": float(np.mean(cd)),
            "mean_self_dscc": float(np.mean(sf)),
            "sd_self_dscc": float(np.std(sf, ddof=1)) if len(sf) > 1 else 0.0,
            "mean_heldout_dscc": float(np.mean(hd)) if hd else None,
            "mean_ab_k10": float(np.mean(ab)),
            "mean_ab_ratio": float(np.mean(ar)),
            "mean_seconds": float(np.mean(sc)),
        }
    dual_state["chromosomes"] = rows
    dual_state["summary"] = summary
    print(
        "  [9A Summary 100k ICE]: "
        + " | ".join(
            f"{m}: cross={summary[m]['mean_cross_nrmsd']:.4f}, self={summary[m]['mean_self_dscc']:.4f}, ho={summary[m]['mean_heldout_dscc']:.4f}, ab={summary[m]['mean_ab_k10']:.4f}"
            for m in methods
        ),
        flush=True,
    )
    if save_fn is not None:
        save_fn(out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run supplementary IEEE TCBB experiments with checkpointing.")
    parser.add_argument("--ref", type=Path, default=None, help="Path to unified_results.json or unified_ref_compact.json")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "tcbb_additions_results.json", help="Output JSON path")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 2), help="Worker processes")
    parser.add_argument("--stages", type=str, default="all", help="Comma-separated stage numbers 1..9 or 'all'")
    parser.add_argument("--exp1-suites", type=str, default="main,tad,sparse,outlier,non1d", help="Comma-separated suites for Stage 7")
    parser.add_argument("--only-9b", action="store_true", help="In Stage 9, run only grid_100k (9B) and exit")
    parser.add_argument("--chroms-9a", type=str, default="all", help="Comma-separated chromosomes for Stage 9A or 'all'")
    args = parser.parse_args()

    if args.stages.strip().lower() == "all":
        active_stages = set(range(1, 10))
    else:
        active_stages = {int(s.strip()) for s in args.stages.split(",") if s.strip()}
    exp1_suites = [s.strip() for s in args.exp1_suites.split(",") if s.strip()]
    chroms_9a = None if args.chroms_9a.strip().lower() == "all" else [c.strip() for c in args.chroms_9a.split(",") if c.strip()]

    t0 = time.perf_counter()
    if args.ref is not None:
        unified_path = args.ref
    elif (BASE_DIR / "unified_results.json").exists():
        unified_path = BASE_DIR / "unified_results.json"
    else:
        unified_path = BASE_DIR / "unified_ref_compact.json"
    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    unified = json.loads(unified_path.read_text(encoding="utf-8"))
    workers = max(1, int(args.workers))
    hw: dict = {
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gpu": None,
    }
    try:
        import torch  # type: ignore
        hw["torch"] = torch.__version__
        if torch.cuda.is_available():
            hw["gpu"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    print("TCBB Supplementary Run Hardware:", hw, f"| workers={workers} | ref={unified_path.name} | stages={sorted(active_stages)}", flush=True)

    results: dict = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    results["hardware"] = hw

    def _save() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if 1 in active_stages:
        if "safeguard_parity" not in results:
            results["safeguard_parity"] = run_safeguard_parity(unified)
            _save()
            print("  [CHECKPOINT] Saved safeguard_parity", flush=True)
        else:
            print("  [RESUME] Skipping completed safeguard_parity", flush=True)

    if 2 in active_stages:
        if "exp1_pastis" not in results:
            results["exp1_pastis"] = run_exp1_pastis(unified, workers=workers)
            _save()
            print("  [CHECKPOINT] Saved exp1_pastis", flush=True)
        else:
            print("  [RESUME] Skipping completed exp1_pastis", flush=True)

    if 3 in active_stages:
        exp2_existing = results.get("exp2_gm12878_add")
        needed_keys = {"1000k_ICE", "500k_ICE", "250k_ICE", "1000k_RAW"}
        if not exp2_existing or not needed_keys.issubset(set(exp2_existing.get("settings", {}).keys())):
            def _save_exp2(state: dict) -> None:
                results["exp2_gm12878_add"] = state
                _save()
                print("  [CHECKPOINT] Saved exp2_gm12878_add settings:", list(state.get("settings", {}).keys()), flush=True)

            results["exp2_gm12878_add"] = run_exp2_gm12878_add(
                unified, workers=workers, existing=exp2_existing, save_fn=_save_exp2
            )
            _save()
        else:
            print("  [RESUME] Skipping completed exp2_gm12878_add", flush=True)

    if 4 in active_stages:
        if "exp3_fish_add" not in results:
            results["exp3_fish_add"] = run_exp3_fish_add(unified)
            _save()
            print("  [CHECKPOINT] Saved exp3_fish_add", flush=True)
        else:
            print("  [RESUME] Skipping completed exp3_fish_add", flush=True)

    if 5 in active_stages:
        if "exp4_grid_add" not in results:
            results["exp4_grid_add"] = run_exp4_grid_add()
            _save()
            print("  [CHECKPOINT] Saved exp4_grid_add", flush=True)
        else:
            print("  [RESUME] Skipping completed exp4_grid_add", flush=True)

    if 6 in active_stages:
        if "ablation_ext" not in results:
            results["ablation_ext"] = run_ablation_ext(workers=workers)
            _save()
            print("  [CHECKPOINT] Saved ablation_ext", flush=True)
        else:
            print("  [RESUME] Skipping completed ablation_ext", flush=True)

    if 7 in active_stages:
        e1g_existing = results.get("exp1_gnn")
        if not e1g_existing or not set(exp1_suites).issubset(set(e1g_existing.keys())):
            def _save_e1g(state: dict) -> None:
                results["exp1_gnn"] = state
                _save()
                print("  [CHECKPOINT] Saved exp1_gnn suites:", [k for k in state.keys() if k != "_partial"], flush=True)

            results["exp1_gnn"] = run_exp1_gnn(unified, existing=e1g_existing, save_fn=_save_e1g, suites=exp1_suites)
            _save()
        else:
            print(f"  [RESUME] Skipping completed exp1_gnn suites {exp1_suites}", flush=True)

    if 8 in active_stages:
        e2g_existing = results.get("exp2_gnn_1000k")
        if not e2g_existing or len(e2g_existing.get("chromosomes", [])) < 23 or not e2g_existing.get("summary"):
            def _save_e2g(state: dict) -> None:
                results["exp2_gnn_1000k"] = state
                _save()
                print(f"  [CHECKPOINT] Saved exp2_gnn_1000k ({len(state.get('chromosomes', []))}/23)", flush=True)

            results["exp2_gnn_1000k"] = run_exp2_gnn_1000k(unified, existing=e2g_existing, save_fn=_save_e2g)
            _save()
        else:
            print("  [RESUME] Skipping completed exp2_gnn_1000k", flush=True)

    if 9 in active_stages:
        e100_existing = results.get("exp_100k")
        if args.only_9b:
            need_100 = not e100_existing or len(e100_existing.get("grid_100k", [])) < 3
        elif chroms_9a is not None:
            done_9a = {r["chrom"] for r in (e100_existing or {}).get("dual_23chroms", {}).get("chromosomes", [])}
            need_100 = (not e100_existing) or len(e100_existing.get("grid_100k", [])) < 3 or (not set(chroms_9a).issubset(done_9a))
        else:
            need_100 = (
                not e100_existing
                or len(e100_existing.get("dual_23chroms", {}).get("chromosomes", [])) < 23
                or not e100_existing.get("dual_23chroms", {}).get("summary")
                or len(e100_existing.get("grid_100k", [])) < 3
            )
        if need_100:
            def _save_100(state: dict) -> None:
                results["exp_100k"] = state
                _save()

            results["exp_100k"] = run_exp_100k(
                workers=min(workers, 4),
                existing=e100_existing,
                save_fn=_save_100,
                only_9b=args.only_9b,
                chroms_9a=chroms_9a,
            )
            _save()
        else:
            print("  [RESUME] Skipping completed exp_100k", flush=True)

    results["total_runtime_seconds"] = time.perf_counter() - t0
    _save()
    print(f"\n=== TCBB STAGES {sorted(active_stages)} COMPLETED in {results['total_runtime_seconds']:.1f}s -> {out_path} ===", flush=True)


if __name__ == "__main__":
    main()
