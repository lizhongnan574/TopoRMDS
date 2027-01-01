"""Generate all 7 IEEE TCBB publication-quality (300 DPI) figures.

Combines unified_results.json (unified NVIDIA L4 runs) with tcbb_additions_results.json
(PASTIS-PM2, W-SMACOF real-data baselines, leak-free TopoRMDS+ held-out dSCC, and expanded
250 kb / 3D-FISH ablation).

Outputs crisp 300 DPI PNGs scaled for IEEE two-column figure* width (7.16 in) with larger
fonts so rendered labels stay ~7.5-8.5 pt after scaling, and enforces strictly sequential
figure numbering (Fig. 1 -> Fig. 7), moving A/B compartment segregation to Fig. 4D.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
FIG_DIR = BASE_DIR / "figures"
TCBB_FIG_DIR = BASE_DIR / "TopoRMDS_TCBB_Overleaf" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

COLORS = {
    "ShRec3D": "#adb5bd",
    "ShNeigh1": "#6c757d",
    "PASTIS-PM2": "#e9c46a",
    "W-SMACOF": "#8d99ae",
    "LorDG": "#f77f00",
    "HiC-GNN": "#2a9d8f",
    "GAT-HiC": "#7209b7",
    "TopoRMDS": "#d62828",
    "TopoRMDS+": "#0077b6",
}


def make_fig1() -> None:
    """Fig 1: Noise tail / plug-in weighting mechanism & updated two-term TopoRMDS pipeline."""
    fig = plt.figure(figsize=(11.2, 4.35))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.38], wspace=0.16, left=0.065, right=0.985, top=0.88, bottom=0.16)

    ax1 = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(2026)
    eta = rng.uniform(-0.5, 0.5, 4000)
    raw_rel = 1.0 / (1.0 + eta) - 1.0
    inv_var_w = 1.0 / ((1.0 / (1.0 + eta)) ** 2 + 0.05)
    inv_var_w /= np.mean(inv_var_w)

    bins = np.linspace(-0.45, 1.2, 40)
    ax1.hist(raw_rel, bins=bins, density=True, alpha=0.55, color="#6c757d", label="Unweighted $d=1/F$ ($\\eta=0.5$)")
    ax1.hist(raw_rel, bins=bins, weights=inv_var_w, density=True, alpha=0.58, color="#d62828", label="Inv.-var. weight $w \\propto (d^2+0.05)^{-1}$")
    ax1.axvline(0.0, color="black", linestyle="--", lw=1.0)
    ax1.set_xlabel("Relative Distance Error $(d_{\\mathrm{obs}} - d_{\\mathrm{true}}) / d_{\\mathrm{true}}$")
    ax1.set_ylabel("Normalized Density")
    ax1.set_title("A. $1/F$ Noise Tail & Plug-in Weighting", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)
    ax1.grid(axis="y", alpha=0.22)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_xlim(0, 10.9)
    ax2.set_ylim(0, 6.0)
    ax2.set_title("B. Two-Term Monotone TopoRMDS / TopoRMDS+ Pipeline", loc="left", fontweight="bold")

    def _box(x, y, w, h, text, fc="#f8f9fa", ec="#343a40", lw=1.3):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.11,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax2.add_patch(rect)
        ax2.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.4, linespacing=1.28)

    def _arrow(x1, y1, x2, y2):
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#495057", lw=1.4))

    _box(0.10, 2.05, 1.98, 1.90, "Hi-C Matrix $F$\nMedian-norm $d_{ij}$\n(med $=1$ on $\\Omega$)\nWarm-start $X^{(0)}$", fc="#edf2f4", ec="#495057")
    _box(2.48, 3.60, 3.05, 1.55, "Term 1: Observed $\\Omega$\n$w_{ij}^{(0)} \\propto (d_{ij}^2+0.05)^{-1}$\n+ Smooth Cauchy loss (fixed $\\tau$)", fc="#ffe5e5", ec="#d62828")
    _box(2.48, 1.00, 3.05, 1.55, "Term 2: Non-Collision\nUnobserved $(i,j)\\notin\\Omega$\nHill gate $w_{\\mathrm{rep}}(c)$ + cKDTree", fc="#e0f2fe", ec="#0077b6")
    _box(5.96, 1.85, 2.60, 2.30, "Hybrid Monotone MM\nRidge-$\\delta$ Guttman step\n+ Suff.-dec. proximal\nsafeguard (Thm. 1)\n(Brent $\\alpha\\in[0.5,1.5]$ in +)", fc="#e8f5e9", ec="#2a9d8f", lw=1.6)
    _box(8.98, 2.15, 1.80, 1.70, "3D Structure\n$X \\in \\mathbb{R}^{N\\times 3}$\nDense ≤ 650\nPCG > 650", fc="#f1faee", ec="#1d3557", lw=1.5)

    for yt in (4.37, 1.77):
        _arrow(2.13, 3.0, 2.42, yt)
        _arrow(5.58, yt, 5.90, 3.0)
    _arrow(8.62, 3.0, 8.92, 3.0)

    fig.savefig(FIG_DIR / "fig1_framework_overview.png", dpi=300)
    plt.close(fig)


def make_fig2(results: dict, adds: dict) -> None:
    """Fig 2: 2x2 simulated benchmarks (5 regimes, all 9 methods) & stress tests."""
    exp1 = results["exp1_simulated"]
    pastis1 = adds["exp1_pastis"]
    gnn1 = adds["exp1_gnn"]
    main_cases = exp1["main_cases"]
    by_s: dict[str, list[dict]] = {}
    for c in main_cases:
        by_s.setdefault(c["scenario"], []).append(c)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.8))
    fig.subplots_adjust(left=0.072, right=0.98, bottom=0.09, top=0.92, wspace=0.22, hspace=0.36)

    # Panel A: 5 Simulated Regimes (all 9 methods incl. PASTIS-PM2, HiC-GNN, GAT-HiC)
    ax_a = axes[0, 0]
    suites = [
        ("main_summary", "main", "Std.\n(72)"),
        ("tad_summary", "tad", "TAD\n(20)"),
        ("sparse_summary", "sparse", "Sparse\n(20)"),
        ("outlier_summary", "outlier", "5% Out.\n(20)"),
        ("non1d_summary", "non1d", "Non-1/d\n(20)"),
    ]
    bar_m = ["ShRec3D", "ShNeigh1", "PASTIS-PM2", "W-SMACOF", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]
    x_s = np.arange(len(suites))
    w = 0.88 / len(bar_m)
    for k, m in enumerate(bar_m):
        if m == "PASTIS-PM2":
            vals = [pastis1[pk]["mean"] for _, pk, _ in suites]
        elif m in ("HiC-GNN", "GAT-HiC"):
            vals = [gnn1[pk][m]["mean"] for _, pk, _ in suites]
        else:
            vals = [exp1[sk][m]["mean"] for sk, _, _ in suites]
        ax_a.bar(x_s + (k - 0.5 * (len(bar_m) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax_a.set_xticks(x_s, [lbl for _, _, lbl in suites], fontsize=8.4)
    ax_a.set_ylim(0, 1.02)
    ax_a.set_ylabel("Mean Procrustes nRMSD ↓")
    ax_a.set_title("A. Five Simulated Regimes (9 Methods, Mean nRMSD ↓)", loc="left", fontweight="bold")
    ax_a.legend(loc="upper left", ncols=3, frameon=False, fontsize=6.8, columnspacing=0.75, handletextpad=0.35)
    ax_a.grid(axis="y", alpha=0.22)

    # Panel B: Multiplicative Noise Stress (Random Walk, k=25)
    ax_b = axes[0, 1]
    sids = ["randwalkdata2_k25_noise0", "randwalkdata2_k25_noise0.25", "randwalkdata2_k25_noise0.5"]
    xs_b = np.arange(len(sids))
    line_specs = [
        ("ShRec3D", ":", "v", 1.7),
        ("ShNeigh1", "--", "s", 1.8),
        ("LorDG", "--", "d", 1.8),
        ("TopoRMDS", "-", "o", 2.3),
        ("TopoRMDS+", "-", "P", 2.0),
    ]
    for m, ls, mk, lw in line_specs:
        meds = [np.median([c["methods"][m]["normalized_rmsd"] for c in by_s[s]]) for s in sids]
        ax_b.plot(xs_b, meds, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.8)
    ax_b.set_xticks(xs_b, ["0.00", "0.25", "0.50"])
    ax_b.set_xlabel("Multiplicative Noise Amplitude $\\eta$")
    ax_b.set_ylabel("Median nRMSD ↓")
    ax_b.set_title("B. Multiplicative Noise (Random Walk, $k=25$)", loc="left", fontweight="bold")
    ax_b.set_ylim(0, 0.56)
    ax_b.legend(frameon=False, loc="upper left", ncols=2, fontsize=8.0)
    ax_b.grid(axis="y", alpha=0.22)

    # Panel C: Power-Law Misspecification
    ax_c = axes[1, 0]
    am = exp1["alpha_misspec"]
    alphas = am["alphas"]
    for m, ls, mk, lw in line_specs:
        if m in am["by_alpha"][str(alphas[0])]:
            ys = [am["by_alpha"][str(a)][m]["mean"] for a in alphas]
            ax_c.plot(alphas, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.8)
    ax_c.set_xticks(alphas, [f"{a:.2f}" for a in alphas])
    ax_c.set_xlabel("True Power-Law Exponent $\\alpha_{\\mathrm{true}}$")
    ax_c.set_ylabel("Mean 3D nRMSD ↓")
    ax_c.set_title("C. Power-Law Misspecification (TopoRMDS+)", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, loc="upper right", ncols=2, fontsize=8.0)
    ax_c.grid(axis="y", alpha=0.22)

    # Panel D: Shortcut Black-Hole Stress Test
    ax_d = axes[1, 1]
    sc = exp1["shortcut_stress"]
    fps = sc["fp_rates"]
    xs_d = np.arange(len(fps))
    sc_specs = [
        ("ShRec3D", ":", "v", 1.7),
        ("ShNeigh1", "--", "s", 1.8),
        ("W-SMACOF", ":", "x", 1.8),
        ("LorDG", "--", "d", 1.8),
        ("TopoRMDS", "-", "o", 2.3),
        ("TopoRMDS+", "-", "P", 2.0),
    ]
    for m, ls, mk, lw in sc_specs:
        if m in sc["by_rate"][str(fps[0])]:
            ys = [sc["by_rate"][str(fp)][m]["mean"] for fp in fps]
            ax_d.plot(xs_d, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.8)
    ax_d.set_xticks(xs_d, [f"{100*fp:g}%" for fp in fps])
    ax_d.set_xlabel("Spurious Long-Range False-Positive Rate")
    ax_d.set_ylabel("Mean 3D nRMSD ↓ (20 Cases)")
    ax_d.set_title("D. Spurious Long-Range Shortcut Stress Test", loc="left", fontweight="bold")
    ax_d.legend(frameon=False, loc="lower right", ncols=2, fontsize=7.8)
    ax_d.grid(axis="y", alpha=0.22)

    fig.savefig(FIG_DIR / "fig2_simulated_benchmarks.png", dpi=300)
    plt.close(fig)


def make_fig3(results: dict, adds: dict) -> None:
    """Fig 3: GM12878 Dual-Enzyme (4 resolutions incl. 100k, 7 methods) + 250kb chrX 3D overlay."""
    exp2 = results["exp2_gm12878_dual"]
    res_data = exp2["resolutions"]
    add_settings = adds["exp2_gm12878_add"]["settings"]
    sum_100k = adds["exp_100k"]["dual_23chroms"]["summary"]
    res_list = ["1000k", "500k", "250k", "100k"]
    methods = ["ShRec3D", "ShNeigh1", "PASTIS-PM2", "W-SMACOF", "LorDG", "TopoRMDS", "TopoRMDS+"]

    def _get_val(r: str, m: str, metric: str) -> float:
        if r == "100k":
            return float(sum_100k[m][metric])
        if m in ("W-SMACOF", "PASTIS-PM2"):
            return float(add_settings[f"{r}_ICE"]["summary"][m][metric])
        if m == "TopoRMDS+" and metric == "mean_heldout_dscc":
            return float(add_settings[f"{r}_ICE"]["summary"]["TopoRMDS+_leakfree_heldout_dscc"])
        return float(res_data[r]["summary"][m][metric])

    fig = plt.figure(figsize=(11.8, 7.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.12], hspace=0.36, wspace=0.26, left=0.068, right=0.985, top=0.875, bottom=0.055)

    for p_idx, (metric, ylabel, title) in enumerate([
        ("mean_cross_nrmsd", "Cross-Enzyme nRMSD ↓", "A. Cross-Enzyme nRMSD ↓"),
        ("mean_cross_dscc", "Cross-Enzyme dSCC ↑", "B. Cross-Enzyme dSCC ↑"),
        ("mean_heldout_dscc", "10% Held-out dSCC ↑", "C. Held-out Prediction ↑"),
    ]):
        ax = fig.add_subplot(gs[0, p_idx])
        x = np.arange(len(res_list))
        w = 0.84 / len(methods)
        for k, m in enumerate(methods):
            vals = [_get_val(r, m, metric) for r in res_list]
            ax.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
        ax.set_xticks(x, res_list)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        if p_idx > 0:
            ax.set_ylim(0.30, 1.03)
        ax.grid(axis="y", alpha=0.22)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.965), ncols=7, frameon=False, fontsize=8.2, columnspacing=1.0, handletextpad=0.4)

    overlay = exp2["chrx_250k_overlay"]
    for c_idx, m in enumerate(["ShRec3D", "ShNeigh1", "TopoRMDS"]):
        ax3 = fig.add_subplot(gs[1, c_idx], projection="3d")
        h_xyz = np.asarray(overlay[m]["mboi"])
        n_xyz = np.asarray(overlay[m]["dpnii_aligned"])
        ax3.plot(*h_xyz.T, color="#d62828", lw=1.25, alpha=0.85, label="MboI")
        ax3.plot(*n_xyz.T, color="#0077b6", lw=1.25, alpha=0.78, label="DpnII (aligned)")
        rad = np.ptp(h_xyz, axis=0).max() * 0.55
        mid = 0.5 * (h_xyz.min(axis=0) + h_xyz.max(axis=0))
        ax3.set(xlim=(mid[0] - rad, mid[0] + rad), ylim=(mid[1] - rad, mid[1] + rad), zlim=(mid[2] - rad, mid[2] + rad))
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(20, -55)
        ax3.set_axis_off()
        ax3.set_title(f"D{c_idx+1}. chrX (250 kb) · {m}\nnRMSD={overlay[m]['cross_nrmsd']:.3f}, dSCC={overlay[m]['cross_dscc']:.3f}", fontsize=9.4, fontweight="bold")
        if c_idx == 0:
            ax3.legend(loc="upper left", frameon=False, fontsize=8.2)

    fig.savefig(FIG_DIR / "fig3_gm12878_dual_enzyme.png", dpi=300)
    plt.close(fig)


def make_fig4_selffit_ab(results: dict, adds: dict) -> None:
    """Fig 4: GM12878 Self-Fit fidelity (4 resolutions, 250 kb & 100 kb curves) + 3D A/B Purity (D)."""
    res_data = results["exp2_gm12878_dual"]["resolutions"]
    add_settings = adds["exp2_gm12878_add"]["settings"]
    d100_dual = adds["exp_100k"]["dual_23chroms"]
    sum_100k = d100_dual["summary"]
    rows_100 = d100_dual["chromosomes"]
    ab_ref = results["exp2_gm12878_dual"]["ab_compartment_500k"]
    ab_add = adds["exp2_gm12878_add"]["ab_compartment_500k"]
    methods = ["ShRec3D", "ShNeigh1", "PASTIS-PM2", "W-SMACOF", "LorDG", "TopoRMDS", "TopoRMDS+"]

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.3))
    fig.subplots_adjust(left=0.068, right=0.985, top=0.875, bottom=0.10, wspace=0.22, hspace=0.38)

    # Panel A: Mean Self-Fit dSCC across 4 resolutions (1000k -> 100k)
    ax_a = axes[0, 0]
    res_list = ["1000k", "500k", "250k", "100k"]
    x = np.arange(len(res_list))
    w = 0.84 / len(methods)
    for k, m in enumerate(methods):
        vals = []
        for r in res_list:
            if r == "100k":
                vals.append(float(sum_100k[m]["mean_self_dscc"]))
            elif m in ("W-SMACOF", "PASTIS-PM2"):
                vals.append(float(add_settings[f"{r}_ICE"]["summary"][m]["mean_self_dscc"]))
            else:
                vals.append(float(res_data[r]["summary"][m]["mean_self_dscc"]))
        ax_a.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax_a.set_xticks(x, res_list)
    ax_a.set_ylim(0.22, 1.00)
    ax_a.set_ylabel("Mean Self-Fit dSCC ↑")
    ax_a.set_title("A. 23-Chr Mean Self-Fit (Result vs. Input $1/F$)", loc="left", fontweight="bold")
    ax_a.grid(axis="y", alpha=0.22)

    # Panel B & C: Per-chromosome Self-Fit curves at 250 kb and 100 kb
    line_specs = [
        ("ShRec3D", ":", "v", 1.3),
        ("ShNeigh1", "--", "s", 1.4),
        ("PASTIS-PM2", "-.", "^", 1.4),
        ("LorDG", "--", "d", 1.5),
        ("TopoRMDS", "-", "o", 1.8),
        ("TopoRMDS+", "-", "P", 1.6),
    ]
    rows_250 = res_data["250k"]["chromosomes"]
    x_chr = np.arange(len(rows_250))
    chr_labels = [r["chrom"].replace("chr", "") for r in rows_250]
    for m, ls, mk, lw in line_specs:
        if m in ("W-SMACOF", "PASTIS-PM2"):
            ys = add_settings["250k_ICE"]["summary"][m]["self_dscc_mboi_vals"]
        else:
            ys = [r["methods"][m]["self_dscc_mboi"] for r in rows_250]
        axes[0, 1].plot(x_chr, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=3.8)
    axes[0, 1].set_xticks(x_chr, chr_labels, fontsize=7.6)
    axes[0, 1].set_xlabel("Human Chromosome (GM12878 MboI 250 kb)")
    axes[0, 1].set_ylabel("Self-Fit dSCC ↑")
    axes[0, 1].set_title("B. Per-Chromosome Self-Fit at 250 kb", loc="left", fontweight="bold")
    axes[0, 1].grid(axis="y", alpha=0.22)

    chr_labels_100 = [r["chrom"].replace("chr", "") for r in rows_100]
    x_chr_100 = np.arange(len(rows_100))
    for m, ls, mk, lw in line_specs:
        ys = [r["methods"][m]["self_dscc_mboi"] for r in rows_100]
        axes[1, 0].plot(x_chr_100, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=3.8)
    axes[1, 0].set_xticks(x_chr_100, chr_labels_100, fontsize=7.6)
    axes[1, 0].set_xlabel("Human Chromosome (GM12878 MboI 100 kb)")
    axes[1, 0].set_ylabel("Self-Fit dSCC ↑")
    axes[1, 0].set_title("C. Per-Chromosome Self-Fit at 100 kb", loc="left", fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.22)

    # Panel D: Cross-enzyme 3D A/B compartment segregation purity (k=10, 500 kb)
    ax_d = axes[1, 1]
    ab_vals = []
    ab_labels = []
    short_map = {
        "ShRec3D": "ShRec3D",
        "ShNeigh1": "ShNeigh1",
        "PASTIS-PM2": "PASTIS\nPM2",
        "W-SMACOF": "W-\nSMACOF",
        "LorDG": "LorDG",
        "TopoRMDS": "Topo\nRMDS",
        "TopoRMDS+": "Topo\nRMDS+",
    }
    for m in methods:
        vals = ab_add[m]["k10_values"] if m in ("W-SMACOF", "PASTIS-PM2") else ab_ref[m]["k10_values"]
        ab_vals.append(vals)
        ab_labels.append(short_map[m])
    bp = ax_d.boxplot(ab_vals, patch_artist=True, tick_labels=ab_labels)
    ax_d.tick_params(axis="x", labelsize=7.7)
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.78)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax_d.axhline(0.50, color="gray", linestyle="--", lw=1.0, label="Random mixing (0.50)")
    ax_d.set_ylim(0.45, 0.97)
    ax_d.set_ylabel("3D $k$-NN Purity ($k=10$) ↑")
    ax_d.set_title("D. 3D A/B Compartment Segregation (500 kb)", loc="left", fontweight="bold")
    ax_d.legend(frameon=False, loc="lower left", fontsize=8.0)
    ax_d.grid(axis="y", alpha=0.22)

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.965), ncols=7, frameon=False, fontsize=8.2, columnspacing=1.0, handletextpad=0.4)
    fig.savefig(FIG_DIR / "fig4_gm12878_self_fit.png", dpi=300)
    plt.close(fig)


def make_fig5_fish(results: dict, adds: dict) -> None:
    """Fig 5: Bintu et al. (2018) 3D-FISH validation (9 methods, long-range stratified + 30 single cells)."""
    exp3 = results["exp3_bintu_fish"]
    ens = exp3["ensemble"]
    ens_add = adds["exp3_fish_add"]["ensemble"]
    sc_cases = exp3["single_cell_cases"]
    sc_add = adds["exp3_fish_add"]["single_cell_summary"]
    methods = ["ShRec3D", "ShNeigh1", "PASTIS-PM2", "W-SMACOF", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]

    fig = plt.figure(figsize=(11.8, 4.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1.48, 0.78, 0.78], wspace=0.24, left=0.058, right=0.985, top=0.81, bottom=0.16)

    # Panel A: Long-range (21-64 bin) ensemble dSCC + 1D decay null markers
    ax1 = fig.add_subplot(gs[0, 0])
    cls = ["IMR90", "A549", "HCT116"]
    x = np.arange(len(cls))
    w = 0.86 / len(methods)
    for k, m in enumerate(methods):
        if m in ("W-SMACOF", "PASTIS-PM2"):
            vals = [ens_add[cl][m]["long_21_64"] for cl in cls]
        else:
            vals = [ens[cl]["methods"][m]["long_21_64"] for cl in cls]
        ax1.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    for ci, cl in enumerate(cls):
        nv = ens[cl]["decay_null"]["long_21_64"]
        ax1.plot([ci - 0.42, ci + 0.42], [nv, nv], color="black", linestyle="--", lw=1.2, label="1D Decay Null" if ci == 0 else None)
    ax1.set_xticks(x, cls)
    ax1.set_ylim(0.25, 1.03)
    ax1.set_ylabel("Long-Range (21–64) dSCC ↑")
    ax1.set_title("A. Ensemble Long-Range FISH", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: 30 Single-Cell chr21 nRMSD boxplot (all 9 methods)
    ax2 = fig.add_subplot(gs[0, 1])
    short_map = {
        "ShRec3D": "SR3D", "ShNeigh1": "ShN1", "PASTIS-PM2": "PM2", "W-SMACOF": "WSM",
        "LorDG": "LorDG", "HiC-GNN": "HGNN", "GAT-HiC": "GAT", "TopoRMDS": "TRMDS", "TopoRMDS+": "TR+",
    }
    data_bp = [
        sc_add[m]["values"] if m in ("W-SMACOF", "PASTIS-PM2") else [c["methods"][m]["normalized_rmsd"] for c in sc_cases]
        for m in methods
    ]
    bp = ax2.boxplot(data_bp, patch_artist=True, tick_labels=[short_map[m] for m in methods])
    ax2.tick_params(axis="x", labelsize=7.2)
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.78)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax2.set_ylabel("True 3D nRMSD ↓")
    ax2.set_title("B. 30 Single-Cell chr21 Traces", loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)

    gal = exp3["gallery"]
    truth = np.asarray(gal["truth"])
    rad = np.ptp(truth, axis=0).max() * 0.55
    mid = 0.5 * (truth.min(axis=0) + truth.max(axis=0))
    for idx_g, (key, title_g) in enumerate([("ShNeigh1", f"C. ShNeigh1\nnRMSD={gal['sn1_nrmsd']:.3f}"), ("TopoRMDS", f"D. TopoRMDS\nnRMSD={gal['topo_nrmsd']:.3f}")]):
        ax3 = fig.add_subplot(gs[0, 2 + idx_g], projection="3d")
        pred = np.asarray(gal[key])
        ax3.plot(*truth.T, color="#adb5bd", lw=1.2, alpha=0.8, label="FISH Truth")
        ax3.plot(*pred.T, color=COLORS[key], lw=1.4, alpha=0.92, label=key)
        ax3.scatter(*truth.T, c=np.arange(len(truth)), cmap="viridis", s=10, depthshade=False)
        ax3.set(xlim=(mid[0] - rad, mid[0] + rad), ylim=(mid[1] - rad, mid[1] + rad), zlim=(mid[2] - rad, mid[2] + rad))
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(20, -55)
        ax3.set_axis_off()
        ax3.set_title(title_g, fontsize=9.0, fontweight="bold")
        if idx_g == 0:
            ax3.legend(loc="upper left", frameon=False, fontsize=7.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, 0.965), ncols=5, frameon=False, fontsize=8.0, columnspacing=1.1, handletextpad=0.45)
    fig.savefig(FIG_DIR / "fig5_bintu_fish_validation.png", dpi=300)
    plt.close(fig)


def make_fig6_gm12878(results: dict, adds: dict) -> None:
    """Fig 6: GM12878 4x3 held-out dSCC (12 datasets, 9 methods incl. 100kb) + runtime scalability."""
    recs = list(results["exp4_gm12878"]["records"])
    grid_add = {(r["resolution"], r["chrom"]): r["methods"] for r in adds["exp4_grid_add"]}
    grid_100 = {r["chrom"]: r for r in adds["exp_100k"]["grid_100k"]}
    recs_100 = [grid_100[ch] for ch in ("chr4", "chr18", "chr19") if ch in grid_100]
    all_recs = recs + recs_100
    scale = results["exp5_ablation_and_scale"]["scalability"]
    methods = ["ShRec3D", "ShNeigh1", "PASTIS-PM2", "W-SMACOF", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.85, 1.0]})
    fig.subplots_adjust(left=0.056, right=0.985, top=0.815, bottom=0.19, wspace=0.18)

    x = np.arange(len(all_recs))
    w = 0.86 / len(methods)
    for k, m in enumerate(methods):
        xs_k = []
        vals_k = []
        oom_xs = []
        for idx_r, r in enumerate(all_recs):
            xp = idx_r + (k - 0.5 * (len(methods) - 1)) * w
            if r["resolution"] == "100kb":
                mk = "TopoRMDS+_leakfree" if m == "TopoRMDS+" else m
                d = r["methods"][mk]
                if d.get("status") == "ok" and d.get("heldout_dscc") is not None:
                    xs_k.append(xp)
                    vals_k.append(float(d["heldout_dscc"]))
                else:
                    oom_xs.append(xp)
            else:
                g = grid_add[(r["resolution"], r["chrom"])]
                xs_k.append(xp)
                if m in ("W-SMACOF", "PASTIS-PM2"):
                    vals_k.append(float(g[m]["heldout_dscc"]))
                elif m == "TopoRMDS+":
                    vals_k.append(float(g["TopoRMDS+_leakfree"]["heldout_dscc"]))
                else:
                    vals_k.append(float(r["methods"][m]["heldout_dscc"]))
        ax1.bar(xs_k, vals_k, width=w * 0.9, color=COLORS[m], label=m)
        for ox in oom_xs:
            ax1.bar([ox], [0.06], bottom=[0.40], width=w * 0.9, facecolor="#ffd6d6", edgecolor="#d62828", hatch="///", lw=0.7)
            ax1.text(ox, 0.475, "OOM", color="#b00020", fontsize=5.8, fontweight="bold", ha="center", va="bottom", rotation=90)

    def _short_res(res: str) -> str:
        return {"1mb": "1M", "500kb": "500k", "250kb": "250k", "100kb": "100k"}.get(res, res)

    ax1.set_xticks(x, [f"{r['chrom'].replace('chr', 'c')}\n{_short_res(r['resolution'])}\n({r['n_loci']})" for r in all_recs], fontsize=7.0)
    ax1.set_ylim(0.40, 1.03)
    ax1.set_ylabel("10% Held-out Edge dSCC ↑")
    ax1.set_title("A. GM12878 4×3 Held-out Grid (1 Mb–100 kb, Mask-Aware GNNs)", loc="left", fontweight="bold")
    ax1.axvline(8.5, color="#495057", linestyle="--", lw=1.0, alpha=0.65)
    ax1.grid(axis="y", alpha=0.22)

    for m, ls, mk in [
        ("ShRec3D", ":", "v"),
        ("ShNeigh1", "--", "s"),
        ("LorDG", "--", "d"),
        ("TopoRMDS", "-", "o"),
        ("TopoRMDS+", "-", "P"),
    ]:
        xs_m = [r["N"] for r in scale if r.get(m) is not None]
        ys_m = [r[m] for r in scale if r.get(m) is not None]
        ax2.plot(xs_m, ys_m, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=1.9, ms=5.2)
    ax2.axvline(650, color="#495057", linestyle=":", lw=1.2)
    ax2.text(680, 0.015, "Dense $\\to$ PCG\n($N=650$)", fontsize=7.6, color="#495057", va="bottom")
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of Genomic Loci $N$")
    ax2.set_ylabel("Runtime (s, log scale)")
    ax2.set_title("B. Single-Thread Runtime Scalability", loc="left", fontweight="bold")
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(frameon=False, loc="upper left", ncols=2, fontsize=7.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.50, 0.965), ncols=5, frameon=False, fontsize=8.0, columnspacing=1.1, handletextpad=0.45)
    fig.savefig(FIG_DIR / "fig6_gm12878_and_scalability.png", dpi=300)
    plt.close(fig)


def make_fig7_ablation_conv(results: dict, adds: dict) -> None:
    """Fig 7: Expanded component ablation (incl. GM12878 250kb & Bintu 30 SC), sensitivity, & convergence."""
    exp5 = results["exp5_ablation_and_scale"]
    abl = exp5["ablation"]
    abl_ext = adds["ablation_ext"]
    sens = exp5["sensitivity"]
    conv = exp5["convergence"]

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.15), gridspec_kw={"width_ratios": [1.30, 1.05, 1.00]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.19, wspace=0.50)

    # Panel A: Expanded Component Ablation (5 suites incl. GM12878 250kb & Bintu 30 SC)
    ax1 = axes[0]
    variants = list(abl.keys())
    x = np.arange(len(variants))
    w = 0.165
    ax1.bar(x - 2 * w, [abl[v]["main_mean"] for v in variants], width=w, color="#d62828", label="Main 72")
    ax1.bar(x - 1 * w, [abl[v]["outlier_mean"] for v in variants], width=w, color="#9d4edd", label="5% Out. (20)")
    ax1.bar(x + 0 * w, [abl[v]["gm12878_1000k_mean"] for v in variants], width=w, color="#0077b6", label="GM1k (23)")
    ax1.bar(x + 1 * w, [abl_ext[v]["gm12878_250k_cross_nrmsd"] for v in variants], width=w, color="#457b9d", label="GM250 (23)")
    ax1.bar(x + 2 * w, [abl_ext[v]["bintu_sc30_median_nrmsd"] for v in variants], width=w, color="#2a9d8f", label="FISH SC30")
    short_v = [v.replace("Unweighted SMACOF", "Unwt.\nSMACOF").replace("Full TopoRMDS", "Full\nTRMDS").replace("w/o ", "w/o\n") for v in variants]
    ax1.set_xticks(x, short_v, fontsize=7.6)
    ax1.set_ylabel("Error (Mean or SC Median nRMSD ↓)")
    ax1.set_ylim(0, 0.67)
    ax1.set_title("A. Expanded Component Ablation", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.0, ncols=2, loc="upper left", columnspacing=0.7, handletextpad=0.35)
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: 2-Param Sensitivity (+/-50%)
    ax2 = axes[1]
    mults = [0.5, 0.75, 1.0, 1.25, 1.5]
    ax2.plot(mults, [sens["tau_scale"][str(m)] for m in mults], label="$\\tau$ (std.)", color="#0077b6", marker="s", lw=1.9)
    ax2.plot(mults, [sens["rep_scale"][str(m)] for m in mults], label="$w_{\\mathrm{rep}}$ (std.)", color="#d62828", marker="o", lw=1.9)
    ax2.plot(mults, [sens["rep_scale_sparse"][str(m)] for m in mults], label="$w_{\\mathrm{rep}}$ (sparse)", color="#2a9d8f", linestyle="-.", marker="^", lw=1.7)
    ax2.axvline(1.0, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax2.set_xticks(mults, [f"{m:g}x" for m in mults])
    ax2.set_ylim(0.11, 0.295)
    ax2.set_xlabel("Perturbation Factor")
    ax2.set_ylabel("Mean nRMSD ↓ (Std. / Sparse)")
    ax2.set_title("B. Hyperparameter Sensitivity ($\\pm 50\\%$)", loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#0077b6")
    ax2_r.plot(mults, [sens["tau_scale_shortcut2pct"][str(m)] for m in mults], label="$\\tau$ (2% FP, right)", color="#0077b6", linestyle="--", marker="s", mfc="white", lw=1.7)
    ax2_r.set_ylim(0.615, 0.720)
    ax2_r.set_ylabel("2% Shortcut nRMSD ↓", color="#0077b6")
    ax2_r.tick_params(axis="y", colors="#0077b6")
    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, frameon=False, fontsize=7.0, loc="center left")

    # Panel C: Monotone MM Convergence (GM12878 chr10 1000k)
    ax3 = axes[2]
    iters = np.arange(len(conv["cmds_trace"]))
    for idx_r, rt in enumerate(conv["rand_traces"]):
        ax3.plot(iters, rt, color="#0077b6", alpha=0.58, lw=1.4, label="5 Random Starts" if idx_r == 0 else None)
    ax3.plot(iters, conv["cmds_trace"], color="#d62828", lw=2.2, label="Classical MDS Init")
    ax3.set_yscale("log")
    ax3.set_xlabel("MM Iteration $t$")
    ax3.set_ylabel("Objective $\\mathcal{J}(X^{(t)})$ (log)")
    v_tot = int(conv.get("cmds_viols", 0)) + int(conv.get("rand_viols", 0))
    ax3.set_title(f"C. Monotone MM ({v_tot} Viols.)", loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="upper right", fontsize=7.6)
    ax3.grid(True, which="both", alpha=0.2)

    fig.savefig(FIG_DIR / "fig7_ablation_biology_convergence.png", dpi=300)
    plt.close(fig)


def sync_tcbb_figures() -> None:
    TCBB_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for png in sorted(FIG_DIR.glob("fig*.png")):
        shutil.copy2(png, TCBB_FIG_DIR / png.name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=BASE_DIR / "unified_results.json")
    parser.add_argument("--additions", type=Path, default=BASE_DIR / "tcbb_additions_results.json")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.input.read_text(encoding="utf-8"))
    adds = json.loads(args.additions.read_text(encoding="utf-8"))
    make_fig1()
    make_fig2(results, adds)
    make_fig3(results, adds)
    make_fig4_selffit_ab(results, adds)
    make_fig5_fish(results, adds)
    make_fig6_gm12878(results, adds)
    make_fig7_ablation_conv(results, adds)
    sync_tcbb_figures()
    print("Generated all 7 IEEE TCBB figures in", FIG_DIR, "and synced to", TCBB_FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
