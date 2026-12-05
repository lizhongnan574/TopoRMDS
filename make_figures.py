"""Generate all 8 publication-quality (300 DPI) figures from unified_results.json."""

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
OVERLEAF_FIG_DIR = BASE_DIR / "TopoRMDS_Overleaf" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "ShRec3D": "#adb5bd",
    "ShNeigh1": "#6c757d",
    "ShNeigh2": "#343a40",
    "W-SMACOF": "#8d99ae",
    "LorDG": "#f77f00",
    "HiC-GNN": "#2a9d8f",
    "GAT-HiC": "#7209b7",
    "TopoRMDS": "#d62828",
    "TopoRMDS+": "#0077b6",
}


def make_fig1(results: dict) -> None:
    """Fig 1: Noise tail mechanism & clean TopoRMDS pipeline."""
    fig = plt.figure(figsize=(14.0, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.18, left=0.06, right=0.98, top=0.86, bottom=0.14)

    ax1 = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(2026)
    eta = rng.uniform(-0.5, 0.5, 4000)
    raw_rel = 1.0 / (1.0 + eta) - 1.0
    inv_var_w = 1.0 / ((1.0 / (1.0 + eta)) ** 2 + 0.05)
    inv_var_w /= np.mean(inv_var_w)

    bins = np.linspace(-0.45, 1.2, 42)
    ax1.hist(raw_rel, bins=bins, density=True, alpha=0.55, color="#6c757d", label="Unweighted $d=1/F$ error ($\\eta=0.5$)")
    ax1.hist(raw_rel, bins=bins, weights=inv_var_w, density=True, alpha=0.55, color="#d62828", label="Inverse-variance weighted ($w \\propto 1/d^2$)")
    ax1.axvline(0.0, color="black", linestyle="--", lw=1.0)
    ax1.set_xlabel("Relative Distance Error $(d_{\\mathrm{obs}} - d_{\\mathrm{true}}) / d_{\\mathrm{true}}$")
    ax1.set_ylabel("Normalized Density")
    ax1.set_title("A. Right-Tail $1/F$ Noise Amplification & Variance Stabilization", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(axis="y", alpha=0.22)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    ax2.set_xlim(0, 10.6)
    ax2.set_ylim(0, 6)
    ax2.set_title("B. Unified TopoRMDS & TopoRMDS+ Reconstruction Pipeline", loc="left", fontweight="bold")

    def _box(x, y, w, h, text, fc="#f8f9fa", ec="#343a40", lw=1.3):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax2.add_patch(rect)
        ax2.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.3, linespacing=1.25)

    def _arrow(x1, y1, x2, y2):
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#495057", lw=1.4))

    _box(0.15, 2.25, 1.75, 1.5, "Hi-C Matrix $F$\n(Filter isolated bins\n& Classical MDS init)", fc="#edf2f4", ec="#495057")
    _box(2.55, 4.1, 2.75, 1.25, "1. Observed Contacts $\\Omega$\nInv-Var $1/(d^2+0.05)$\n+ Cauchy Outlier Damping", fc="#ffe5e5", ec="#d62828")
    _box(2.55, 2.35, 2.75, 1.25, "2. Sparse Indirect Prior\n2-Hop Triangle Bounds +\nSoft-Min / Landmarks ($c<0.35$)", fc="#fff3cd", ec="#f77f00")
    _box(2.55, 0.6, 2.75, 1.25, "3. Polymer-Graph & Repulsion\nCosine-Gated Chain + O/E Loops\n+ Non-Collision Hinge", fc="#e0f2fe", ec="#0077b6")
    _box(5.95, 2.05, 2.3, 1.9, "Monotone SMACOF Solver\n$N\\leq 650$: Direct Solve\n$N>650$: Precond. CG\n(+ Brent $\\alpha$ in TopoRMDS+)", fc="#e8f5e9", ec="#2a9d8f", lw=1.6)
    _box(8.85, 2.35, 1.5, 1.3, "3D Coordinates\n$X \\in \\mathbb{R}^{N\\times 3}$\n(Strictly Monotone)", fc="#f1faee", ec="#1d3557", lw=1.5)

    for yt in (4.7, 3.0, 1.2):
        _arrow(1.95, 3.0, 2.48, yt)
        _arrow(5.35, yt, 5.88, 3.0)
    _arrow(8.30, 3.0, 8.78, 3.0)

    fig.suptitle("Figure 1: Noise Error Mechanism and TopoRMDS Methodological Overview", x=0.06, y=0.96, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(FIG_DIR / "fig1_framework_overview.png", dpi=300)
    plt.close(fig)


def make_fig2(results: dict) -> None:
    """Fig 2: Main 16-scenario curves + TAD polymer + ultra-sparse scHi-C."""
    exp1 = results["exp1_simulated"]
    main_cases = exp1["main_cases"]
    by_s = {}
    for c in main_cases:
        by_s.setdefault(c["scenario"], []).append(c)

    families = [
        ("Helix · k=50", ["helixdata2_k50_noise0", "helixdata2_k50_noise0.25", "helixdata2_k50_noise0.5"], ["0.00", "0.25", "0.50"], "Noise amplitude"),
        ("Helix · k=25", ["helixdata2_k25_noise0", "helixdata2_k25_noise0.25", "helixdata2_k25_noise0.5"], ["0.00", "0.25", "0.50"], "Noise amplitude"),
        ("Random walk · k=50", ["randwalkdata_k50_noise0", "randwalkdata_k50_noise0.25", "randwalkdata_k50_noise0.5"], ["0.00", "0.25", "0.50"], "Noise amplitude"),
        ("Random walk · k=25", ["randwalkdata2_k25_noise0", "randwalkdata2_k25_noise0.25", "randwalkdata2_k25_noise0.5"], ["0.00", "0.25", "0.50"], "Noise amplitude"),
        ("Helix · Poisson", ["helixpois_count12", "helixpois_count80"], ["12", "80"], "Poisson scale"),
        ("Random walk · Poisson", ["randwalkpois_count12", "randwalkpois_count80"], ["12", "80"], "Poisson scale"),
    ]
    methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "TopoRMDS", "TopoRMDS+"]
    styles = {
        "ShRec3D": (":", "v", 1.5),
        "ShNeigh1": ("--", "s", 1.7),
        "ShNeigh2": ("-.", "^", 1.7),
        "LorDG": ("--", "d", 1.6),
        "TopoRMDS": ("-", "o", 2.2),
        "TopoRMDS+": ("-", "P", 2.0),
    }

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), sharey=False)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.09, top=0.81, wspace=0.22, hspace=0.38)

    for ax, (title, sids, xlabels, xlabel) in zip([axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1], axes[1, 2]], families):
        xs = np.arange(len(sids))
        for m in methods:
            ls, mk, lw = styles[m]
            meds = [np.median([c["methods"][m]["normalized_rmsd"] for c in by_s[s]]) for s in sids]
            ax.plot(xs, meds, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.0)
        ax.set_xticks(xs, xlabels)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Median nRMSD ↓")
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylim(0, 0.72)
        ax.grid(axis="y", alpha=0.22)

    tad_cases = exp1["tad_cases"]
    tad_sids = ["tad_clean", "tad_noise0.25", "tad_noise0.50", "tad_poisson30"]
    bar_m = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "TopoRMDS", "TopoRMDS+"]
    x_tad = np.arange(len(tad_sids))
    w = 0.82 / len(bar_m)
    ax_tad = axes[0, 3]
    for k, m in enumerate(bar_m):
        meds = [np.median([c["methods"][m]["normalized_rmsd"] for c in tad_cases if c["scenario"] == s]) for s in tad_sids]
        ax_tad.bar(x_tad + (k - 2.5) * w, meds, width=w * 0.9, color=COLORS[m], label=m)
    ax_tad.set_xticks(x_tad, ["Clean", "Noise\n0.25", "Noise\n0.50", "Poisson\n30"])
    ax_tad.set_ylabel("Median nRMSD ↓")
    ax_tad.set_title("TAD-Domain Polymer (20 cases)", loc="left", fontweight="bold")
    ax_tad.grid(axis="y", alpha=0.22)

    sp_cases = exp1["sparse_cases"]
    sp_sids = ["helix_cov0.06", "helix_cov0.10", "randwalk_cov0.06", "randwalk_cov0.10"]
    ax_sp = axes[1, 3]
    for k, m in enumerate(bar_m):
        meds = [np.median([c["methods"][m]["normalized_rmsd"] for c in sp_cases if c["scenario"] == s]) for s in sp_sids]
        ax_sp.bar(x_tad + (k - 2.5) * w, meds, width=w * 0.9, color=COLORS[m], label=m)
    ax_sp.set_xticks(x_tad, ["Helix\n6%", "Helix\n10%", "RW\n6%", "RW\n10%"])
    ax_sp.set_ylabel("Median nRMSD ↓")
    ax_sp.set_title("Ultra-Sparse scHi-C (20 cases)", loc="left", fontweight="bold")
    ax_sp.grid(axis="y", alpha=0.22)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Figure 2: Comprehensive Simulated Benchmarks (112 Core Cases Across Helix, Random Walk, TAD, and Ultra-Sparse Regimes)", x=0.055, y=0.96, ha="left", fontsize=13.5, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.05, 0.91), ncols=6, frameon=False)
    fig.savefig(FIG_DIR / "fig2_simulated_benchmarks.png", dpi=300)
    plt.close(fig)


def make_fig3(results: dict) -> None:
    """Fig 3: GM06990 Dual-Enzyme (1000k, 500k, 200k) with ALL 5 methods present + 200kb chrX 3D overlay."""
    exp2 = results["exp2_gm06990"]
    res_data = exp2["resolutions"]
    res_list = ["1000k", "500k", "200k"]
    methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "TopoRMDS", "TopoRMDS+"]

    fig = plt.figure(figsize=(15.0, 8.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.24, left=0.06, right=0.98, top=0.86, bottom=0.06)

    for p_idx, (metric, ylabel, title) in enumerate([
        ("mean_cross_nrmsd", "Cross-Enzyme nRMSD (lower is better)", "A. Cross-Enzyme 3D Consistency (nRMSD ↓)"),
        ("mean_cross_dscc", "Cross-Enzyme dSCC (higher is better)", "B. Cross-Enzyme Distance Correlation (dSCC ↑)"),
        ("mean_heldout_dscc", "10% Held-out Edge dSCC (higher is better)", "C. Held-out Contact Prediction (1000k & 500k ↑)"),
    ]):
        ax = fig.add_subplot(gs[0, p_idx])
        r_sub = ["1000k", "500k"] if p_idx == 2 else res_list
        x = np.arange(len(r_sub))
        w = 0.78 / len(methods)
        for k, m in enumerate(methods):
            vals = [res_data[r]["summary"][m][metric] for r in r_sub]
            ax.bar(x + (k - 2.0) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
        ax.set_xticks(x, r_sub)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        if p_idx > 0:
            ax.set_ylim(0.5, 1.02)
        ax.grid(axis="y", alpha=0.22)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.915), ncols=5, frameon=False)

    overlay = exp2["chrx_200k_overlay"]
    for c_idx, m in enumerate(["ShRec3D", "ShNeigh1", "TopoRMDS"]):
        ax3 = fig.add_subplot(gs[1, c_idx], projection="3d")
        h_xyz = np.asarray(overlay[m]["hindiii"])
        n_xyz = np.asarray(overlay[m]["ncoi_aligned"])
        ax3.plot(*h_xyz.T, color="#d62828", lw=1.2, alpha=0.85, label="HindIII")
        ax3.plot(*n_xyz.T, color="#0077b6", lw=1.2, alpha=0.75, label="NcoI (aligned)")
        rad = np.ptp(h_xyz, axis=0).max() * 0.55
        mid = 0.5 * (h_xyz.min(axis=0) + h_xyz.max(axis=0))
        ax3.set(xlim=(mid[0] - rad, mid[0] + rad), ylim=(mid[1] - rad, mid[1] + rad), zlim=(mid[2] - rad, mid[2] + rad))
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(20, -55)
        ax3.set_axis_off()
        ax3.set_title(f"D{c_idx+1}. chrX (200 kb) · {m}\nnRMSD={overlay[m]['cross_nrmsd']:.3f}, dSCC={overlay[m]['cross_dscc']:.3f}", fontsize=10, fontweight="bold")
        if c_idx == 0:
            ax3.legend(loc="upper left", frameon=False, fontsize=8.5)

    fig.suptitle("Figure 3: Real Dual-Enzyme GM06990 Hi-C Validation Across 23 Chromosomes (All 5 Methods Complete)", x=0.06, y=0.965, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig3_gm06990_dual_enzyme.png", dpi=300)
    plt.close(fig)


def make_fig4_self_fit(results: dict) -> None:
    """Fig 4: 23-Chromosome Self-Fit Validation (Result vs. Expected Input 1/F)."""
    res_data = results["exp2_gm06990"]["resolutions"]
    methods = ["ShRec3D", "ShNeigh1", "ShNeigh2", "TopoRMDS", "TopoRMDS+"]

    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 1.35], hspace=0.36, wspace=0.20, left=0.06, right=0.985, top=0.86, bottom=0.09)

    # Panel A: 23-chr mean Self-Fit dSCC across 1000k, 500k, 200k
    ax1 = fig.add_subplot(gs[0, 0])
    res_list = ["1000k", "500k", "200k"]
    x = np.arange(len(res_list))
    w = 0.78 / len(methods)
    for k, m in enumerate(methods):
        vals = [res_data[r]["summary"][m]["mean_self_dscc"] for r in res_list]
        ax1.bar(x + (k - 2.0) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax1.set_xticks(x, res_list)
    ax1.set_ylim(0.35, 0.95)
    ax1.set_ylabel("Mean Self-Fit dSCC ↑")
    ax1.set_title("A. 23-Chromosome Mean Self-Fit (Result vs. Expected)", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: Per-chromosome Self-Fit at 1000k (HindIII)
    ax2 = fig.add_subplot(gs[0, 1])
    rows_1000 = res_data["1000k"]["chromosomes"]
    x_chr = np.arange(len(rows_1000))
    chr_labels = [r["chrom"].replace("chr", "") for r in rows_1000]
    for m, ls, mk in [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("ShNeigh2", "-.", "^"), ("TopoRMDS", "-", "o"), ("TopoRMDS+", "-", "P")]:
        ys = [r["methods"][m]["self_dscc_hindiii"] for r in rows_1000]
        ax2.plot(x_chr, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=1.7, ms=4.5)
    ax2.set_xticks(x_chr, chr_labels, fontsize=8.0)
    ax2.set_xlabel("Human Chromosome (GM06990 1000 kb)")
    ax2.set_ylabel("Self-Fit dSCC ↑")
    ax2.set_title("B. Per-Chromosome Self-Fit Fidelity at 1000 kb", loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)

    # Panel C: Per-chromosome Self-Fit at 500k (HindIII)
    ax3 = fig.add_subplot(gs[1, 0])
    rows_500 = res_data["500k"]["chromosomes"]
    for m, ls, mk in [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("ShNeigh2", "-.", "^"), ("TopoRMDS", "-", "o"), ("TopoRMDS+", "-", "P")]:
        ys = [r["methods"][m]["self_dscc_hindiii"] for r in rows_500]
        ax3.plot(x_chr, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=1.7, ms=4.5)
    ax3.set_xticks(x_chr, chr_labels, fontsize=7.5)
    ax3.set_xlabel("Human Chromosome (GM06990 500 kb)")
    ax3.set_ylabel("Self-Fit dSCC ↑")
    ax3.set_title("C. Per-Chromosome Self-Fit Fidelity at 500 kb", loc="left", fontweight="bold")
    ax3.grid(axis="y", alpha=0.22)

    # Panel D: Per-chromosome Self-Fit at 200k (HindIII)
    ax4 = fig.add_subplot(gs[1, 1])
    rows_200 = res_data["200k"]["chromosomes"]
    for m, ls, mk in [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("ShNeigh2", "-.", "^"), ("TopoRMDS", "-", "o"), ("TopoRMDS+", "-", "P")]:
        ys = [r["methods"][m]["self_dscc_hindiii"] for r in rows_200]
        ax4.plot(x_chr, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=1.7, ms=4.5)
    ax4.set_xticks(x_chr, chr_labels, fontsize=8.0)
    ax4.set_xlabel("Human Chromosome (GM06990 200 kb)")
    ax4.set_ylabel("Self-Fit dSCC ↑")
    ax4.set_title("D. Per-Chromosome Self-Fit Fidelity at 200 kb", loc="left", fontweight="bold")
    ax4.grid(axis="y", alpha=0.22)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.915), ncols=5, frameon=False)
    fig.suptitle("Figure 4: 23-Chromosome Self-Fit Validation Against Expected Input Hi-C Distances (GM06990)", x=0.06, y=0.965, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig4_gm06990_self_fit.png", dpi=300)
    plt.close(fig)


def make_fig5_fish(results: dict) -> None:
    """Fig 5: Bintu et al. (2018) 3D-FISH microscopy validation."""
    exp3 = results["exp3_bintu_fish"]
    ens = exp3["ensemble"]
    sc_cases = exp3["single_cell_cases"]
    all_m = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]
    methods = [m for m in all_m if m in ens["IMR90"]["methods"]]

    fig = plt.figure(figsize=(15.8, 5.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.35, 0.85, 0.85], wspace=0.25, left=0.05, right=0.985, top=0.80, bottom=0.14)

    ax1 = fig.add_subplot(gs[0, 0])
    cls = ["IMR90", "A549", "HCT116"]
    x = np.arange(len(cls))
    w = 0.84 / len(methods)
    for k, m in enumerate(methods):
        vals = [ens[cl]["methods"][m]["fish_dscc"] for cl in cls]
        ax1.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax1.set_xticks(x, cls)
    ax1.set_ylim(0.5, 1.0)
    ax1.set_ylabel("Ensemble 3D-FISH dSCC ↑")
    ax1.set_title("A. Ensemble FISH Distance Correlation", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)

    ax2 = fig.add_subplot(gs[0, 1])
    short_map = {"ShRec3D": "SR3D", "ShNeigh1": "SN1", "ShNeigh2": "SN2", "LorDG": "LorDG", "HiC-GNN": "HGNN", "GAT-HiC": "GAT", "TopoRMDS": "TRMDS", "TopoRMDS+": "TR+"}
    data_bp = [[c["methods"][m]["normalized_rmsd"] for c in sc_cases] for m in methods]
    bp = ax2.boxplot(data_bp, patch_artist=True, tick_labels=[short_map[m] for m in methods])
    ax2.tick_params(axis="x", labelsize=7.5)
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax2.set_ylabel("True 3D nRMSD ↓")
    ax2.set_title("B. 30 Real Single-Cell chr21 Shapes", loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)

    gal = exp3["gallery"]
    truth = np.asarray(gal["truth"])
    rad = np.ptp(truth, axis=0).max() * 0.55
    mid = 0.5 * (truth.min(axis=0) + truth.max(axis=0))
    for idx_g, (key, title_g) in enumerate([("ShNeigh1", f"C. ShNeigh1\nnRMSD={gal['sn1_nrmsd']:.3f}"), ("TopoRMDS", f"D. TopoRMDS\nnRMSD={gal['topo_nrmsd']:.3f}")]):
        ax3 = fig.add_subplot(gs[0, 2 + idx_g], projection="3d")
        pred = np.asarray(gal[key])
        ax3.plot(*truth.T, color="#adb5bd", lw=1.2, alpha=0.8, label="3D-FISH Truth")
        ax3.plot(*pred.T, color=COLORS[key], lw=1.4, alpha=0.9, label=key)
        ax3.scatter(*truth.T, c=np.arange(len(truth)), cmap="viridis", s=10, depthshade=False)
        ax3.set(xlim=(mid[0] - rad, mid[0] + rad), ylim=(mid[1] - rad, mid[1] + rad), zlim=(mid[2] - rad, mid[2] + rad))
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(20, -55)
        ax3.set_axis_off()
        ax3.set_title(title_g, fontsize=9.5, fontweight="bold")
        if idx_g == 0:
            ax3.legend(loc="upper left", frameon=False, fontsize=7.5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Figure 5: Super-Resolution 3D-FISH Microscopy Validation (Bintu et al., Science 2018; chr21:28–30 Mb)", x=0.05, y=0.96, ha="left", fontsize=13, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.90), ncols=len(methods), frameon=False)
    fig.savefig(FIG_DIR / "fig5_bintu_fish_validation.png", dpi=300)
    plt.close(fig)


def make_fig6_gm12878(results: dict) -> None:
    """Fig 6: GM12878 held-out dSCC (fair mask-aware GNNs) + runtime scalability."""
    all_recs = results["exp4_gm12878"]["records"]
    gnn_recs = [r for r in all_recs if "HiC-GNN" in r["methods"]]
    recs = gnn_recs if gnn_recs else all_recs
    scale = results["exp5_ablation_and_scale"]["scalability"]
    all_m = ["ShRec3D", "ShNeigh1", "ShNeigh2", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]
    methods = [m for m in all_m if any(m in r["methods"] for r in recs)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.1), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.subplots_adjust(left=0.06, right=0.985, top=0.80, bottom=0.16, wspace=0.20)

    x = np.arange(len(recs))
    w = 0.84 / len(methods)
    for k, m in enumerate(methods):
        vals = [r["methods"][m]["heldout_dscc"] if m in r["methods"] else 0.0 for r in recs]
        ax1.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax1.set_xticks(x, [f"{r['chrom']}\n({r['resolution']}, N={r['n_loci']})" for r in recs], fontsize=8.0)
    ax1.set_ylim(0.50, 1.03)
    ax1.set_ylabel("10% Held-out Edge dSCC ↑")
    ax1.set_title("A. GM12878 Multi-Resolution Generalization (Mask-Aware GNNs)", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)

    for m, ls, mk in [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("ShNeigh2", "-.", "^"), ("TopoRMDS", "-", "o")]:
        xs_m = [r["N"] for r in scale if r.get(m) is not None]
        ys_m = [r[m] for r in scale if r.get(m) is not None]
        ax2.plot(xs_m, ys_m, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=2.0)
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of Genomic Loci $N$")
    ax2.set_ylabel("Runtime (seconds, log scale)")
    ax2.set_title("B. Runtime Scalability ($N=100 \\to 2500$)", loc="left", fontweight="bold")
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(frameon=False, loc="upper left")

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle("Figure 6: GM12878 Multi-Resolution Held-Out Prediction & Computational Scalability", x=0.06, y=0.96, ha="left", fontsize=13, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.90), ncols=len(methods), frameon=False)
    fig.savefig(FIG_DIR / "fig6_gm12878_and_scalability.png", dpi=300)
    plt.close(fig)


def make_fig7_ablation_bio(results: dict) -> None:
    """Fig 7: 2x2 Ablation, Sensitivity, 3D A/B Compartment Segregation, and MM Convergence."""
    exp5 = results["exp5_ablation_and_scale"]
    abl = exp5["ablation"]
    sens = exp5["sensitivity"]
    ab500 = results["exp2_gm06990"]["ab_compartment_500k"]
    conv = exp5["convergence"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.08, wspace=0.22, hspace=0.34)

    # Panel A: Ablation
    ax1 = axes[0, 0]
    variants = list(abl.keys())
    x = np.arange(len(variants))
    w = 0.20
    ax1.bar(x - 1.5 * w, [abl[v]["main_mean"] for v in variants], width=w, color="#d62828", label="Main 72 Cases")
    ax1.bar(x - 0.5 * w, [abl[v]["outlier_mean"] for v in variants], width=w, color="#9d4edd", label="5% Outlier Spikes (20)")
    ax1.bar(x + 0.5 * w, [abl[v]["gm06990_1000k_mean"] for v in variants], width=w, color="#0077b6", label="GM06990 1000k (23)")
    ax1.bar(x + 1.5 * w, [abl[v]["sparse_mean"] for v in variants], width=w, color="#2a9d8f", label="Ultra-Sparse (20)")
    ax1.set_xticks(x, [v.replace(" ", "\n") for v in variants], fontsize=7.8)
    ax1.set_ylabel("Mean nRMSD ↓")
    ax1.set_ylim(0, 0.70)
    ax1.set_title("A. Component Ablation Study", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.8, ncols=2, loc="upper right")
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: Sensitivity (+/-50%)
    ax2 = axes[0, 1]
    mults = [0.5, 0.75, 1.0, 1.25, 1.5]
    for pname, plabel, col, mk in [
        ("rho_scale", "Laplacian $\\rho$ multiplier", "#d62828", "o"),
        ("tau_scale", "Cauchy $\\tau$ multiplier", "#0077b6", "s"),
        ("gamma_scale", "Indirect-prior $\\gamma$ multiplier", "#f77f00", "^"),
    ]:
        ys = [sens[pname][str(m)] for m in mults]
        ax2.plot(mults, ys, label=plabel, color=col, marker=mk, lw=2.0)
    ax2.set_xticks(mults, [f"{m}x" for m in mults])
    ax2.set_xlabel("Hyperparameter Perturbation Factor")
    ax2.set_ylabel("Mean nRMSD ↓ (20 Noisy/Sparse Cases)")
    ax2.set_title("B. Hyperparameter Sensitivity ($\\pm 50\\%$)", loc="left", fontweight="bold")
    ax2.legend(frameon=False)
    ax2.grid(axis="y", alpha=0.22)

    # Panel C: 3D A/B Compartment Segregation (GM06990 500kb)
    ax3 = axes[1, 0]
    m_ab = ["ShRec3D", "ShNeigh1", "TopoRMDS"]
    bp = ax3.boxplot([ab500[m]["k10_values"] for m in m_ab], patch_artist=True, tick_labels=m_ab)
    for patch, m in zip(bp["boxes"], m_ab):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax3.axhline(0.50, color="gray", linestyle="--", lw=1.0, label="Random mixing (0.50)")
    ax3.set_ylabel("3D $k$-NN Compartment Purity ($k=10$) ↑")
    ax3.set_title("C. Cross-Enzyme 3D A/B Compartment Segregation (500 kb)", loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="lower right")
    ax3.grid(axis="y", alpha=0.22)

    # Panel D: Monotonic MM Convergence (Classical MDS Init vs 5 Random Starts)
    ax4 = axes[1, 1]
    iters = np.arange(len(conv["cmds_trace"]))
    for idx_r, rt in enumerate(conv["rand_traces"]):
        ax4.plot(iters, rt, color="#0077b6", alpha=0.55, lw=1.4, label="5 Random Starts" if idx_r == 0 else None)
    ax4.plot(iters, conv["cmds_trace"], color="#d62828", lw=2.2, label="Classical MDS Init")
    ax4.set_yscale("log")
    ax4.set_xlabel("SMACOF / Guttman Iteration $t$")
    ax4.set_ylabel("Normalized Objective $\\mathcal{J}(X^{(t)}) / \\mathcal{J}(X^{(0)})$")
    ax4.set_title("D. Monotonic MM Convergence (GM06990 chr10 1000 kb)", loc="left", fontweight="bold")
    ax4.legend(frameon=False, loc="upper right")
    ax4.grid(True, which="both", alpha=0.2)

    fig.suptitle("Figure 7: Ablation Analysis, Parameter Stability, 3D Compartment Purity, and Convergence", x=0.065, y=0.965, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig7_ablation_biology_convergence.png", dpi=300)
    plt.close(fig)


def make_fig8_stress(results: dict) -> None:
    """Fig 8: Power-law misspecification & shortcut black-hole stress tests."""
    exp1 = results["exp1_simulated"]
    am = exp1["alpha_misspec"]
    sc = exp1["shortcut_stress"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.83, bottom=0.14, wspace=0.22)

    alphas = am["alphas"]
    for m, ls, mk in [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("ShNeigh2", "-.", "^"), ("TopoRMDS", "-", "o"), ("TopoRMDS+", "-", "P")]:
        ys = [am["by_alpha"][str(a)][m]["mean"] for a in alphas]
        ax1.plot(alphas, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=2.0)
    ax1.set_xticks(alphas, [f"{a:.2f}" for a in alphas])
    ax1.set_xlabel("True Power-Law Exponent $\\alpha_{\\mathrm{true}}$")
    ax1.set_ylabel("Mean 3D nRMSD ↓")
    ax1.set_title("A. Power-Law Misspecification (TopoRMDS+ Adaptation)", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")
    ax1.grid(axis="y", alpha=0.22)

    fps = sc["fp_rates"]
    xs = np.arange(len(fps))
    for m, ls, mk in [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("ShNeigh2", "-.", "^"), ("W-SMACOF", ":", "x"), ("LorDG", "--", "d"), ("TopoRMDS", "-", "o")]:
        ys = [sc["by_rate"][str(fp)][m]["mean"] for fp in fps]
        ax2.plot(xs, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=2.0)
    ax2.set_xticks(xs, [f"{100*fp:g}%" for fp in fps])
    ax2.set_xlabel("Spurious Long-Range False-Positive Rate")
    ax2.set_ylabel("Mean 3D nRMSD ↓ (20 Cases)")
    ax2.set_title("B. Shortcut Black-Hole Stress Test", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="lower right", ncols=2)
    ax2.grid(axis="y", alpha=0.22)

    fig.suptitle("Figure 8: Power-Law Adaptation and Spurious Shortcut Resilience", x=0.065, y=0.95, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(FIG_DIR / "fig8_stress_tests.png", dpi=300)
    plt.close(fig)


def sync_overleaf_figures() -> None:
    OVERLEAF_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for old in OVERLEAF_FIG_DIR.iterdir():
        if old.is_file():
            old.unlink()
    try:
        from PIL import Image
    except ImportError:
        for png in FIG_DIR.glob("fig*.png"):
            shutil.copy2(png, OVERLEAF_FIG_DIR / png.name)
        return
    for png in sorted(FIG_DIR.glob("fig*.png")):
        dst = OVERLEAF_FIG_DIR / (png.stem + ".jpg")
        with Image.open(png) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = im.convert("RGB")
            rgb.save(dst, format="JPEG", quality=95, subsampling=0, progressive=False, optimize=True, dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=BASE_DIR / "unified_results.json")
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.input.read_text(encoding="utf-8"))
    make_fig1(results)
    make_fig2(results)
    make_fig3(results)
    make_fig4_self_fit(results)
    make_fig5_fish(results)
    make_fig6_gm12878(results)
    make_fig7_ablation_bio(results)
    make_fig8_stress(results)
    sync_overleaf_figures()
    print("Generated all 8 figures in", FIG_DIR, "and synced to", OVERLEAF_FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
