"""Generate all 7 publication-quality (300 DPI) figures from unified_results.json."""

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
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.35], wspace=0.18, left=0.06, right=0.98, top=0.90, bottom=0.14)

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
    ax2.set_xlim(0, 10.9)
    ax2.set_ylim(0, 6)
    ax2.set_title("B. Simplified 2-Term Strictly Monotone TopoRMDS Pipeline", loc="left", fontweight="bold")

    def _box(x, y, w, h, text, fc="#f8f9fa", ec="#343a40", lw=1.3):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15", facecolor=fc, edgecolor=ec, linewidth=lw)
        ax2.add_patch(rect)
        ax2.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8, linespacing=1.25)

    def _arrow(x1, y1, x2, y2):
        ax2.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#495057", lw=1.4))

    _box(0.15, 2.25, 1.85, 1.5, "Hi-C Matrix $F$\n(Filter isolated bins\n& Classical MDS init $X^{(0)}$)", fc="#edf2f4", ec="#495057")
    _box(2.50, 3.65, 3.05, 1.45, "Term 1: Observed Contacts $\\Omega$\nInverse-Variance $w_{ij}^{(0)} \\propto (d_{ij}^2+0.05)^{-1}$\n+ Smooth Cauchy Log-Loss (fixed $\\tau$)", fc="#ffe5e5", ec="#d62828")
    _box(2.50, 1.15, 3.05, 1.45, "Term 2: Non-Collision Repulsion\nUnobserved pairs $(i,j)\\notin\\Omega$\nSmooth Hill weight $w_{\\mathrm{rep}}(c)$ + cKDTree", fc="#e0f2fe", ec="#0077b6")
    _box(6.05, 1.95, 2.45, 2.1, "Strictly Monotone MM\nHalf-Quadratic Guttman Step\n+ Exact Proximal Safeguard\n($N\\leq 650$ Direct / $>650$ CG;\n+ Brent $\\alpha$ in TopoRMDS+)", fc="#e8f5e9", ec="#2a9d8f", lw=1.6)
    _box(9.00, 2.30, 1.70, 1.4, "3D Coordinates\n$X \\in \\mathbb{R}^{N\\times 3}$\n(Global Monotone\nDescent, Thm. 1)", fc="#f1faee", ec="#1d3557", lw=1.5)

    for yt in (4.37, 1.87):
        _arrow(2.05, 3.0, 2.43, yt)
        _arrow(5.60, yt, 5.98, 3.0)
    _arrow(8.55, 3.0, 8.93, 3.0)

    fig.savefig(FIG_DIR / "fig1_framework_overview.png", dpi=300)
    plt.close(fig)


def make_fig2(results: dict) -> None:
    """Fig 2: Compact 2x2 simulated benchmarks & stress tests."""
    exp1 = results["exp1_simulated"]
    main_cases = exp1["main_cases"]
    by_s = {}
    for c in main_cases:
        by_s.setdefault(c["scenario"], []).append(c)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.6))
    fig.subplots_adjust(left=0.065, right=0.975, bottom=0.09, top=0.92, wspace=0.22, hspace=0.34)

    # Panel A: 3 Core Regimes (Mean nRMSD)
    ax_a = axes[0, 0]
    suites = [
        ("main_summary", "Standard\n(72)"),
        ("sparse_summary", "Ultra-Sparse\n(20)"),
        ("outlier_summary", "5% Outliers\n(20)"),
    ]
    bar_m = ["ShRec3D", "ShNeigh1", "W-SMACOF", "LorDG", "TopoRMDS", "TopoRMDS+"]
    x_s = np.arange(len(suites))
    w = 0.84 / len(bar_m)
    for k, m in enumerate(bar_m):
        vals = [exp1[sk][m]["mean"] for sk, _ in suites]
        ax_a.bar(x_s + (k - 0.5 * (len(bar_m) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax_a.set_xticks(x_s, [lbl for _, lbl in suites])
    ax_a.set_ylim(0, 0.92)
    ax_a.set_ylabel("Mean Procrustes nRMSD ↓")
    ax_a.set_title("A. Core Simulated Regimes (Mean nRMSD ↓)", loc="left", fontweight="bold")
    ax_a.legend(loc="upper left", ncols=3, frameon=False, fontsize=7.8)
    ax_a.grid(axis="y", alpha=0.22)

    # Panel B: Multiplicative Noise Stress (Random Walk, k=25)
    ax_b = axes[0, 1]
    sids = ["randwalkdata2_k25_noise0", "randwalkdata2_k25_noise0.25", "randwalkdata2_k25_noise0.5"]
    xs_b = np.arange(len(sids))
    line_specs = [
        ("ShRec3D", ":", "v", 1.6),
        ("ShNeigh1", "--", "s", 1.8),
        ("LorDG", "--", "d", 1.7),
        ("TopoRMDS", "-", "o", 2.2),
        ("TopoRMDS+", "-", "P", 2.0),
    ]
    for m, ls, mk, lw in line_specs:
        meds = [np.median([c["methods"][m]["normalized_rmsd"] for c in by_s[s]]) for s in sids]
        ax_b.plot(xs_b, meds, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.5)
    ax_b.set_xticks(xs_b, ["0.00", "0.25", "0.50"])
    ax_b.set_xlabel("Multiplicative Noise Amplitude")
    ax_b.set_ylabel("Median nRMSD ↓")
    ax_b.set_title("B. Multiplicative Noise Stress (Random Walk, k=25)", loc="left", fontweight="bold")
    ax_b.set_ylim(0, 0.62)
    ax_b.legend(frameon=False, loc="upper left", ncols=2, fontsize=7.8)
    ax_b.grid(axis="y", alpha=0.22)

    # Panel C: Power-Law Misspecification
    ax_c = axes[1, 0]
    am = exp1["alpha_misspec"]
    alphas = am["alphas"]
    for m, ls, mk, lw in line_specs:
        if m in am["by_alpha"][str(alphas[0])]:
            ys = [am["by_alpha"][str(a)][m]["mean"] for a in alphas]
            ax_c.plot(alphas, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.5)
    ax_c.set_xticks(alphas, [f"{a:.2f}" for a in alphas])
    ax_c.set_xlabel("True Power-Law Exponent $\\alpha_{\\mathrm{true}}$")
    ax_c.set_ylabel("Mean 3D nRMSD ↓")
    ax_c.set_title("C. Power-Law Misspecification (TopoRMDS+ Adaptation)", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, loc="upper right", ncols=2, fontsize=7.8)
    ax_c.grid(axis="y", alpha=0.22)

    # Panel D: Shortcut Black-Hole Stress Test
    ax_d = axes[1, 1]
    sc = exp1["shortcut_stress"]
    fps = sc["fp_rates"]
    xs_d = np.arange(len(fps))
    sc_specs = [
        ("ShRec3D", ":", "v", 1.6),
        ("ShNeigh1", "--", "s", 1.8),
        ("W-SMACOF", ":", "x", 1.7),
        ("LorDG", "--", "d", 1.7),
        ("TopoRMDS", "-", "o", 2.2),
        ("TopoRMDS+", "-", "P", 2.0),
    ]
    for m, ls, mk, lw in sc_specs:
        if m in sc["by_rate"][str(fps[0])]:
            ys = [sc["by_rate"][str(fp)][m]["mean"] for fp in fps]
            ax_d.plot(xs_d, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=lw, ms=5.5)
    ax_d.set_xticks(xs_d, [f"{100*fp:g}%" for fp in fps])
    ax_d.set_xlabel("Spurious Long-Range False-Positive Rate")
    ax_d.set_ylabel("Mean 3D nRMSD ↓ (20 Cases)")
    ax_d.set_title("D. Spurious Long-Range Shortcut Stress Test", loc="left", fontweight="bold")
    ax_d.legend(frameon=False, loc="lower right", ncols=2, fontsize=7.8)
    ax_d.grid(axis="y", alpha=0.22)

    fig.savefig(FIG_DIR / "fig2_simulated_benchmarks.png", dpi=300)
    plt.close(fig)


def make_fig3(results: dict) -> None:
    """Fig 3: GM12878 Dual-Enzyme (MboI vs DpnII, 1000k/500k/250k) with ALL 6 methods + 250kb chrX 3D overlay."""
    exp2 = results["exp2_gm12878_dual"]
    res_data = exp2["resolutions"]
    res_list = [r for r in ("1000k", "500k", "250k") if r in res_data]
    methods = ["ShRec3D", "ShNeigh1", "LorDG", "TopoRMDS", "TopoRMDS+"]

    fig = plt.figure(figsize=(15.4, 8.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.35, wspace=0.24, left=0.06, right=0.98, top=0.89, bottom=0.06)

    for p_idx, (metric, ylabel, title) in enumerate([
        ("mean_cross_nrmsd", "Cross-Enzyme nRMSD (lower is better)", "A. Cross-Enzyme 3D Consistency (nRMSD ↓)"),
        ("mean_cross_dscc", "Cross-Enzyme dSCC (higher is better)", "B. Cross-Enzyme Distance Correlation (dSCC ↑)"),
        ("mean_heldout_dscc", "10% Held-out Edge dSCC (higher is better)", f"C. Held-out Contact Prediction ({len(res_list)} Res. ↑)"),
    ]):
        ax = fig.add_subplot(gs[0, p_idx])
        x = np.arange(len(res_list))
        w = 0.80 / len(methods)
        for k, m in enumerate(methods):
            vals = [res_data[r]["summary"][m][metric] for r in res_list]
            ax.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
        ax.set_xticks(x, res_list)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        if p_idx > 0:
            ax.set_ylim(0.5, 1.02)
        ax.grid(axis="y", alpha=0.22)

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.965), ncols=5, frameon=False)

    overlay = exp2["chrx_250k_overlay"]
    for c_idx, m in enumerate(["ShRec3D", "ShNeigh1", "TopoRMDS"]):
        ax3 = fig.add_subplot(gs[1, c_idx], projection="3d")
        h_xyz = np.asarray(overlay[m]["mboi"])
        n_xyz = np.asarray(overlay[m]["dpnii_aligned"])
        ax3.plot(*h_xyz.T, color="#d62828", lw=1.2, alpha=0.85, label="MboI")
        ax3.plot(*n_xyz.T, color="#0077b6", lw=1.2, alpha=0.75, label="DpnII (aligned)")
        rad = np.ptp(h_xyz, axis=0).max() * 0.55
        mid = 0.5 * (h_xyz.min(axis=0) + h_xyz.max(axis=0))
        ax3.set(xlim=(mid[0] - rad, mid[0] + rad), ylim=(mid[1] - rad, mid[1] + rad), zlim=(mid[2] - rad, mid[2] + rad))
        ax3.set_box_aspect((1, 1, 1))
        ax3.view_init(20, -55)
        ax3.set_axis_off()
        ax3.set_title(f"D{c_idx+1}. chrX (250 kb) · {m}\nnRMSD={overlay[m]['cross_nrmsd']:.3f}, dSCC={overlay[m]['cross_dscc']:.3f}", fontsize=10, fontweight="bold")
        if c_idx == 0:
            ax3.legend(loc="upper left", frameon=False, fontsize=8.5)

    fig.savefig(FIG_DIR / "fig3_gm12878_dual_enzyme.png", dpi=300)
    plt.close(fig)


def make_fig4_self_fit(results: dict) -> None:
    """Fig 4: GM12878 23-Chromosome Self-Fit Validation (Result vs. Expected Input 1/F)."""
    res_data = results["exp2_gm12878_dual"]["resolutions"]
    methods = ["ShRec3D", "ShNeigh1", "LorDG", "TopoRMDS", "TopoRMDS+"]

    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], width_ratios=[1.0, 1.35], hspace=0.36, wspace=0.20, left=0.06, right=0.985, top=0.89, bottom=0.09)

    ax1 = fig.add_subplot(gs[0, 0])
    res_list = [r for r in ("1000k", "500k", "250k") if r in res_data]
    x = np.arange(len(res_list))
    w = 0.80 / len(methods)
    for k, m in enumerate(methods):
        vals = [res_data[r]["summary"][m]["mean_self_dscc"] for r in res_list]
        ax1.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax1.set_xticks(x, res_list)
    ax1.set_ylim(0.35, 1.00)
    ax1.set_ylabel("Mean Self-Fit dSCC ↑")
    ax1.set_title("A. 23-Chromosome Mean Self-Fit (Result vs. Expected)", loc="left", fontweight="bold")
    ax1.grid(axis="y", alpha=0.22)

    line_specs = [("ShRec3D", ":", "v"), ("ShNeigh1", "--", "s"), ("LorDG", "--", "d"), ("TopoRMDS", "-", "o"), ("TopoRMDS+", "-", "P")]
    rows_1000 = res_data["1000k"]["chromosomes"]
    x_chr = np.arange(len(rows_1000))
    chr_labels = [r["chrom"].replace("chr", "") for r in rows_1000]

    for ax, rows_r, rlabel, panel_title in [
        (fig.add_subplot(gs[0, 1]), rows_1000, "1000 kb", "B. Per-Chromosome Self-Fit Fidelity at 1000 kb"),
        (fig.add_subplot(gs[1, 0]), res_data["500k"]["chromosomes"], "500 kb", "C. Per-Chromosome Self-Fit Fidelity at 500 kb"),
        (fig.add_subplot(gs[1, 1]), res_data["250k"]["chromosomes"], "250 kb", "D. Per-Chromosome Self-Fit Fidelity at 250 kb"),
    ]:
        for m, ls, mk in line_specs:
            ys = [r["methods"][m]["self_dscc_mboi"] for r in rows_r]
            ax.plot(x_chr, ys, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=1.6, ms=4.2)
        ax.set_xticks(x_chr, chr_labels, fontsize=7.8)
        ax.set_xlabel(f"Human Chromosome (GM12878 MboI {rlabel})")
        ax.set_ylabel("Self-Fit dSCC ↑")
        ax.set_title(panel_title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.22)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.965), ncols=5, frameon=False)
    fig.savefig(FIG_DIR / "fig4_gm12878_self_fit.png", dpi=300)
    plt.close(fig)


def make_fig5_fish(results: dict) -> None:
    """Fig 5: Bintu et al. (2018) 3D-FISH microscopy validation."""
    exp3 = results["exp3_bintu_fish"]
    ens = exp3["ensemble"]
    sc_cases = exp3["single_cell_cases"]
    all_m = ["ShRec3D", "ShNeigh1", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]
    methods = [m for m in all_m if m in ens["IMR90"]["methods"]]

    fig = plt.figure(figsize=(15.8, 5.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1.35, 0.85, 0.85], wspace=0.25, left=0.05, right=0.985, top=0.86, bottom=0.14)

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
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.045, 0.965), ncols=len(methods), frameon=False)
    fig.savefig(FIG_DIR / "fig5_bintu_fish_validation.png", dpi=300)
    plt.close(fig)


def make_fig6_gm12878(results: dict) -> None:
    """Fig 6: GM12878 held-out dSCC (fair mask-aware GNNs) + runtime scalability."""
    all_recs = results["exp4_gm12878"]["records"]
    gnn_recs = [r for r in all_recs if "HiC-GNN" in r["methods"]]
    recs = gnn_recs if gnn_recs else all_recs
    scale = results["exp5_ablation_and_scale"]["scalability"]
    all_m = ["ShRec3D", "ShNeigh1", "LorDG", "HiC-GNN", "GAT-HiC", "TopoRMDS", "TopoRMDS+"]
    methods = [m for m in all_m if any(m in r["methods"] for r in recs)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.2), gridspec_kw={"width_ratios": [1.52, 1.0]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.17, wspace=0.18)

    x = np.arange(len(recs))
    w = 0.84 / len(methods)
    for k, m in enumerate(methods):
        vals = [r["methods"][m]["heldout_dscc"] if m in r["methods"] else 0.0 for r in recs]
        ax1.bar(x + (k - 0.5 * (len(methods) - 1)) * w, vals, width=w * 0.9, color=COLORS[m], label=m)
    ax1.set_xticks(x, [f"{r['chrom']}\n{r['resolution']}\n({r['n_loci']})" for r in recs], fontsize=7.3)
    ax1.set_ylim(0.50, 1.03)
    ax1.set_ylabel("10% Held-out Edge dSCC ↑")
    ax1.set_title("A. GM12878 Multi-Resolution Generalization (Mask-Aware GNNs)", loc="left", fontweight="bold")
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
        if xs_m:
            ax2.plot(xs_m, ys_m, label=m, color=COLORS[m], linestyle=ls, marker=mk, lw=1.9)
    ax2.set_yscale("log")
    ax2.set_xlabel("Number of Genomic Loci $N$")
    ax2.set_ylabel("Runtime (seconds, log scale)")
    ax2.set_title("B. Runtime Scalability ($N=100 \\to 2500$)", loc="left", fontweight="bold")
    ax2.grid(True, which="both", alpha=0.2)
    ax2.legend(frameon=False, loc="upper left", ncols=2, fontsize=7.8)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.055, 0.965), ncols=len(methods), frameon=False)
    fig.savefig(FIG_DIR / "fig6_gm12878_and_scalability.png", dpi=300)
    plt.close(fig)


def make_fig7_ablation_bio(results: dict) -> None:
    """Fig 7: 2x2 Ablation, 2-Param Sensitivity, GM12878 3D A/B Segregation, and Strictly Monotone MM Convergence."""
    exp5 = results["exp5_ablation_and_scale"]
    abl = exp5["ablation"]
    sens = exp5["sensitivity"]
    ab500 = results["exp2_gm12878_dual"]["ab_compartment_500k"]
    conv = exp5["convergence"]

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.0))
    fig.subplots_adjust(left=0.065, right=0.955, top=0.94, bottom=0.08, wspace=0.28, hspace=0.34)

    # Panel A: Ablation
    ax1 = axes[0, 0]
    variants = list(abl.keys())
    x = np.arange(len(variants))
    w = 0.20
    ax1.bar(x - 1.5 * w, [abl[v]["main_mean"] for v in variants], width=w, color="#d62828", label="Main 72 Cases")
    ax1.bar(x - 0.5 * w, [abl[v]["outlier_mean"] for v in variants], width=w, color="#9d4edd", label="5% Outlier Spikes (20)")
    ax1.bar(x + 0.5 * w, [abl[v]["gm12878_1000k_mean"] for v in variants], width=w, color="#0077b6", label="GM12878 1000k (23)")
    ax1.bar(x + 1.5 * w, [abl[v]["sparse_mean"] for v in variants], width=w, color="#2a9d8f", label="Ultra-Sparse (20)")
    ax1.set_xticks(x, [v.replace(" ", "\n") for v in variants], fontsize=7.8)
    ax1.set_ylabel("Mean nRMSD ↓")
    ax1.set_ylim(0, 0.72)
    ax1.set_title("A. 2-Term Component Ablation Study", loc="left", fontweight="bold")
    ax1.legend(frameon=False, fontsize=7.8, ncols=2, loc="upper left")
    ax1.grid(axis="y", alpha=0.22)

    # Panel B: 2-Param Sensitivity (+/-50%) with 2%-shortcut Cauchy trade-off on right axis
    ax2 = axes[0, 1]
    mults = [0.5, 0.75, 1.0, 1.25, 1.5]
    for pname, plabel, col, mk in [
        ("tau_scale", "Cauchy $\\tau$ (standard)", "#0077b6", "s"),
        ("rep_scale", "Repulsion $w_{\\mathrm{rep}}$ (standard)", "#d62828", "o"),
    ]:
        ys = [sens[pname][str(m)] for m in mults]
        ax2.plot(mults, ys, label=plabel, color=col, marker=mk, lw=2.0)
    if "rep_scale_sparse" in sens:
        ys_sp = [sens["rep_scale_sparse"][str(m)] for m in mults]
        ax2.plot(mults, ys_sp, label="Repulsion $w_{\\mathrm{rep}}$ (ultra-sparse)", color="#2a9d8f", linestyle="-.", marker="^", lw=1.8)
    ax2.axvline(1.0, color="gray", linestyle=":", lw=1.0, alpha=0.7)
    ax2.set_xticks(mults, [f"{m}x" for m in mults])
    ax2.set_ylim(0.11, 0.295)
    ax2.set_xlabel("Hyperparameter Perturbation Factor")
    ax2.set_ylabel("Mean nRMSD ↓ (Standard / Ultra-Sparse)")
    ax2.set_title("B. 2-Parameter Sensitivity ($\\pm 50\\%$)", loc="left", fontweight="bold")
    ax2.grid(axis="y", alpha=0.22)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#0077b6")
    ys_sc2 = [sens["tau_scale_shortcut2pct"][str(m)] for m in mults]
    ax2_r.plot(mults, ys_sc2, label="Cauchy $\\tau$ (2% shortcuts, right)", color="#0077b6", linestyle="--", marker="s", mfc="white", lw=1.8)
    ax2_r.set_ylim(0.615, 0.720)
    ax2_r.set_ylabel("Mean nRMSD ↓ (2% Shortcuts)", color="#0077b6")
    ax2_r.tick_params(axis="y", colors="#0077b6")

    h_l, l_l = ax2.get_legend_handles_labels()
    h_r, l_r = ax2_r.get_legend_handles_labels()
    ax2.legend(h_l + h_r, l_l + l_r, frameon=False, fontsize=7.5, loc="center left", ncol=1)

    # Panel C: 3D A/B Compartment Segregation (GM12878 500kb, all 6 methods)
    ax3 = axes[1, 0]
    m_ab = [m for m in ("ShRec3D", "ShNeigh1", "LorDG", "TopoRMDS", "TopoRMDS+") if m in ab500]
    short_ab = {"ShRec3D": "ShRec3D", "ShNeigh1": "SN1", "LorDG": "LorDG", "TopoRMDS": "TopoRMDS", "TopoRMDS+": "TopoRMDS+"}
    bp = ax3.boxplot([ab500[m]["k10_values"] for m in m_ab], patch_artist=True, tick_labels=[short_ab[m] for m in m_ab])
    for patch, m in zip(bp["boxes"], m_ab):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("black")
        med.set_linewidth(1.5)
    ax3.axhline(0.50, color="gray", linestyle="--", lw=1.0, label="Random mixing (0.50)")
    ax3.set_ylim(0.45, 0.97)
    ax3.set_ylabel("3D $k$-NN Compartment Purity ($k=10$) ↑")
    ax3.set_title("C. Cross-Enzyme 3D A/B Compartment Segregation (500 kb)", loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="lower left")
    ax3.grid(axis="y", alpha=0.22)

    # Panel D: Strictly Monotone MM Convergence (Classical MDS Init vs 5 Random Starts)
    ax4 = axes[1, 1]
    iters = np.arange(len(conv["cmds_trace"]))
    for idx_r, rt in enumerate(conv["rand_traces"]):
        ax4.plot(iters, rt, color="#0077b6", alpha=0.55, lw=1.4, label="5 Random Starts" if idx_r == 0 else None)
    ax4.plot(iters, conv["cmds_trace"], color="#d62828", lw=2.2, label="Classical MDS Init")
    ax4.set_yscale("log")
    ax4.set_xlabel("MM Iteration $t$")
    ax4.set_ylabel("Objective $\\mathcal{J}(X^{(t)})$ (log scale)")
    v_tot = int(conv.get("cmds_viols", 0)) + int(conv.get("rand_viols", 0))
    ax4.set_title(f"D. Strictly Monotone MM Convergence (GM12878 chr10, {v_tot} viols)", loc="left", fontweight="bold")
    ax4.legend(frameon=False, loc="upper right")
    ax4.grid(True, which="both", alpha=0.2)

    fig.savefig(FIG_DIR / "fig7_ablation_biology_convergence.png", dpi=300)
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
    stale_fig8 = FIG_DIR / "fig8_stress_tests.png"
    if stale_fig8.exists():
        stale_fig8.unlink()
    sync_overleaf_figures()
    print("Generated all 7 figures in", FIG_DIR, "and synced to", OVERLEAF_FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
