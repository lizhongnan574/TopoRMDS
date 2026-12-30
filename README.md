# TopoRMDS: Strictly Monotone Robust Inverse-Variance Multidimensional Scaling with Non-Collision Repulsion for 3D Chromatin Reconstruction

Official reference implementation of **TopoRMDS** and **TopoRMDS+** (v2), a clean, lightweight, pure-CPU 3D chromatin reconstruction framework formulated as a **2-term smooth objective**:
1. **Robust Observed-Contact Fitting:** Inverse-variance weighted smooth Cauchy log-loss (`w_ij^(0) ∝ (d_ij^2 + 0.05)^(-1)`, fixed scale `tau` from Classical MDS initialization) that stabilizes `1/F` right-tail noise amplification and suppresses extreme contact outliers.
2. **Non-Collision Repulsion:** Smooth Hill-gated hinge penalty (`w_rep(c)`) over unobserved pairs closer than a conservative per-locus floor `d_cut,ij = min(q_i, q_j)`, queried uniformly via `cKDTree` across all matrix sizes.

Optimized by **Half-Quadratic Majorization-Minimization (MM)** with an exact diagonal proximal safeguard (Theorem 1), guaranteeing **strictly monotone descent** `J(X^(t+1)) ≤ J(X^(t))` at every iteration.

## Installation

```bash
pip install numpy scipy matplotlib
```

Minimal dependencies: `numpy>=1.24`, `scipy>=1.11`, `matplotlib>=3.8`. (`torch` and `torch_geometric` are optional and only needed to re-train GNN baselines.)

## Quick Start

```python
import numpy as np
import topormds as tm

# Load symmetric Hi-C contact matrix F (N x N)
f = np.loadtxt("example_hic_matrix.txt")

# Optional ICE balancing (Imakaev et al., 2012)
f_ice = tm.ice_balance(f)

# Fixed-exponent reconstruction (alpha = 1.0)
xyz, selected_loci, info = tm.topormds(f_ice, alpha=1.0)

# Automatic power-law exponent estimation (TopoRMDS+)
xyz_plus, selected_loci, info_plus = tm.topormds_plus(f_ice)
```

## Public Datasets

All public datasets are downloaded directly from primary peer-reviewed sources via `download_real_data.py`:
- **GM12878 in-situ Hi-C (23 chromosomes, MboI & DpnII, 1000k/500k/250k):** Rao et al. (*Cell* 2014), NCBI GEO `GSE63525`, streamed via HTTP Range from NCBI FTP and ICE-balanced (Imakaev et al., 2012).
- **Bintu 3D-FISH microscopy (IMR90, A549, HCT116 chr21:28–30 Mb):** Bintu et al. (*Science* 2018), https://github.com/BogdanBintu/ChromatinImaging.
- **GM12878 RAWobserved subsets (chr4, chr18, chr19 at 1Mb/500kb/250kb):** originally from `GSE63525`, packaged in GAT-HiC / HiC-GNN repositories for exact mask-aware parity comparisons.

## Verification & Reproducibility

- **Unit tests (including Theorem 1 monotonicity & ICE balance):** `python test_topormds.py`
- **Download datasets:** `python download_real_data.py`
- **Run unified benchmark suite (all 5 suites):** `python run_unified_benchmark.py --skip-gnn --workers 8 --output unified_results.json`
- **Regenerate all 7 publication figures:** `python make_figures.py`
- **Google Colab GPU pipeline (full CPU + GPU GNN run in one VM):** open `TopoRMDS_Unified_Colab.ipynb` in Google Colab and run all cells.

## Funding & Citation

This research was funded by the Natural Science Foundation of Shandong Province, China (Grants No. ZR2019MA059).

Repository: https://github.com/lizhongnan574/TopoRMDS
