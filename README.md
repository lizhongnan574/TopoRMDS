# TopoRMDS: Monotone Robust Inverse-Variance Multidimensional Scaling with Non-Collision Repulsion for 3D Chromatin Reconstruction

Official reference implementation of **TopoRMDS** and **TopoRMDS+** accompanying our *IEEE Transactions on Computational Biology and Bioinformatics* (TCBB) manuscript.

**Authors:** Zhong-Nan Li and Fang-Zhen Li\*  
**Affiliation:** School of Computing and Artificial Intelligence, Shandong University of Finance and Economics, Jinan 250014, China  
\*Corresponding author: `fzli1976@163.com`

## Overview

TopoRMDS formulates 3D chromatin reconstruction as a parsimonious **two-term smooth objective**:
1. **Robust Observed-Contact M-Estimation:** Median-normalized inverse-variance weighted Cauchy log-loss (`w_ij^(0) ∝ (d_ij^2 + 0.05)^(-1)`, fixed scale `tau` from Classical MDS warm start) over directly observed contacts, stabilizing `1/F` right-tail noise amplification and suppressing extreme outliers.
2. **Non-Collision Repulsion:** Continuous Hill-gated quadratic hinge penalty (`w_rep(c)`) over unobserved pairs closer than a per-locus floor `d_cut,ij = min(q_i, q_j)`, queried uniformly via `cKDTree`.

Optimization uses a **hybrid Half-Quadratic Majorization-Minimization (MM) solver** with a strict positive ridge (`delta_ridge = 1e-8`) and exact sufficient-decrease diagonal proximal safeguard (`eta_sd = 1e-4`, Theorem 1), guaranteeing global monotone descent and stationary-point convergence. **TopoRMDS+** selects the power-law exponent `alpha` in `[0.5, 1.5]` via bounded 1D Brent search minimizing a composite contact-frequency and relative-distance objective.

## Repository Structure

| File | Description |
| :--- | :--- |
| `topormds.py` | Core TopoRMDS, TopoRMDS+, ShRec3D, ShNeigh1/2, LorDG, and PASTIS-PM2 solvers |
| `gnn_baselines.py` | Standalone mask-aware GPU GNN baselines (`HiC-GNN` and `GAT-HiC` with `GATv2Conv`) |
| `simulators.py` | Controlled synthetic contact map generators (5 regimes: Standard, TAD, Ultra-Sparse, Outliers, Non-1/d Sigmoid+NB) |
| `download_real_data.py` | Downloads public GM12878 (`GSE63525`, 1000k/500k/250k/100k) and Bintu 3D-FISH datasets |
| `run_unified_benchmark.py` | Primary benchmark suite across simulated regimes, GM12878 (1000k/500k/250k/RAW), 3D-FISH, and ablation |
| `run_tcbb_additions.py` | Supplementary IEEE TCBB benchmark suite (safeguard parity, PASTIS-PM2, GPU GNNs on Exp 1 & 1000k, full 100 kb evaluation, 4×3 grid) |
| `make_figures.py` | Regenerates all 7 publication-quality 300 DPI IEEE TCBB figures |
| `test_topormds.py` | Unit tests covering Theorem 1 monotonicity, ICE balancing, and solver sanity |
| `TopoRMDS_TCBB_Colab.ipynb` | Clean Google Colab GPU notebook for end-to-end reproduction |
| `requirements.txt` | Minimal CPU Python dependencies (`numpy`, `scipy`, `matplotlib`) |

## Installation

```bash
pip install -r requirements.txt
# Optional (only required to re-train GPU GNN baselines HiC-GNN & GAT-HiC):
# pip install torch torch_geometric
```

## Quick Start

```python
import numpy as np
import topormds as tm

f = np.loadtxt("example_hic_matrix.txt")
f_ice = tm.ice_balance(f)

# Fixed-exponent TopoRMDS (alpha = 1.0)
xyz, selected_loci, info = tm.topormds(f_ice, alpha=1.0)

# Exponent-adaptive TopoRMDS+ (alpha in [0.5, 1.5])
xyz_plus, selected_loci, info_plus = tm.topormds_plus(f_ice)
```

## Reproducibility

```bash
# 1. Run unit tests (Theorem 1 monotonicity & ICE balance)
python test_topormds.py

# 2. Download public datasets (GM12878 GSE63525 + Bintu 2018 3D-FISH)
python download_real_data.py

# 3. Run primary benchmarks (CPU)
python run_unified_benchmark.py --skip-gnn --workers 8 --output unified_results.json

# 4. Run supplementary TCBB benchmarks (includes PASTIS-PM2, GNNs, and 100 kb)
python run_tcbb_additions.py --ref unified_results.json --output tcbb_additions_results.json

# 5. Regenerate all 7 IEEE TCBB figures
python make_figures.py
```

For GPU-accelerated reproduction of `HiC-GNN` and `GAT-HiC`, open `TopoRMDS_TCBB_Colab.ipynb` in Google Colab with a GPU runtime (T4 or L4) and run all cells.

## Public Datasets

- **GM12878 in-situ Hi-C (23 chromosomes, MboI & DpnII, 1000k/500k/250k/100k):** Rao et al. (*Cell* 2014), NCBI GEO `GSE63525`, ICE-balanced via Imakaev et al. (*Nature Methods* 2012).
- **Bintu 3D-FISH microscopy (IMR90, A549, HCT116 chr21:28–30 Mb):** Bintu et al. (*Science* 2018), https://github.com/BogdanBintu/ChromatinImaging.
- **GM12878 RAWobserved subsets (chr4, chr18, chr19):** originally from `GSE63525`, evaluated with connectivity-preserving 10% held-out edge masking.

## Funding

This work was supported by the Natural Science Foundation of Shandong Province, China (Grant No. ZR2019MA059).

## License

See `LICENSE`.
