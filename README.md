# TopoRMDS: Robust Inverse-Variance Weighted Multidimensional Scaling with Polymer-Graph Regularization for 3D Chromatin Reconstruction

Official reference implementation of **TopoRMDS** and **TopoRMDS+** (with Classical MDS initialization, inverse-variance Cauchy-IRLS weighting, sparsity-adaptive indirect-distance prior, conservative non-collision repulsion, and contact-profile modulated polymer-graph Laplacian regularization).

> **Note:** Associated manuscript is currently under peer review.

## Installation

```bash
git clone https://github.com/lizhongnan574/TopoRMDS.git
cd TopoRMDS
pip install -r requirements.txt
```

Core dependencies: `numpy>=1.24`, `scipy>=1.11`, `matplotlib>=3.8`.

## Quick Start

```python
import numpy as np
import topormds as tm

# Load symmetric Hi-C contact matrix F (N x N)
f = np.loadtxt("example_hic_matrix.txt")

# Fixed-exponent reconstruction (alpha = 1.0)
xyz, selected_loci, info = tm.topormds(f, alpha=1.0)

# Automatic power-law exponent estimation (TopoRMDS+)
xyz_plus, selected_loci, info_plus = tm.topormds_plus(f)

# Evaluate self-fit fidelity against expected input distances (1/F)
fit_metrics = tm.evaluate_self_fit(xyz, f)
print(fit_metrics)
```

## Reproducibility (Reviewer Guide)

1. **Run unit tests (verifies filtering, alignment, dense/sparse CG solvers, TopoRMDS+, and self-fit):**
   ```bash
   python test_topormds.py
   ```
2. **Download public real Hi-C and 3D-FISH datasets (`GM06990`, `Bintu_FISH`, `GM12878`):**
   ```bash
   python download_real_data.py
   ```
3. **Run the complete unified benchmark suite (all 5 experiments, CPU-only mode):**
   ```bash
   python run_unified_benchmark.py --skip-gnn --workers 8 --output unified_results.json
   ```
4. **Regenerate all 8 publication figures (300 DPI):**
   ```bash
   python make_figures.py --input unified_results.json
   ```
5. **Single-environment Cloud GPU + CPU reproduction (including mask-aware `HiC-GNN` and `GAT-HiC`):**
   Upload `TopoRMDS_Unified_Colab.ipynb` to Google Colab, select a `T4` or `L4` GPU runtime, and click **Runtime -> Run all**.

## License

This project is released under the MIT License (see `LICENSE`).
