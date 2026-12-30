"""Generate 100% self-contained Google Colab GPU notebook TopoRMDS_Unified_Colab.ipynb.

Embeds all 5 v2 source modules (topormds.py, topormds_v1_backup.py, simulators.py,
download_real_data.py, run_unified_benchmark.py) as base64 payloads so the notebook
runs immediately on Colab without pushing to GitHub first and leaves the local PC idle.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

EMBED_FILES = [
    "topormds.py",
    "topormds_v1_backup.py",
    "simulators.py",
    "download_real_data.py",
    "run_unified_benchmark.py",
]


def _cell_md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def _cell_code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [text],
    }


def _build_embed_payload() -> dict[str, str]:
    payload: dict[str, str] = {}
    for fname in EMBED_FILES:
        fpath = BASE_DIR / fname
        if fpath.exists():
            payload[fname] = base64.b64encode(fpath.read_bytes()).decode("ascii")
    return payload


def main() -> None:
    payload = _build_embed_payload()
    payload_repr = json.dumps(payload, indent=2)

    cell0 = _cell_md(
        "# TopoRMDS v2 Unified Benchmark (GM12878 1000k/500k/250k + ShNeigh1, Google Colab GPU)\n\n"
        "Self-contained Google Colab notebook running all TopoRMDS v2 benchmarks on a single cloud VM: "
        "simulated benchmarks and stress tests, human GM12878 (`GSE63525`) all 23 chromosomes at native "
        "`1000k / 500k / 250k` (MboI vs. DpnII, with `ShNeigh1`), Bintu et al. (2018) 3D-FISH microscopy, "
        "symmetric 3×3 (9-dataset) GPU mask-aware `HiC-GNN` / `GAT-HiC` parity, and objective-variant ablation.\n\n"
        "### Quick Start\n"
        "1. Select a GPU runtime (`Runtime -> Change runtime type -> L4 / A100 / T4 GPU`).\n"
        "2. Run all cells (`Runtime -> Run all`).\n"
        "3. `unified_colab_results.json` will be saved and downloaded automatically upon completion.\n\n"
        "---\n"
        "**中文说明：** 本笔记本已内置源码，在 Colab 选择 GPU 运行时后点击“全部运行”，即可复现全部实验并自动下载 `unified_colab_results.json`。"
    )

    cell1 = _cell_code(
        "# Cell 1: Environment setup & Google Drive mount\n"
        "!pip -q install torch_geometric scipy numpy\n"
        "!nvidia-smi\n\n"
        "import os, random\n"
        "os.environ['OPENBLAS_NUM_THREADS'] = '1'\n"
        "os.environ['OMP_NUM_THREADS'] = '1'\n"
        "os.environ['MKL_NUM_THREADS'] = '1'\n"
        "import numpy as np\n"
        "import torch\n"
        "from torch_geometric.nn import GATv2Conv\n\n"
        "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"
        "print('PyTorch:', torch.__version__, '| Device:', DEVICE)\n"
        "if torch.cuda.is_available():\n"
        "    print('GPU:', torch.cuda.get_device_name(0))\n"
        "print('CPU cores:', os.cpu_count())\n\n"
        "random.seed(42); np.random.seed(42); torch.manual_seed(42)\n"
        "if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)\n\n"
        "OUT_DIR = '/content/topormds_out'\n"
        "MOUNT_DRIVE = False  # Set True if running manually with Google Drive backup\n"
        "if MOUNT_DRIVE:\n"
        "    try:\n"
        "        from google.colab import drive\n"
        "        drive.mount('/content/drive')\n"
        "        OUT_DIR = '/content/drive/MyDrive/TopoRMDS_Unified_v2_final'\n"
        "    except Exception as exc:\n"
        "        print('Drive mount skipped:', exc)\n"
        "os.makedirs(OUT_DIR, exist_ok=True)\n"
        "print('Checkpoint directory:', OUT_DIR)\n"
    )

    cell2 = _cell_code(
        "# Cell 2: Write self-contained TopoRMDS v2 source files into /content\n"
        "import base64, sys\n"
        "from pathlib import Path\n\n"
        f"_EMBED_B64 = {payload_repr}\n\n"
        "for _fname, _b64 in _EMBED_B64.items():\n"
        "    _dest = Path('/content') / _fname\n"
        "    _dest.write_bytes(base64.b64decode(_b64))\n"
        "    print(f'  [WROTE] {_dest} ({_dest.stat().st_size} bytes)')\n\n"
        "import os\n"
        "os.environ['PYTHONPATH'] = '/content:' + os.environ.get('PYTHONPATH', '')\n"
        "if '/content' not in sys.path:\n"
        "    sys.path.insert(0, '/content')\n\n"
        "import topormds as tm\n"
        "try:\n"
        "    import topormds_v1_backup as tm_v1\n"
        "    print('Verified imports: topormds v2 & optional v1 comparison module ready!')\n"
        "except ImportError:\n"
        "    print('Verified imports: topormds v2 ready!')\n"
    )

    cell3 = _cell_code(
        "# Cell 3: Download GM12878 (GSE63525 MboI & DpnII), Bintu 3D-FISH, and GM12878 RAWobserved subsets\n"
        "!python /content/download_real_data.py\n"
    )

    cell4 = _cell_code(
        "# Cell 4: GPU GNN Solvers (Mask-Aware Observed-Edge HiC-GNN & GAT-HiC)\n"
        "import time\n"
        "import numpy as np\n"
        "import torch\n"
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n"
        "from torch_geometric.nn import GATv2Conv\n"
        "from scipy.stats import spearmanr\n\n"
        "def compute_node2vec_gpu(adj_np, dim=512, num_walks=16, walk_length=40, p=1.75, q=0.4, window=5, neg_k=5, epochs=25, lr=0.02, seed=42):\n"
        "    rng = np.random.default_rng(seed); torch.manual_seed(seed)\n"
        "    n = adj_np.shape[0]\n"
        "    w_mat = np.where(np.isfinite(adj_np) & (adj_np > 0), adj_np, 0.0).astype(np.float64)\n"
        "    np.fill_diagonal(w_mat, 0.0); adj_bool = w_mat > 0\n"
        "    walks = np.empty((num_walks * n, walk_length), dtype=np.int64)\n"
        "    idx_w = 0\n"
        "    for _ in range(num_walks):\n"
        "        for start in rng.permutation(n):\n"
        "            walks[idx_w, 0] = start; cur, prev = int(start), -1\n"
        "            for step in range(1, walk_length):\n"
        "                nbrs = np.flatnonzero(adj_bool[cur])\n"
        "                if len(nbrs) == 0:\n"
        "                    walks[idx_w, step:] = cur; break\n"
        "                probs = w_mat[cur, nbrs].copy()\n"
        "                if prev >= 0:\n"
        "                    is_prev = nbrs == prev; is_adj = adj_bool[prev, nbrs]\n"
        "                    probs[is_prev] /= p; probs[~is_prev & ~is_adj] /= q\n"
        "                s_p = probs.sum(); probs = probs / s_p if s_p > 0 else np.full(len(nbrs), 1.0 / len(nbrs))\n"
        "                nxt = int(rng.choice(nbrs, p=probs)); walks[idx_w, step] = nxt; prev, cur = cur, nxt\n"
        "            idx_w += 1\n"
        "    centers, contexts = [], []\n"
        "    for off in range(1, window + 1):\n"
        "        c1, c2 = walks[:, :-off].ravel(), walks[:, off:].ravel()\n"
        "        centers.extend([c1, c2]); contexts.extend([c2, c1])\n"
        "    src_t = torch.from_numpy(np.concatenate(centers)).to(DEVICE)\n"
        "    dst_t = torch.from_numpy(np.concatenate(contexts)).to(DEVICE)\n"
        "    m_pairs = src_t.numel()\n"
        "    emb_in = nn.Embedding(n, dim, device=DEVICE); emb_out = nn.Embedding(n, dim, device=DEVICE)\n"
        "    nn.init.uniform_(emb_in.weight, -0.5 / dim, 0.5 / dim); nn.init.zeros_(emb_out.weight)\n"
        "    opt = torch.optim.Adam([emb_in.weight, emb_out.weight], lr=lr)\n"
        "    bs = min(65536, max(4096, m_pairs // 4))\n"
        "    for _ in range(epochs):\n"
        "        perm = torch.randperm(m_pairs, device=DEVICE)\n"
        "        for st in range(0, m_pairs, bs):\n"
        "            idx = perm[st:st + bs]; u, v = emb_in(src_t[idx]), emb_out(dst_t[idx])\n"
        "            pos_loss = F.logsigmoid((u * v).sum(dim=1)).mean()\n"
        "            neg_idx = torch.randint(0, n, (u.size(0), neg_k), device=DEVICE)\n"
        "            neg_loss = F.logsigmoid(-(u.unsqueeze(1) * emb_out(neg_idx)).sum(dim=2)).mean()\n"
        "            loss = -(pos_loss + neg_loss); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()\n"
        "    return emb_in.weight.detach()\n\n"
        "class HiCGNNNet(nn.Module):\n"
        "    def __init__(self, in_dim=512):\n"
        "        super().__init__()\n"
        "        self.lin_l = nn.Linear(in_dim, 512, bias=True); self.lin_r = nn.Linear(in_dim, 512, bias=False)\n"
        "        self.fc1 = nn.Linear(512, 256); self.fc2 = nn.Linear(256, 128); self.fc3 = nn.Linear(128, 64); self.fc4 = nn.Linear(64, 3)\n"
        "    def get_coords(self, x, norm_adj):\n"
        "        h = F.relu(self.lin_l(norm_adj @ x) + self.lin_r(x))\n"
        "        return self.fc4(F.relu(self.fc3(F.relu(self.fc2(F.relu(self.fc1(h)))))))\n"
        "    def forward(self, x, norm_adj):\n"
        "        c = self.get_coords(x, norm_adj); return torch.cdist(c, c, p=2)\n\n"
        "class GATHiCNet(nn.Module):\n"
        "    def __init__(self, in_dim=512):\n"
        "        super().__init__()\n"
        "        self.conv = GATv2Conv(in_dim, 256, heads=2, concat=True)\n"
        "        self.densea = nn.Linear(512, 256); self.norm_a = nn.LayerNorm(256); self.align_densea = nn.Linear(512, 256)\n"
        "        self.dense1 = nn.Linear(256, 128); self.norm1 = nn.LayerNorm(128); self.align_dense1 = nn.Linear(256, 128)\n"
        "        self.dense2 = nn.Linear(128, 64); self.norm2 = nn.LayerNorm(64); self.dense3 = nn.Linear(64, 3)\n"
        "    def get_coords(self, x, edge_index):\n"
        "        h = F.relu(self.conv(x, edge_index))\n"
        "        h = F.relu(self.norm_a(self.densea(h))) + self.align_densea(h)\n"
        "        h = F.relu(self.norm1(self.dense1(h))) + self.align_dense1(h)\n"
        "        return self.dense3(F.relu(self.norm2(self.dense2(h))))\n"
        "    def forward(self, x, edge_index):\n"
        "        c = self.get_coords(x, edge_index); return torch.cdist(c, c, p=2)\n\n"
        "def run_gnn_mask_aware(f_mat: np.ndarray, arch: str, gammas=(0.5, 0.75, 1.0), max_epochs=800, seed=42):\n"
        "    t0 = time.perf_counter()\n"
        "    f_clean = np.where(np.isfinite(f_mat) & (f_mat > 0), f_mat, 0.0).astype(np.float64)\n"
        "    f_clean = 0.5 * (f_clean + f_clean.T); np.fill_diagonal(f_clean, 0.0)\n"
        "    x_emb = compute_node2vec_gpu(f_clean, seed=seed)\n"
        "    adj_t = torch.from_numpy(f_clean).to(DEVICE, dtype=torch.float32)\n"
        "    obs_mask = adj_t > 0; ui, vj = torch.where(torch.triu(obs_mask, 1))\n"
        "    row_sum = adj_t.sum(dim=1, keepdim=True).clamp(min=1e-12); norm_adj = adj_t / row_sum\n"
        "    ei, ej = np.where(f_clean > 0)\n"
        "    edge_index = torch.from_numpy(np.vstack([ei, ej])).to(DEVICE, dtype=torch.long)\n"
        "    best_rho, best_coords = -2.0, None\n"
        "    for gamma in gammas:\n"
        "        torch.manual_seed(seed)\n"
        "        pos = adj_t > 0; dist = torch.zeros_like(adj_t)\n"
        "        dist[pos] = torch.pow(1.0 / adj_t[pos], gamma)\n"
        "        dmax = torch.max(dist[pos]).clamp(min=1e-12); dist = dist / dmax\n"
        "        target = dist[ui, vj]\n"
        "        model = (HiCGNNNet(512) if arch == 'HiC-GNN' else GATHiCNet(512)).to(DEVICE)\n"
        "        opt = torch.optim.Adam(model.parameters(), lr=1e-3 if arch == 'HiC-GNN' else 1e-4)\n"
        "        best_loss, wait, best_state = float('inf'), 0, None\n"
        "        for _ in range(max_epochs):\n"
        "            opt.zero_grad(set_to_none=True)\n"
        "            d_pred = model(x_emb, norm_adj if arch == 'HiC-GNN' else edge_index)\n"
        "            pred_obs = d_pred[ui, vj]\n"
        "            loss = F.mse_loss(pred_obs, target) if arch == 'HiC-GNN' else F.mse_loss(pred_obs, target) + 0.1 * torch.mean(torch.abs(target - pred_obs))\n"
        "            loss.backward(); opt.step()\n"
        "            lv = float(loss.item())\n"
        "            if lv < best_loss - 1e-6:\n"
        "                best_loss, wait = lv, 0\n"
        "                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}\n"
        "            else:\n"
        "                wait += 1\n"
        "                if wait >= 80: break\n"
        "        if best_state is not None: model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})\n"
        "        model.eval()\n"
        "        with torch.no_grad():\n"
        "            coords = model.get_coords(x_emb, norm_adj if arch == 'HiC-GNN' else edge_index).cpu().numpy().astype(np.float64)\n"
        "            coords -= coords.mean(0)\n"
        "            d_p = np.linalg.norm(coords[ui.cpu().numpy()] - coords[vj.cpu().numpy()], axis=1)\n"
        "            rho = float(spearmanr(d_p, target.cpu().numpy()).statistic)\n"
        "        if np.isfinite(rho) and rho > best_rho:\n"
        "            best_rho, best_coords = rho, coords\n"
        "    return best_coords, time.perf_counter() - t0\n"
    )

    cell5 = _cell_code(
        "# Cell 5: Execute ALL 5 Unified Suites + 5-Variant Comparison & Download unified_colab_results.json\n"
        "import json, os, time\n"
        "from pathlib import Path\n"
        "import run_unified_benchmark as rub\n\n"
        "t0 = time.perf_counter()\n"
        "hw = rub.collect_hardware_metadata()\n"
        "print('Unified Colab Hardware:', hw)\n\n"
        "ckpt = Path(OUT_DIR) / 'unified_colab_results.json'\n"
        "results = json.loads(ckpt.read_text(encoding='utf-8')) if ckpt.exists() else {'hardware': hw}\n"
        "workers = max(2, min(8, os.cpu_count() or 2))\n"
        "print('Using CPU workers:', workers)\n\n"
        "if 'exp1_simulated' not in results:\n"
        "    results['exp1_simulated'] = rub.run_exp1_simulated(workers=workers)\n"
        "    ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "    print('[CHECKPOINT] Saved exp1_simulated')\n"
        "def _save_exp2_ckpt(exp2_state):\n"
        "    results['exp2_gm12878_dual'] = exp2_state\n"
        "    ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "    print('[CHECKPOINT] Saved exp2_gm12878_dual progress:', list(exp2_state.get('resolutions', {}).keys()))\n\n"
        "exp2_existing = results.get('exp2_gm12878_dual')\n"
        "if not exp2_existing or '250k' not in exp2_existing.get('resolutions', {}) or 'raw_1000k' not in exp2_existing:\n"
        "    results['exp2_gm12878_dual'] = rub.run_exp2_gm12878_dual_enzyme(\n"
        "        workers=workers, existing=exp2_existing, save_fn=_save_exp2_ckpt\n"
        "    )\n"
        "    ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "    print('[CHECKPOINT] Saved complete exp2_gm12878_dual (1000k/500k/250k + raw_1000k)')\n"
        "if 'exp3_bintu_fish' not in results:\n"
        "    results['exp3_bintu_fish'] = rub.run_exp3_bintu_fish(gnn_runner=run_gnn_mask_aware)\n"
        "    ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "    print('[CHECKPOINT] Saved exp3_bintu_fish')\n"
        "if 'exp4_gm12878' not in results:\n"
        "    results['exp4_gm12878'] = rub.run_exp4_gm12878(gnn_ma_runner=run_gnn_mask_aware)\n"
        "    ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "    print('[CHECKPOINT] Saved exp4_gm12878')\n"
        "if 'exp5_ablation_and_scale' not in results:\n"
        "    results['exp5_ablation_and_scale'] = rub.run_exp5_ablation_and_scale(workers=workers)\n"
        "    ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "    print('[CHECKPOINT] Saved exp5_ablation_and_scale')\n\n"
        "results['total_runtime_seconds'] = time.perf_counter() - t0\n"
        "ckpt.write_text(json.dumps(results, indent=2), encoding='utf-8')\n"
        "Path('/content/unified_colab_results.json').write_text(ckpt.read_text(encoding='utf-8'), encoding='utf-8')\n\n"
        "# Print neat 5-variant comparison table for Prof. Fang-Zhen Li\n"
        "vc = results.get('exp5_ablation_and_scale', {}).get('variant_comparison', {})\n"
        "if vc:\n"
        "    print('\\n=== 5-Variant Objective Comparison Summary (for Prof. Fang-Zhen Li) ===')\n"
        "    hdr = f\"{'Variant':25s} | {'Main72':>6s} | {'TAD20':>6s} | {'Sp20':>6s} | {'Out20':>6s} | {'SC2%':>6s} | {'GM1k_X':>6s} | {'GM1k_S':>6s} | {'GM250_X':>7s} | {'GM250_S':>7s} | {'AB_k10':>6s} | {'FISH_E':>6s} | {'SC30':>6s} | {'Time(s)':>7s}\"\n"
        "    print(hdr)\n"
        "    print('-' * len(hdr))\n"
        "    for vn, v in vc.items():\n"
        "        print(\n"
        "            f\"{vn:25s} | {v['main72_nrmsd']:6.4f} | {v['tad20_nrmsd']:6.4f} | {v['sparse20_nrmsd']:6.4f} | \"\n"
        "            f\"{v['outlier20_nrmsd']:6.4f} | {v['shortcut2pct_nrmsd']:6.4f} | {v['gm12878_1000k_cross_nrmsd']:6.4f} | \"\n"
        "            f\"{v['gm12878_1000k_self_dscc']:6.4f} | {v.get('gm12878_250k_cross_nrmsd', float('nan')):7.4f} | \"\n"
        "            f\"{v.get('gm12878_250k_self_dscc', float('nan')):7.4f} | {v['gm12878_500k_ab_k10']:6.4f} | \"\n"
        "            f\"{v['bintu_ens_dscc']:6.4f} | {v['bintu_sc30_median_nrmsd']:6.4f} | {v['total_seconds']:7.1f}\"\n"
        "        )\n\n"
        "print('\\nALL UNIFIED COLAB v2 EXPERIMENTS DONE!')\n"
        "try:\n"
        "    from google.colab import files\n"
        "    files.download('/content/unified_colab_results.json')\n"
        "except Exception as exc:\n"
        "    print('Download skipped:', exc)\n"
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
        },
        "cells": [cell0, cell1, cell2, cell3, cell4, cell5],
    }

    out_nb = BASE_DIR / "TopoRMDS_Unified_Colab.ipynb"
    out_nb.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Generated standalone notebook: {out_nb} ({out_nb.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
