"""Self-contained simulators for synthetic 3D chromatin benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from topormds import squared_dist


@dataclass(frozen=True)
class Scenario:
    filename: str
    neighbors: int = 0
    noise: float = 0.0
    poisson_scale: int = 0

    @property
    def id(self) -> str:
        setting = f"count{self.poisson_scale}" if self.poisson_scale else f"k{self.neighbors}_noise{self.noise:g}"
        return f"{self.filename}_{setting}"


def simulate_archive_style(scenario: Scenario, seed: int, n: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Generate helix or random-walk 3D chromatin conformation and synthetic Hi-C contact map."""
    walk_rng, contact_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    if scenario.filename.startswith("randwalk"):
        x = np.cumsum(np.vstack((np.zeros((1, 3)), walk_rng.normal(size=(n - 1, 3)))), axis=0)
    elif scenario.poisson_scale:
        t = np.arange(1, n + 1) * (100.0 / n)
        x = np.column_stack((2.0 * np.sin(t / 3.0), 2.0 * np.cos(t / 3.0), t / 20.0))
    else:
        t = np.arange(1, n + 1) * (10.0 * np.pi / n)
        x = np.column_stack((np.sin(t), np.cos(t), t / 10.0))

    distances_sq = squared_dist(x - x.mean(axis=0))
    np.fill_diagonal(distances_sq, 0.0)
    j, i = np.tril_indices(n, -1)
    d = np.sqrt(distances_sq[i, j])
    f = np.zeros((n, n), dtype=np.float64)

    if scenario.poisson_scale:
        values = contact_rng.poisson(scenario.poisson_scale / np.maximum(d, 1e-12))
    else:
        k = 50 if scenario.filename in {"helixdata", "randwalkdata"} else scenario.neighbors
        nearest = np.argsort(distances_sq, axis=0, kind="stable")[:k]
        knn = np.zeros_like(f, dtype=bool)
        knn[nearest, np.arange(n)] = True
        mask = (knn | knn.T)[i, j]
        noise = contact_rng.uniform(-1.0, 1.0, d.size)[mask] * scenario.noise
        i, j = i[mask], j[mask]
        weights = (1.0 + noise) / np.maximum(d[mask], 1e-12)
        values = 1e6 * weights / weights.sum()

    f[i, j] = f[j, i] = values
    return f, x


def simulate_tad_polymer(
    n: int = 100,
    noise: float = 0.25,
    poisson_scale: int = 0,
    k_nn: int = 35,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a 3D chromosome polymer with 3 compact TADs, insulated linkers, and chromatin loops."""
    geom_rng, contact_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]

    base_centers = np.array([[0.0, 0.0, 0.0], [5.5, 1.8, 0.5], [3.5, 6.2, 3.2]], dtype=np.float64)
    centers = base_centers + geom_rng.normal(scale=0.35, size=(3, 3))

    def _build_globule(m: int, center_pt: np.ndarray, anchor_a: int, anchor_b: int) -> np.ndarray:
        pts = np.zeros((m, 3), dtype=np.float64)
        pts[0] = center_pt + geom_rng.normal(scale=0.5, size=3)
        for idx in range(1, m):
            step = geom_rng.normal(scale=0.55, size=3)
            pull_center = -0.28 * (pts[idx - 1] - center_pt)
            pts[idx] = pts[idx - 1] + step + pull_center
        target_mid = 0.5 * (pts[anchor_a] + pts[anchor_b])
        for idx in range(m):
            w_a = np.exp(-0.5 * ((idx - anchor_a) / 2.0) ** 2)
            w_b = np.exp(-0.5 * ((idx - anchor_b) / 2.0) ** 2)
            w = min(0.75, 0.70 * (w_a + w_b))
            pts[idx] = (1.0 - w) * pts[idx] + w * target_mid
        return pts

    tad1 = _build_globule(28, centers[0], anchor_a=5, anchor_b=22)
    tad2 = _build_globule(28, centers[1], anchor_a=4, anchor_b=22)
    tad3 = _build_globule(28, centers[2], anchor_a=6, anchor_b=21)

    def _build_linker(start_pt: np.ndarray, end_pt: np.ndarray, m: int) -> np.ndarray:
        t = np.linspace(0.0, 1.0, m + 2)[1:-1, None]
        straight = (1.0 - t) * start_pt[None, :] + t * end_pt[None, :]
        wiggle = geom_rng.normal(scale=0.22, size=(m, 3))
        return straight + wiggle

    link1 = _build_linker(tad1[-1], tad2[0], 8)
    link2 = _build_linker(tad2[-1], tad3[0], 8)

    x = np.vstack([tad1, link1, tad2, link2, tad3])
    assert x.shape == (n, 3)
    x = x - x.mean(axis=0)

    distances_sq = squared_dist(x)
    np.fill_diagonal(distances_sq, 0.0)
    j, i = np.tril_indices(n, -1)
    d = np.sqrt(distances_sq[i, j])
    f = np.zeros((n, n), dtype=np.float64)

    if poisson_scale > 0:
        values = contact_rng.poisson(poisson_scale / np.maximum(d, 0.15))
        f[i, j] = f[j, i] = values
        for b in range(n - 1):
            if f[b, b + 1] == 0:
                f[b, b + 1] = f[b + 1, b] = max(1.0, round(poisson_scale / max(float(np.linalg.norm(x[b] - x[b + 1])), 0.15)))
    else:
        nearest = np.argsort(distances_sq, axis=0, kind="stable")[:k_nn]
        knn = np.zeros((n, n), dtype=bool)
        knn[nearest, np.arange(n)] = True
        idx_c = np.arange(n - 1)
        knn[idx_c, idx_c + 1] = True
        knn[idx_c + 1, idx_c] = True
        mask = (knn | knn.T)[i, j]
        eps_noise = contact_rng.uniform(-1.0, 1.0, d.size)[mask] * noise
        i_m, j_m = i[mask], j[mask]
        weights = (1.0 + eps_noise) / np.maximum(d[mask], 0.15)
        values = 1e6 * weights / weights.sum()
        f[i_m, j_m] = f[j_m, i_m] = values

    return f, x


def simulate_ultra_sparse(
    kind: str,
    target_cov: float = 0.08,
    noise: float = 0.25,
    seed: int = 2026,
    n: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate extreme single-cell Hi-C-like sparsity (~6%-10% coverage, connected backbone)."""
    geom_rng, contact_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    if kind == "helix":
        t = np.arange(1, n + 1) * (10.0 * np.pi / n)
        x = np.column_stack((np.sin(t), np.cos(t), t / 10.0))
    elif kind == "randwalk":
        x = np.cumsum(np.vstack((np.zeros((1, 3)), geom_rng.normal(size=(n - 1, 3)))), axis=0)
    else:
        raise ValueError(f"Unknown ultra-sparse kind: {kind}")

    x = x - x.mean(axis=0)
    distances_sq = squared_dist(x)
    np.fill_diagonal(distances_sq, 0.0)
    j, i = np.tril_indices(n, -1)
    d = np.sqrt(distances_sq[i, j])

    backbone = (np.abs(i - j) == 1)
    total_pairs = len(i)
    desired_edges = max(int(round(target_cov * total_pairs)), int(backbone.sum()) + 20)
    n_extra = desired_edges - int(backbone.sum())

    non_bb_idx = np.flatnonzero(~backbone)
    probs = (1.0 / np.maximum(d[non_bb_idx], 0.1)) ** 1.5
    probs /= probs.sum()
    chosen_extra = contact_rng.choice(non_bb_idx, size=min(n_extra, len(non_bb_idx)), replace=False, p=probs)

    mask = backbone.copy()
    mask[chosen_extra] = True

    i_m, j_m = i[mask], j[mask]
    eps_noise = contact_rng.uniform(-1.0, 1.0, len(i_m)) * noise
    weights = (1.0 + eps_noise) / np.maximum(d[mask], 1e-6)
    values = 1e6 * weights / weights.sum()

    f = np.zeros((n, n), dtype=np.float64)
    f[i_m, j_m] = f[j_m, i_m] = values
    return f, x
