"""Quantitative spatial Tissue Microenvironment (TME) metrics per image/ROI."""

import numpy as np
from scipy.spatial import cKDTree

from src.preprocessing.constants import CLASSES


def compute_spatial_metrics(
    coords: np.ndarray,
    labels: np.ndarray,
    height: int,
    width: int,
    k_nbrs: int = 8,
    radius_px: float = 120.0,
    um_per_px: float | None = None,
) -> dict:
    """Compute interpretable spatial cellular metrics for one tissue image.

    coords: (N, 2) float array of (cx, cy) pixel coordinates
    labels: (N,) int array of class indices 0..3
    """
    n = len(coords)
    area_px2 = float(max(height * width, 1))
    counts = {c: int((labels == i).sum()) for i, c in enumerate(CLASSES)}
    fractions = {c: float(counts[c] / n) if n > 0 else 0.0 for c in CLASSES}

    # Density per megapixel (1000x1000 px); physical per-mm2 only when um_per_px is known
    density_per_mp = float(n / (area_px2 / 1e6))
    class_density_per_mp = {c: float(counts[c] / (area_px2 / 1e6)) for c in CLASSES}

    density_per_mm2 = None
    if um_per_px is not None and um_per_px > 0:
        area_mm2 = area_px2 * (um_per_px ** 2) / 1e6
        density_per_mm2 = float(n / area_mm2)

    epi_cnt = counts["Epithelial"]
    lym_cnt = counts["Lymphocyte"]
    lym_to_epi_ratio = float(lym_cnt / max(epi_cnt, 1)) if n > 0 else 0.0

    # Nearest-neighbor distances between key cell populations
    nn_dists = {}
    trees = {}
    for i, c in enumerate(CLASSES):
        pts = coords[labels == i]
        if len(pts) > 0:
            trees[c] = (cKDTree(pts), pts)

    def _median_nn(src_cls: str, dst_cls: str, same_cls: bool = False):
        if src_cls not in trees or dst_cls not in trees:
            return None
        _, src_pts = trees[src_cls]
        dst_tree, dst_pts = trees[dst_cls]
        if same_cls:
            if len(dst_pts) < 2:
                return None
            d, _ = dst_tree.query(src_pts, k=2)
            return float(np.median(d[:, 1]))
        d, _ = dst_tree.query(src_pts, k=1)
        return float(np.median(d))

    nn_dists["epi_to_lym_median_px"] = _median_nn("Epithelial", "Lymphocyte")
    nn_dists["lym_to_epi_median_px"] = _median_nn("Lymphocyte", "Epithelial")
    nn_dists["lym_to_lym_median_px"] = _median_nn("Lymphocyte", "Lymphocyte", same_cls=True)
    nn_dists["mac_to_epi_median_px"] = _median_nn("Macrophage", "Epithelial")

    # 4x4 Neighborhood composition matrix: avg fraction of class B among k nearest neighbors within radius_px
    nbr_matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.float64)
    if n > 1:
        full_tree = cKDTree(coords)
        k_eff = min(k_nbrs + 1, n)
        dists, nbrs = full_tree.query(coords, k=k_eff)
        for ci, _cname in enumerate(CLASSES):
            idx_c = np.where(labels == ci)[0]
            if len(idx_c) == 0:
                continue
            comp_rows = []
            for idx in idx_c:
                valid_nbrs = [j for d, j in zip(dists[idx], nbrs[idx]) if j != idx and d <= radius_px]
                if not valid_nbrs:
                    continue
                row = np.bincount(labels[valid_nbrs], minlength=len(CLASSES)).astype(np.float64)
                comp_rows.append(row / row.sum())
            if comp_rows:
                nbr_matrix[ci] = np.mean(comp_rows, axis=0)

    return {
        "total_cells": int(n),
        "density_per_mp": density_per_mp,
        "density_per_mm2": density_per_mm2,
        "counts": counts,
        "fractions": fractions,
        "class_density_per_mp": class_density_per_mp,
        "lym_to_epi_ratio": lym_to_epi_ratio,
        "nn_distances": nn_dists,
        "neighborhood_matrix": nbr_matrix.tolist(),
    }
