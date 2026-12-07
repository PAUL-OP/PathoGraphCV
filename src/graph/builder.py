"""Build per-image spatial cell graphs from nuclei metadata and CNN embeddings."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree


@dataclass
class CellGraph:
    image_path: str
    patient: str
    split: str
    x: torch.Tensor          # (N, D) node features
    y: torch.Tensor          # (N,) int64 labels
    edge_index: torch.Tensor # (2, E) [src, dst]
    edge_attr: torch.Tensor  # (E, 3) [dist/scale, dx/scale, dy/scale]
    cnn_logits: torch.Tensor # (N, 4) frozen CNN baseline logits


def compute_morph_features(df: pd.DataFrame) -> np.ndarray:
    """Compute leak-free geometric morphology features from bounding box and area."""
    w = np.maximum(df["x_max"].to_numpy() - df["x_min"].to_numpy(), 1.0)
    h = np.maximum(df["y_max"].to_numpy() - df["y_min"].to_numpy(), 1.0)
    area = np.maximum(df["area"].to_numpy(), 1.0)
    log_area = np.log1p(area)
    log_w = np.log1p(w)
    log_h = np.log1p(h)
    aspect = np.log(w / h)
    extent = area / (w * h)
    return np.stack([log_area, log_w, log_h, aspect, extent], axis=1).astype(np.float32)


def _build_edges(coords: np.ndarray, mode: str, k: int, radius: float,
                 shuffle_edges: bool, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Build directed edges (src, dst) and normalized edge attributes [dist, dx, dy]."""
    n = len(coords)
    if n <= 1:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)

    tree = cKDTree(coords)
    src_list, dst_list = [], []

    if mode == "knn":
        k_eff = min(k + 1, n)
        dists, nbrs = tree.query(coords, k=k_eff)
        for i in range(n):
            for d, j in zip(dists[i], nbrs[i]):
                if j == i:
                    continue
                if radius is not None and d > radius:
                    continue
                src_list.append(j)  # neighbor j -> target i
                dst_list.append(i)
    elif mode == "radius":
        pairs = tree.query_pairs(r=radius, output_type="ndarray")
        if len(pairs) > 0:
            src_list = np.concatenate([pairs[:, 0], pairs[:, 1]]).tolist()
            dst_list = np.concatenate([pairs[:, 1], pairs[:, 0]]).tolist()
    else:
        raise ValueError(f"Unknown edge mode: {mode}")

    if not src_list:
        return np.zeros((2, 0), dtype=np.int64), np.zeros((0, 3), dtype=np.float32)

    src = np.asarray(src_list, dtype=np.int64)
    dst = np.asarray(dst_list, dtype=np.int64)

    if shuffle_edges:
        # Preserve each destination node's degree while randomizing neighbor sources
        src = rng.integers(0, n, size=len(dst), dtype=np.int64)

    scale = float(radius) if radius is not None else 120.0
    delta = (coords[src] - coords[dst]) / scale
    dist = np.linalg.norm(delta, axis=1, keepdims=True)
    edge_attr = np.concatenate([dist, delta], axis=1).astype(np.float32)
    return np.stack([src, dst], axis=0), edge_attr


def build_image_graphs(
    emb_path="data/embeddings_resnet18_ce.npz",
    nuclei_path="data/nuclei.csv",
    splits_path="data/splits.csv",
    mode="knn",
    k=8,
    radius=120.0,
    include_morph=True,
    shuffle_edges=False,
    seed=42,
) -> dict[str, list[CellGraph]]:
    """Build per-image CellGraph objects grouped by train/val/test split."""
    df = pd.read_csv(nuclei_path).merge(pd.read_csv(splits_path), on="patient")
    data = np.load(emb_path)
    embeddings = data["embeddings"].astype(np.float32)
    cnn_logits = data["logits"].astype(np.float32)

    if include_morph:
        morph = compute_morph_features(df)
        train_mask = (df["split"] == "train").to_numpy()
        mu = morph[train_mask].mean(axis=0, keepdims=True)
        sd = np.maximum(morph[train_mask].std(axis=0, keepdims=True), 1e-6)
        morph = (morph - mu) / sd
        node_feats = np.concatenate([embeddings, morph], axis=1)
    else:
        node_feats = embeddings

    rng = np.random.default_rng(seed)
    by_split = {"train": [], "val": [], "test": []}

    for img_path, grp in df.groupby("image_path", sort=True):
        idx = grp["nucleus_id"].to_numpy()
        coords = grp[["cx", "cy"]].to_numpy(dtype=np.float32)
        edge_index, edge_attr = _build_edges(coords, mode=mode, k=k, radius=radius,
                                             shuffle_edges=shuffle_edges, rng=rng)
        split = str(grp["split"].iloc[0])
        by_split[split].append(CellGraph(
            image_path=str(img_path),
            patient=str(grp["patient"].iloc[0]),
            split=split,
            x=torch.from_numpy(node_feats[idx]),
            y=torch.from_numpy(grp["label"].to_numpy(dtype=np.int64).copy()),
            edge_index=torch.from_numpy(edge_index),
            edge_attr=torch.from_numpy(edge_attr),
            cnn_logits=torch.from_numpy(cnn_logits[idx]),
        ))
    return by_split


def collate_graphs(graphs: list[CellGraph]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge a list of CellGraphs into one disconnected super-graph with offset edge indices."""
    xs, ys, edges, attrs = [], [], [], []
    offset = 0
    for g in graphs:
        xs.append(g.x)
        ys.append(g.y)
        if g.edge_index.numel() > 0:
            edges.append(g.edge_index + offset)
            attrs.append(g.edge_attr)
        offset += g.x.size(0)
    edge_index = torch.cat(edges, dim=1) if edges else torch.zeros((2, 0), dtype=torch.long)
    edge_attr = torch.cat(attrs, dim=0) if attrs else torch.zeros((0, 3), dtype=torch.float32)
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), edge_index, edge_attr
