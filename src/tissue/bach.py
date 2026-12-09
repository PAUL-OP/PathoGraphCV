"""BACH (ICIAR 2018) microscopy dataset loader, stratified split, and 3x4 tile extraction."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

BACH_CLASSES = ["Normal", "Benign", "InSitu", "Invasive"]
BACH_TO_IDX = {c: i for i, c in enumerate(BACH_CLASSES)}
BACH_UM_PER_PX = 0.42


def build_bach_table(root: str = "data/BACH/ICIAR2018_BACH_Challenge/Photos",
                     out_csv: str = "data/bach_splits.csv",
                     seed: int = 42) -> pd.DataFrame:
    """Index all 400 BACH microscopy ROIs with a reproducible 70/15/15 stratified split.

    Note: BACH Photos/ does not provide patient IDs, so splitting is image-stratified.
    """
    if Path(out_csv).exists():
        return pd.read_csv(out_csv)

    root_p = Path(root)
    gt_csv = root_p / "microscopy_ground_truth.csv"
    gt = pd.read_csv(gt_csv, header=None, names=["filename", "label_name"])

    rows = []
    for i, r in gt.iterrows():
        cls_name = str(r["label_name"]).strip()
        img_path = root_p / cls_name / str(r["filename"]).strip()
        if not img_path.exists():
            raise FileNotFoundError(f"Missing BACH image: {img_path}")
        rows.append({
            "roi_id": i,
            "filename": img_path.name,
            "image_path": str(img_path),
            "label_name": cls_name,
            "label": BACH_TO_IDX[cls_name],
            "is_cancer": int(cls_name in ("InSitu", "Invasive")),
        })
    df = pd.DataFrame(rows)

    y = df["label"].to_numpy()
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, tmp_idx = next(sss1.split(df, y))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    va_rel, te_rel = next(sss2.split(df.iloc[tmp_idx], y[tmp_idx]))

    splits = np.empty(len(df), dtype=object)
    splits[tr_idx] = "train"
    splits[tmp_idx[va_rel]] = "val"
    splits[tmp_idx[te_rel]] = "test"
    df["split"] = splits

    Path(out_csv).parent.mkdir(exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Built {out_csv}: {len(df)} ROIs -> {df['split'].value_counts().to_dict()}")
    return df


def extract_bach_grid_bags(img_rgb: np.ndarray, tile_size: int = 224) -> np.ndarray:
    """Split a (1536, 2048, 3) BACH ROI (or arbitrary image) into a 3x4 grid of tiles.

    Returns uint8 array of shape (12, tile_size, tile_size, 3) in row-major order.
    """
    h, w = img_rgb.shape[:2]
    # Resize cleanly to (3*512, 4*512) if an arbitrary uploaded image has different aspect ratio
    if (h, w) != (1536, 2048):
        img_rgb = cv2.resize(img_rgb, (2048, 1536), interpolation=cv2.INTER_AREA)
    tiles = []
    for r in range(3):
        for c in range(4):
            patch = img_rgb[r * 512:(r + 1) * 512, c * 512:(c + 1) * 512]
            if tile_size != 512:
                patch = cv2.resize(patch, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
            tiles.append(patch)
    return np.stack(tiles, axis=0)


def build_or_load_bach_bags(cache_path: str = "data/bach_bags_224.npz", tile_size: int = 224) -> dict:
    """Cache all 400 BACH 3x4 tile bags as uint8 (~240 MB) for fast training on RTX 2050."""
    df = build_bach_table()
    if Path(cache_path).exists():
        d = np.load(cache_path)
        print(f"Loaded cached BACH bags from {cache_path}: bags={d['bags'].shape}")
        return {"df": df, "bags": d["bags"]}

    bags = []
    for path in df["image_path"]:
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        bags.append(extract_bach_grid_bags(rgb, tile_size=tile_size))
    bags_arr = np.stack(bags, axis=0)  # (400, 12, 224, 224, 3) uint8
    np.savez(cache_path, bags=bags_arr)
    print(f"Cached {cache_path}: bags={bags_arr.shape}, {bags_arr.nbytes / 1e6:.1f} MB")
    return {"df": df, "bags": bags_arr}
