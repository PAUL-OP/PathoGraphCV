"""Lightweight tissue-masked stain matching to MoNuSAC reference statistics."""

import numpy as np

# Reference RGB mean and std computed from MoNuSAC training tiles (data/seg_tiles_256.npz)
MONUSAC_REF_MEAN = np.array([144.2, 67.5, 167.9], dtype=np.float32)
MONUSAC_REF_STD = np.array([43.8, 59.9, 47.3], dtype=np.float32)


def match_stain_rgb(img_rgb: np.ndarray,
                    ref_mean: np.ndarray = MONUSAC_REF_MEAN,
                    ref_std: np.ndarray = MONUSAC_REF_STD,
                    bg_thresh: float = 222.0) -> np.ndarray:
    """Shift tissue-foreground RGB mean/std toward MoNuSAC reference while preserving white glass."""
    arr = img_rgb.astype(np.float32)
    tissue = arr.mean(axis=2) < bg_thresh
    if tissue.sum() < 100:
        return img_rgb

    fg_pixels = arr[tissue]
    src_mean = fg_pixels.mean(axis=0)
    src_std = np.maximum(fg_pixels.std(axis=0), 12.0)

    # Cap contrast scaling to avoid amplifying noise on ultra-uniform patches
    gain = np.clip(ref_std / src_std, 0.5, 2.2)
    out = arr.copy()
    out[tissue] = (fg_pixels - src_mean) * gain + ref_mean
    return np.clip(out, 0, 255).astype(np.uint8)
