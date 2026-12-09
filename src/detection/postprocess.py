"""Sliding-window UNet inference and fast seeded instance extraction."""

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt, find_objects

from src.training.augment import MEAN, STD


def _make_blend_window(tile: int) -> np.ndarray:
    """2D cosine/Hann-like raised window so overlapping tiles blend smoothly."""
    w1d = np.hanning(tile + 2)[1:-1].astype(np.float32)
    w1d = np.maximum(w1d, 0.05)
    return np.outer(w1d, w1d)


@torch.no_grad()
def predict_full_image(model, img_rgb: np.ndarray, device: str, tile: int = 256, stride: int = 192):
    """Run sliding-window ResNet18-UNet inference on an arbitrary (H, W, 3) uint8 RGB image.

    Returns (fg_prob, bnd_prob, dist_pred), each float32 of shape (H, W) in [0, 1].
    """
    model.eval()
    h, w = img_rgb.shape[:2]
    fill = tuple(int(v) for v in img_rgb.reshape(-1, 3).mean(axis=0))

    pad_h = max(tile - h, 0)
    pad_w = max(tile - w, 0)
    if h + pad_h > tile and (h + pad_h - tile) % stride != 0:
        pad_h += stride - ((h + pad_h - tile) % stride)
    if w + pad_w > tile and (w + pad_w - tile) % stride != 0:
        pad_w += stride - ((w + pad_w - tile) % stride)

    padded = cv2.copyMakeBorder(img_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=fill)
    ph, pw = padded.shape[:2]

    ys = list(range(0, ph - tile + 1, stride))
    xs = list(range(0, pw - tile + 1, stride))
    tiles, coords = [], []
    for y in ys:
        for x in xs:
            tiles.append(padded[y:y + tile, x:x + tile])
            coords.append((y, x))

    batch = torch.from_numpy(np.stack(tiles)).to(device).permute(0, 3, 1, 2).float().div(255.0)
    mean = MEAN.to(device)
    std = STD.to(device)
    batch = (batch - mean) / std

    preds = []
    bs = 8
    for i in range(0, len(batch), bs):
        sub = batch[i:i + bs]
        with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
            out = model(sub)
        out = torch.sigmoid(out.float()).cpu().numpy()
        preds.append(out)
    preds = np.concatenate(preds, axis=0)  # (N_tiles, 3, tile, tile)

    win = _make_blend_window(tile)
    acc = np.zeros((3, ph, pw), dtype=np.float32)
    wsum = np.zeros((ph, pw), dtype=np.float32)
    for pred, (y, x) in zip(preds, coords):
        acc[:, y:y + tile, x:x + tile] += pred * win[None, :, :]
        wsum[y:y + tile, x:x + tile] += win

    acc /= np.maximum(wsum[None, :, :], 1e-6)
    acc = acc[:, :h, :w]
    return acc[0], acc[1], acc[2]


def maps_to_instances(
    fg_prob: np.ndarray,
    bnd_prob: np.ndarray,
    dist_pred: np.ndarray,
    fg_thresh: float = 0.50,
    seed_thresh: float = 0.45,
    bnd_thresh: float = 0.55,
    min_area: int = 16,
    min_seed_area: int = 4,
):
    """Extract separated nucleus instance masks and metadata from pixel probability maps.

    Returns:
        inst_map: (H, W) int32 instance labels (0=bg, 1..K=nuclei)
        instances: list of dicts {id, cx, cy, x_min, y_min, x_max, y_max, area, polygon}
    """
    fg_mask = fg_prob > fg_thresh
    seed_mask = (dist_pred > seed_thresh) & fg_mask & (bnd_prob < bnd_thresh)

    n_cc, cc_map = cv2.connectedComponents(fg_mask.astype(np.uint8), connectivity=8)
    inst_map = np.zeros_like(cc_map, dtype=np.int32)
    next_id = 1

    # Measure connected-component bounding boxes via OpenCV stats for fast per-blob processing
    _, _, cc_stats, _ = cv2.connectedComponentsWithStats(fg_mask.astype(np.uint8), connectivity=8)
    for cc_idx in range(1, n_cc):
        x0, y0, bw, bh, cc_area = cc_stats[cc_idx]
        if cc_area < min_area:
            continue
        x1, y1 = x0 + bw, y0 + bh
        blob = cc_map[y0:y1, x0:x1] == cc_idx
        sub_seeds = (seed_mask[y0:y1, x0:x1] & blob).astype(np.uint8)

        n_s, s_map, s_stats, _ = cv2.connectedComponentsWithStats(sub_seeds, connectivity=8)
        valid_seeds = [s for s in range(1, n_s) if s_stats[s, cv2.CC_STAT_AREA] >= min_seed_area]

        if len(valid_seeds) <= 1:
            inst_map[y0:y1, x0:x1][blob] = next_id
            next_id += 1
        else:
            # Cleanly remap valid seeds to 1..M and split blob by distance to nearest seed
            clean_seed = np.zeros_like(s_map, dtype=np.int32)
            for new_k, old_k in enumerate(valid_seeds, start=1):
                clean_seed[s_map == old_k] = new_k
            _, nearest = distance_transform_edt(clean_seed == 0, return_indices=True)
            assigned = clean_seed[nearest[0], nearest[1]]
            for new_k in range(1, len(valid_seeds) + 1):
                part = blob & (assigned == new_k)
                if part.sum() >= min_area:
                    inst_map[y0:y1, x0:x1][part] = next_id
                    next_id += 1

    instances = []
    if next_id == 1:
        return inst_map, instances

    # Extract geometry in a single C scan via find_objects (avoids full-image np.where per nucleus)
    slices = find_objects(inst_map)
    for inst_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sy, sx = sl
        sub = (inst_map[sy, sx] == inst_id).astype(np.uint8)
        ys_l, xs_l = np.where(sub)
        if len(ys_l) < min_area:
            inst_map[sy, sx][sub > 0] = 0
            continue
        x0, y0 = sx.start + int(xs_l.min()), sy.start + int(ys_l.min())
        x1, y1 = sx.start + int(xs_l.max()), sy.start + int(ys_l.max())
        cx, cy = float(sx.start + xs_l.mean()), float(sy.start + ys_l.mean())

        contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea).squeeze(1)
            poly = (cnt + np.array([[sx.start, sy.start]])).tolist() if cnt.ndim == 2 else [[x0, y0]]
        else:
            poly = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

        instances.append({
            "id": inst_id,
            "cx": cx,
            "cy": cy,
            "x_min": float(x0),
            "y_min": float(y0),
            "x_max": float(x1),
            "y_max": float(y1),
            "area": float(len(ys_l)),
            "polygon": poly,
        })

    return inst_map, instances
