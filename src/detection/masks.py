"""Rasterize MoNuSAC XML polygons into instance, boundary, distance, and ignore masks."""

import cv2
import numpy as np

from src.preprocessing.constants import CLASS_TO_IDX
from src.preprocessing.xml_parser import parse_xml


def rasterize_nuclei(xml_path, height: int, width: int):
    """Build pixel targets from one MoNuSAC XML annotation file.

    Returns:
        inst_map: (H, W) int32, 0=background, 1..K=scored nucleus instance IDs
        fg:       (H, W) float32, binary foreground for scored nuclei
        boundary: (H, W) float32, 2-px border around each scored nucleus (separates touching cells)
        dist:     (H, W) float32, per-nucleus normalized distance-to-border in [0, 1]
        ignore:   (H, W) bool, True inside 'Ambiguous' regions
        gt_items: list of dicts {id, label, cx, cy} for scored nuclei inside image
    """
    inst_map = np.zeros((height, width), dtype=np.int32)
    boundary = np.zeros((height, width), dtype=np.uint8)
    dist = np.zeros((height, width), dtype=np.float32)
    ignore = np.zeros((height, width), dtype=np.uint8)
    gt_items = []

    nuclei = parse_xml(xml_path)
    inst_id = 0

    for n in nuclei:
        pts = np.round(n.polygon).astype(np.int32)
        if n.cell_type == "Ambiguous":
            cv2.fillPoly(ignore, [pts], 1)
            continue
        if n.cell_type not in CLASS_TO_IDX:
            continue

        cx, cy = n.centroid
        if not (0 <= cx < width and 0 <= cy < height):
            continue

        x0 = max(int(pts[:, 0].min()) - 2, 0)
        y0 = max(int(pts[:, 1].min()) - 2, 0)
        x1 = min(int(pts[:, 0].max()) + 3, width)
        y1 = min(int(pts[:, 1].max()) + 3, height)
        if x1 <= x0 or y1 <= y0:
            continue

        local_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        local_pts = pts - np.array([[x0, y0]], dtype=np.int32)
        cv2.fillPoly(local_mask, [local_pts], 1)
        if local_mask.sum() < 4:
            continue

        inst_id += 1
        sub_inst = inst_map[y0:y1, x0:x1]
        sub_inst[local_mask > 0] = inst_id

        # 2-px boundary from morphological gradient inside local box
        eroded = cv2.erode(local_mask, np.ones((3, 3), dtype=np.uint8), iterations=1)
        bnd_local = local_mask - eroded
        boundary[y0:y1, x0:x1] = np.maximum(boundary[y0:y1, x0:x1], bnd_local)

        # Normalized Euclidean distance inside this nucleus (peaks at 1.0 at center)
        dt = cv2.distanceTransform(local_mask, cv2.DIST_L2, 5)
        max_dt = dt.max()
        if max_dt > 0:
            dt = dt / max_dt
        dist[y0:y1, x0:x1] = np.maximum(dist[y0:y1, x0:x1], dt)

        gt_items.append({
            "id": inst_id,
            "label": CLASS_TO_IDX[n.cell_type],
            "cx": float(cx),
            "cy": float(cy),
        })

    fg = (inst_map > 0).astype(np.float32)
    return inst_map, fg, boundary.astype(np.float32), dist, ignore.astype(bool), gt_items
