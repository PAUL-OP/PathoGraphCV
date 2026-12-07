"""Segmentation (Dice, IoU, PQ) and end-to-end typed detection metrics."""

import numpy as np

from src.preprocessing.constants import CLASSES


def compute_semantic_metrics(fg_pred: np.ndarray, fg_true: np.ndarray, ignore: np.ndarray):
    """Binary Dice and IoU excluding 'Ambiguous' ignore pixels."""
    valid = ~ignore
    p = fg_pred[valid].astype(bool)
    t = fg_true[valid].astype(bool)
    inter = np.logical_and(p, t).sum()
    union = np.logical_or(p, t).sum()
    denom = p.sum() + t.sum()
    dice = float((2.0 * inter) / max(denom, 1))
    iou = float(inter / max(union, 1))
    return {"dice": dice, "iou": iou}


def compute_panoptic_quality(pred_inst: np.ndarray, true_inst: np.ndarray,
                             ignore: np.ndarray, iou_thresh: float = 0.5):
    """Compute Panoptic Quality (PQ = DQ * SQ), Detection F1, Precision, Recall.

    Predictions overlapping >50% with 'Ambiguous' ignore regions are excluded (not FP).
    """
    true_ids = [int(i) for i in np.unique(true_inst) if i > 0]
    pred_ids = [int(i) for i in np.unique(pred_inst) if i > 0]

    # Exclude predicted instances mostly inside Ambiguous ignore zones
    kept_pred_ids = []
    for pid in pred_ids:
        pm = pred_inst == pid
        if ignore[pm].mean() > 0.5:
            continue
        kept_pred_ids.append(pid)

    tp, iou_sum = 0, 0.0
    matched_preds = set()
    matched_pairs = []

    for tid in true_ids:
        tm = true_inst == tid
        overlaps = pred_inst[tm]
        cand_ids = [int(p) for p in np.unique(overlaps) if p > 0 and p in kept_pred_ids and p not in matched_preds]
        best_iou, best_pid = 0.0, None
        for pid in cand_ids:
            pm = pred_inst == pid
            inter = np.logical_and(tm, pm).sum()
            union = np.logical_or(tm, pm).sum()
            iou = inter / max(union, 1)
            if iou > best_iou:
                best_iou, best_pid = iou, pid
        if best_pid is not None and best_iou >= iou_thresh:
            tp += 1
            iou_sum += best_iou
            matched_preds.add(best_pid)
            matched_pairs.append((tid, best_pid, float(best_iou)))

    fp = len(kept_pred_ids) - tp
    fn = len(true_ids) - tp
    dq = tp / max(tp + 0.5 * fp + 0.5 * fn, 1e-9)
    sq = iou_sum / max(tp, 1)
    pq = dq * sq
    prec = tp / max(tp + fp, 1e-9)
    rec = tp / max(tp + fn, 1e-9)
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": float(prec), "recall": float(rec),
        "dq_f1": float(dq), "sq": float(sq), "pq": float(pq),
    }, matched_pairs


def compute_typed_detection_f1(
    pred_items: list[dict],
    true_items: list[dict],
    ignore_masks: list[np.ndarray],
    dist_thresh: float = 12.0,
):
    """End-to-end per-class typed detection F1 across images (centroid distance matching).

    pred_items / true_items: dicts with {image_idx, cx, cy, label}.
    Predictions inside ignore_masks[image_idx] are excluded as don't-care.
    """
    by_img_pred = {}
    for p in pred_items:
        ig = ignore_masks[p["image_idx"]]
        iy = min(max(int(round(p["cy"])), 0), ig.shape[0] - 1)
        ix = min(max(int(round(p["cx"])), 0), ig.shape[1] - 1)
        if ig[iy, ix]:
            continue
        by_img_pred.setdefault(p["image_idx"], []).append(p)

    by_img_true = {}
    for t in true_items:
        by_img_true.setdefault(t["image_idx"], []).append(t)

    per_class = {c: {"tp": 0, "fp": 0, "fn": 0} for c in CLASSES}
    all_imgs = set(by_img_pred.keys()) | set(by_img_true.keys())

    for img_idx in all_imgs:
        preds = by_img_pred.get(img_idx, [])
        trues = by_img_true.get(img_idx, [])

        # Match same-class or spatial nearest? Typed detection requires matching BOTH location & class:
        # First match spatial instances greedily by closest distance, then score class match.
        used_p = set()
        used_t = set()
        pairs = []
        for ti, t in enumerate(trues):
            for pi, p in enumerate(preds):
                d = ((t["cx"] - p["cx"]) ** 2 + (t["cy"] - p["cy"]) ** 2) ** 0.5
                if d <= dist_thresh:
                    pairs.append((d, ti, pi))
        pairs.sort()

        for _d, ti, pi in pairs:
            if ti in used_t or pi in used_p:
                continue
            used_t.add(ti)
            used_p.add(pi)
            tc = CLASSES[trues[ti]["label"]]
            pc = CLASSES[preds[pi]["label"]]
            if tc == pc:
                per_class[tc]["tp"] += 1
            else:
                per_class[tc]["fn"] += 1
                per_class[pc]["fp"] += 1

        for ti, t in enumerate(trues):
            if ti not in used_t:
                per_class[CLASSES[t["label"]]]["fn"] += 1
        for pi, p in enumerate(preds):
            if pi not in used_p:
                per_class[CLASSES[p["label"]]]["fp"] += 1

    out = {}
    f1s = []
    for c in CLASSES:
        tp, fp, fn = per_class[c]["tp"], per_class[c]["fp"], per_class[c]["fn"]
        pr = tp / max(tp + fp, 1e-9)
        rc = tp / max(tp + fn, 1e-9)
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1e-9)
        f1s.append(f1)
        out[c] = {"tp": tp, "fp": fp, "fn": fn,
                  "precision": float(pr), "recall": float(rc), "f1": float(f1)}
    return {"macro_typed_f1": float(np.mean(f1s)), "per_class": out}
