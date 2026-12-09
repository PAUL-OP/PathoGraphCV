"""Phase 2 end-to-end evaluation: ResNet18-UNet -> Watershed -> 128x128 Crop -> ResNet18 (+ NodeMLP)."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.detection.masks import rasterize_nuclei
from src.detection.postprocess import maps_to_instances, predict_full_image
from src.evaluation.seg_metrics import (
    compute_panoptic_quality,
    compute_semantic_metrics,
    compute_typed_detection_f1,
)
from src.graph.builder import compute_morph_features
from src.models.cnn_baseline import build_resnet18
from src.models.graph_models import NodeMLP
from src.models.unet_resnet18 import ResNet18UNet
from src.preprocessing.constants import CLASSES
from src.preprocessing.dataset_utils import find_samples, load_image_rgb
from src.training.augment import MEAN, STD

CLASS_COLORS = {
    0: (230, 57, 70),    # Epithelial - red
    1: (42, 157, 143),   # Lymphocyte - teal
    2: (233, 196, 106),  # Macrophage - amber
    3: (69, 123, 157),   # Neutrophil - blue
}


def train_node_mlp(device: str):
    """Fit Phase 1 best NodeMLP (512-d CNN + 5-d morph) strictly on train split."""
    df = pd.read_csv("data/nuclei.csv").merge(pd.read_csv("data/splits.csv"), on="patient")
    emb = np.load("data/embeddings_resnet18_ce.npz")["embeddings"].astype(np.float32)
    morph = compute_morph_features(df)

    tr_mask = (df["split"] == "train").to_numpy()
    va_mask = (df["split"] == "val").to_numpy()
    mu = morph[tr_mask].mean(axis=0, keepdims=True)
    sd = np.maximum(morph[tr_mask].std(axis=0, keepdims=True), 1e-6)
    feats = np.concatenate([emb, (morph - mu) / sd], axis=1)

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    x_tr = torch.from_numpy(feats[tr_mask]).to(device)
    y_tr = torch.from_numpy(df["label"].to_numpy(dtype=np.int64)[tr_mask]).to(device)
    x_va = torch.from_numpy(feats[va_mask]).to(device)
    y_va = df["label"].to_numpy(dtype=np.int64)[va_mask]

    mlp = NodeMLP(in_dim=feats.shape[1], hidden_dim=128, dropout=0.3).to(device)
    opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)

    best_f1, best_state = -1.0, None
    for _ in range(80):
        mlp.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(mlp(x_tr), y_tr)
        loss.backward()
        opt.step()
        sched.step()

        mlp.eval()
        with torch.no_grad():
            pred = mlp(x_va).argmax(dim=1).cpu().numpy()
        # Macro F1 across 4 classes
        f1s = []
        for c in range(4):
            tp = np.logical_and(pred == c, y_va == c).sum()
            fp = np.logical_and(pred == c, y_va != c).sum()
            fn = np.logical_and(pred != c, y_va == c).sum()
            f1s.append((2 * tp) / max(2 * tp + fp + fn, 1e-9))
        vf1 = float(np.mean(f1s))
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    mlp.eval()
    return mlp, mu, sd


@torch.no_grad()
def classify_detected_instances(img_rgb, instances, cls_model, mlp_bundle, device, crop_size=128):
    """Extract 128x128 crops around detected centroids and classify with ResNet18 & NodeMLP."""
    if not instances:
        return [], []

    half = crop_size // 2
    h, w = img_rgb.shape[:2]
    fill = tuple(int(v) for v in img_rgb.reshape(-1, 3).mean(axis=0))
    padded = cv2.copyMakeBorder(img_rgb, half, half, half, half, cv2.BORDER_CONSTANT, value=fill)

    crops = []
    for inst in instances:
        cx = min(max(int(round(inst["cx"])), 0), w - 1)
        cy = min(max(int(round(inst["cy"])), 0), h - 1)
        crops.append(padded[cy:cy + crop_size, cx:cx + crop_size])

    x = torch.from_numpy(np.stack(crops)).to(device).permute(0, 3, 1, 2).float().div(255.0)
    x = (x - MEAN.to(device)) / STD.to(device)

    feats_buf = []
    hook = cls_model.avgpool.register_forward_hook(
        lambda _m, _in, out: feats_buf.append(out.flatten(1).float())
    )
    with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
        cnn_logits = cls_model(x)
    hook.remove()

    cnn_labels = cnn_logits.float().argmax(dim=1).cpu().numpy().tolist()

    mlp, mu, sd = mlp_bundle
    emb = feats_buf[0]
    inst_df = pd.DataFrame(instances)
    morph = compute_morph_features(inst_df)
    morph_norm = torch.from_numpy((morph - mu) / sd).to(device)
    mlp_in = torch.cat([emb, morph_norm], dim=1)
    mlp_labels = mlp(mlp_in).argmax(dim=1).cpu().numpy().tolist()

    return cnn_labels, mlp_labels


def tune_thresholds_on_val(seg_model, val_records, device):
    """Select (fg_thresh, seed_thresh) maximizing validation Panoptic Quality."""
    cached = []
    for rec in val_records:
        fg_p, bnd_p, dist_p = predict_full_image(seg_model, rec["img"], device)
        cached.append((fg_p, bnd_p, dist_p, rec["inst_map"], rec["ignore"]))

    best_pq, best_cfg = -1.0, (0.50, 0.45)
    for fg_t in (0.45, 0.50, 0.55):
        for seed_t in (0.35, 0.45, 0.55):
            pqs = []
            for fg_p, bnd_p, dist_p, gt_inst, ig in cached:
                pred_inst, _ = maps_to_instances(fg_p, bnd_p, dist_p, fg_thresh=fg_t, seed_thresh=seed_t)
                pq_res, _ = compute_panoptic_quality(pred_inst, gt_inst, ig)
                pqs.append(pq_res["pq"])
            mean_pq = float(np.mean(pqs))
            if mean_pq > best_pq:
                best_pq = mean_pq
                best_cfg = (fg_t, seed_t)
    print(f"Val-tuned watershed thresholds: fg_thresh={best_cfg[0]}, seed_thresh={best_cfg[1]} (val PQ={best_pq:.4f})")
    return best_cfg, best_pq


def draw_nuclei_overlay(img_rgb, items, title):
    vis = img_rgb.copy()
    for it in items:
        cx, cy = int(round(it["cx"])), int(round(it["cy"]))
        col = CLASS_COLORS[it["label"]]
        cv2.circle(vis, (cx, cy), 4, col, -1)
        cv2.circle(vis, (cx, cy), 5, (255, 255, 255), 1)
    return vis


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    splits_df = pd.read_csv("data/splits.csv")
    pat_to_split = dict(zip(splits_df["patient"], splits_df["split"]))
    samples = find_samples("data/MoNuSAC_images_and_annotations")

    records = {"val": [], "test": []}
    for s in samples:
        sp = pat_to_split.get(s.patient)
        if sp not in records:
            continue
        img = load_image_rgb(s.image_path)
        h, w = img.shape[:2]
        inst_map, fg, _, _, ignore, gt_items = rasterize_nuclei(s.xml_path, h, w)
        records[sp].append({
            "name": s.image_path.name,
            "img": img,
            "inst_map": inst_map,
            "fg": fg,
            "ignore": ignore,
            "gt_items": gt_items,
        })

    seg_model = ResNet18UNet(pretrained=False).to(device)
    seg_model.load_state_dict(torch.load("checkpoints/unet_resnet18_seg.pt", map_location=device, weights_only=True))
    seg_model.eval()

    cls_model = build_resnet18(pretrained=False).to(device)
    cls_model.load_state_dict(torch.load("checkpoints/resnet18_ce.pt", map_location=device, weights_only=True))
    cls_model.eval()

    mlp_bundle = train_node_mlp(device)

    (fg_t, seed_t), val_pq = tune_thresholds_on_val(seg_model, records["val"], device)

    # Evaluate once on test images
    seg_dices, seg_ious, pq_rows = [], [], []
    tot_tp, tot_fp, tot_fn = 0, 0, 0
    pred_cnn_all, pred_mlp_all, true_all, ignore_masks = [], [], [], []
    vis_examples = []

    for idx, rec in enumerate(records["test"]):
        fg_p, bnd_p, dist_p = predict_full_image(seg_model, rec["img"], device)
        pred_inst, instances = maps_to_instances(fg_p, bnd_p, dist_p, fg_thresh=fg_t, seed_thresh=seed_t)

        sem = compute_semantic_metrics(pred_inst > 0, rec["fg"] > 0.5, rec["ignore"])
        pq, _ = compute_panoptic_quality(pred_inst, rec["inst_map"], rec["ignore"])
        seg_dices.append(sem["dice"])
        seg_ious.append(sem["iou"])
        pq_rows.append(pq)
        tot_tp += pq["tp"]
        tot_fp += pq["fp"]
        tot_fn += pq["fn"]

        cnn_lbls, mlp_lbls = classify_detected_instances(rec["img"], instances, cls_model, mlp_bundle, device)
        ignore_masks.append(rec["ignore"])
        for g in rec["gt_items"]:
            true_all.append({"image_idx": idx, "cx": g["cx"], "cy": g["cy"], "label": g["label"]})

        img_mlp_items = []
        for inst, cl, ml in zip(instances, cnn_lbls, mlp_lbls):
            pred_cnn_all.append({"image_idx": idx, "cx": inst["cx"], "cy": inst["cy"], "label": cl})
            item_m = {"image_idx": idx, "cx": inst["cx"], "cy": inst["cy"], "label": ml}
            pred_mlp_all.append(item_m)
            img_mlp_items.append(item_m)

        if len(vis_examples) < 3 and len(rec["gt_items"]) >= 30:
            vis_examples.append((rec["name"], rec["img"], rec["gt_items"], img_mlp_items))

    det_prec = tot_tp / max(tot_tp + tot_fp, 1)
    det_rec = tot_tp / max(tot_tp + tot_fn, 1)
    det_f1 = (2 * tot_tp) / max(2 * tot_tp + tot_fp + tot_fn, 1)
    mean_sq = float(np.mean([r["sq"] for r in pq_rows]))
    mean_pq = float(np.mean([r["pq"] for r in pq_rows]))

    e2e_cnn = compute_typed_detection_f1(pred_cnn_all, true_all, ignore_masks)
    e2e_mlp = compute_typed_detection_f1(pred_mlp_all, true_all, ignore_masks)

    print("\n=== TEST SEGMENTATION & INSTANCE DETECTION ===")
    print(f"Mean Dice: {np.mean(seg_dices):.4f} | Mean IoU: {np.mean(seg_ious):.4f} | "
          f"Mean PQ: {mean_pq:.4f} (SQ={mean_sq:.4f})")
    print(f"Micro Detection -> Precision: {det_prec:.4f} | Recall: {det_rec:.4f} | F1: {det_f1:.4f} "
          f"(TP={tot_tp}, FP={tot_fp}, FN={tot_fn})")

    print("\n=== END-TO-END TYPED DETECTION F1 (DETECTED NUCLEI, NO GT CENTROIDS) ===")
    print(f"UNet -> ResNet18        : Macro Typed F1 = {e2e_cnn['macro_typed_f1']:.4f}")
    for c in CLASSES:
        v = e2e_cnn["per_class"][c]
        print(f"  {c:<12} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} (TP={v['tp']}, FP={v['fp']}, FN={v['fn']})")

    print(f"\nUNet -> ResNet18+NodeMLP: Macro Typed F1 = {e2e_mlp['macro_typed_f1']:.4f}")
    for c in CLASSES:
        v = e2e_mlp["per_class"][c]
        print(f"  {c:<12} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} (TP={v['tp']}, FP={v['fp']}, FN={v['fn']})")

    summary = {
        "val_tuning": {"fg_thresh": fg_t, "seed_thresh": seed_t, "val_pq": val_pq},
        "test_segmentation": {
            "mean_dice": float(np.mean(seg_dices)),
            "mean_iou": float(np.mean(seg_ious)),
            "mean_pq": mean_pq,
            "mean_sq": mean_sq,
            "micro_det_precision": float(det_prec),
            "micro_det_recall": float(det_rec),
            "micro_det_f1": float(det_f1),
            "tp": tot_tp, "fp": tot_fp, "fn": tot_fn,
        },
        "test_e2e_unet_resnet18": e2e_cnn,
        "test_e2e_unet_resnet18_nodemlp": e2e_mlp,
    }
    Path("results/phase2_e2e.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved results/phase2_e2e.json")

    if vis_examples:
        fig, axes = plt.subplots(len(vis_examples), 3, figsize=(14, 4.5 * len(vis_examples)))
        if len(vis_examples) == 1:
            axes = [axes]
        for row, (name, img, gt_items, pred_items) in enumerate(vis_examples):
            axes[row][0].imshow(img); axes[row][0].set_title(f"{name} (Raw)"); axes[row][0].axis("off")
            axes[row][1].imshow(draw_nuclei_overlay(img, gt_items, "GT"))
            axes[row][1].set_title(f"Ground Truth ({len(gt_items)} nuclei)"); axes[row][1].axis("off")
            axes[row][2].imshow(draw_nuclei_overlay(img, pred_items, "Pred"))
            axes[row][2].set_title(f"E2E Predicted ({len(pred_items)} nuclei)"); axes[row][2].axis("off")
        plt.tight_layout()
        plt.savefig("results/stage6_e2e_samples.png", dpi=130)
        plt.close()
        print("Saved results/stage6_e2e_samples.png")


if __name__ == "__main__":
    main()
