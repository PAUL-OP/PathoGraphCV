"""Phase 4 evaluation: Spatial TME error analysis, 3-seed uncertainty/OOD, and Grad-CAM checks."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.detection.masks import rasterize_nuclei
from src.detection.postprocess import maps_to_instances, predict_full_image
from src.evaluation.calibration import compute_ece
from src.explain.gradcam import compute_gradcam_batch, perturbation_faithfulness_test
from src.models.unet_resnet18 import ResNet18UNet
from src.preprocessing.constants import CLASSES
from src.preprocessing.dataset_utils import find_samples, load_image_rgb
from src.spatial.tme_metrics import compute_spatial_metrics
from src.uncertainty.ood import (
    fit_mahalanobis_params,
    load_ensemble_models,
    mahalanobis_scores,
    predict_ensemble_with_features,
    risk_coverage_curve,
)

# Checkpoints and their Phase 0 validation-fitted temperatures
ENSEMBLE_SPECS = [
    ("checkpoints/resnet18_ce.pt", 1.8051),
    ("checkpoints/resnet18_ce_none_seed0.pt", 1.7183),
    ("checkpoints/resnet18_ce_none_seed1.pt", 1.7623),
]


def extract_crops(img_rgb: np.ndarray, coords_xy: list[tuple[float, float]], crop_size: int = 128) -> np.ndarray:
    if not coords_xy:
        return np.zeros((0, crop_size, crop_size, 3), dtype=np.uint8)
    half = crop_size // 2
    h, w = img_rgb.shape[:2]
    fill = tuple(int(v) for v in img_rgb.reshape(-1, 3).mean(axis=0))
    padded = cv2.copyMakeBorder(img_rgb, half, half, half, half, cv2.BORDER_CONSTANT, value=fill)
    out = []
    for cx, cy in coords_xy:
        ix = min(max(int(round(cx)), 0), w - 1)
        iy = min(max(int(round(cy)), 0), h - 1)
        out.append(padded[iy:iy + crop_size, ix:ix + crop_size])
    return np.stack(out)


def evaluate_oracle_uncertainty_and_xai(models_with_temps, maha_means, maha_prec, device: str):
    """Run 3-seed calibrated ensemble, selective prediction, and Grad-CAM check on test crops."""
    df = pd.read_csv("data/nuclei.csv").merge(pd.read_csv("data/splits.csv"), on="patient")
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    crops = np.load("data/crops_128.npy", mmap_mode="r")
    test_crops = np.array(crops[test_df["nucleus_id"].to_numpy()])
    test_y = test_df["label"].to_numpy(dtype=np.int64)

    ens = predict_ensemble_with_features(models_with_temps, test_crops, device=device)
    maha = mahalanobis_scores(ens["embeddings"], maha_means, maha_prec)
    preds = ens["probs"].argmax(axis=1)
    is_err = (preds != test_y).astype(np.int64)

    from sklearn.metrics import f1_score
    ens_f1 = float(f1_score(test_y, preds, labels=[0, 1, 2, 3], average="macro"))
    ens_acc = float((preds == test_y).mean())
    ens_ece = compute_ece(test_y, ens["probs"])

    err_auc_entropy = float(roc_auc_score(is_err, ens["entropy"]))
    err_auc_disagree = float(roc_auc_score(is_err, ens["disagreement"]))
    err_auc_maha = float(roc_auc_score(is_err, maha))
    rc_entropy = risk_coverage_curve(test_y, ens["probs"], ens["entropy"])

    # Grad-CAM & Perturbation faithfulness on a balanced 200-crop stratified sample
    rng = np.random.default_rng(42)
    sample_idx = []
    for c in range(4):
        c_idx = np.where(test_y == c)[0]
        take = min(50, len(c_idx))
        sample_idx.append(rng.choice(c_idx, size=take, replace=False))
    sample_idx = np.concatenate(sample_idx)
    cam_crops = test_crops[sample_idx]
    primary_model = models_with_temps[0][0]
    cams, _ = compute_gradcam_batch(primary_model, cam_crops, device=device)
    faithfulness = perturbation_faithfulness_test(primary_model, cam_crops, cams, device=device)

    # Save 8-example Grad-CAM visualization (4 correct, 4 incorrect/high-uncertainty)
    corr_idx = np.where(preds == test_y)[0]
    err_idx = np.where(preds != test_y)[0]
    vis_ids = np.concatenate([
        rng.choice(corr_idx, size=min(4, len(corr_idx)), replace=False),
        rng.choice(err_idx, size=min(4, len(err_idx)), replace=False),
    ])
    vis_cams, _ = compute_gradcam_batch(primary_model, test_crops[vis_ids], device=device)
    fig, axes = plt.subplots(2, len(vis_ids), figsize=(2.4 * len(vis_ids), 5.2))
    for col, idx in enumerate(vis_ids):
        img = test_crops[idx]
        heat = cv2.applyColorMap((vis_cams[col] * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
        t_lbl, p_lbl = CLASSES[test_y[idx]][:4], CLASSES[preds[idx]][:4]
        axes[0, col].imshow(img)
        axes[0, col].set_title(f"GT:{t_lbl} P:{p_lbl}", fontsize=8)
        axes[0, col].axis("off")
        axes[1, col].imshow(overlay)
        axes[1, col].set_title(f"conf:{ens['confidence'][idx]:.2f} MD:{maha[idx]:.0f}", fontsize=8)
        axes[1, col].axis("off")
    plt.tight_layout()
    plt.savefig("results/stage7_gradcam_examples.png", dpi=130)
    plt.close()

    return {
        "ensemble_3seed_test": {
            "accuracy": ens_acc,
            "macro_f1": ens_f1,
            "ece": ens_ece,
            "error_detection_auroc": {
                "entropy": err_auc_entropy,
                "disagreement": err_auc_disagree,
                "mahalanobis": err_auc_maha,
            },
            "risk_coverage_by_entropy": rc_entropy,
        },
        "gradcam_faithfulness": faithfulness,
    }


def evaluate_e2e_spatial_and_ood(models_with_temps, maha_means, maha_prec, device: str):
    """Compare GT vs E2E predicted spatial TME metrics and OOD separation of FP detections."""
    splits_df = pd.read_csv("data/splits.csv")
    pat_to_split = dict(zip(splits_df["patient"], splits_df["split"]))
    samples = find_samples("data/MoNuSAC_images_and_annotations")

    # Use val-tuned thresholds from Phase 2
    p2 = json.loads(Path("results/phase2_e2e.json").read_text())
    fg_t = p2["val_tuning"]["fg_thresh"]
    seed_t = p2["val_tuning"]["seed_thresh"]

    seg_model = ResNet18UNet(pretrained=False).to(device)
    seg_model.load_state_dict(torch.load("checkpoints/unet_resnet18_seg.pt", map_location=device, weights_only=True))
    seg_model.eval()

    gt_stats, pred_stats = [], []
    is_unmatched_fp, det_entropy, det_maha, det_disagree = [], [], [], []
    det_pred_labels, det_matched_tp = [], []

    for s in samples:
        if pat_to_split.get(s.patient) != "test":
            continue
        img = load_image_rgb(s.image_path)
        h, w = img.shape[:2]
        _, _, _, _, ignore, gt_items = rasterize_nuclei(s.xml_path, h, w)

        fg_p, bnd_p, dist_p = predict_full_image(seg_model, img, device)
        _, instances = maps_to_instances(fg_p, bnd_p, dist_p, fg_thresh=fg_t, seed_thresh=seed_t)

        # Keep detected nuclei outside Ambiguous ignore regions
        kept = []
        for inst in instances:
            iy = min(max(int(round(inst["cy"])), 0), h - 1)
            ix = min(max(int(round(inst["cx"])), 0), w - 1)
            if not ignore[iy, ix]:
                kept.append(inst)

        crops = extract_crops(img, [(k["cx"], k["cy"]) for k in kept])
        ens = predict_ensemble_with_features(models_with_temps, crops, device=device)
        maha = mahalanobis_scores(ens["embeddings"], maha_means, maha_prec) if len(kept) > 0 else np.zeros((0,))
        pred_lbls = ens["probs"].argmax(axis=1) if len(kept) > 0 else np.zeros((0,), dtype=int)

        # Spatial TME metrics: Ground truth vs End-to-End predicted
        gt_coords = np.array([[g["cx"], g["cy"]] for g in gt_items], dtype=np.float32) if gt_items else np.zeros((0, 2))
        gt_lbls = np.array([g["label"] for g in gt_items], dtype=np.int64) if gt_items else np.zeros((0,), dtype=np.int64)
        pr_coords = np.array([[k["cx"], k["cy"]] for k in kept], dtype=np.float32) if kept else np.zeros((0, 2))

        gt_m = compute_spatial_metrics(gt_coords, gt_lbls, h, w)
        pr_m = compute_spatial_metrics(pr_coords, pred_lbls, h, w)
        gt_stats.append(gt_m)
        pred_stats.append(pr_m)

        # Match detected centroids to GT centroids (dist <= 12 px) to score OOD on extra detections
        used_gt = set()
        for pi, inst in enumerate(kept):
            best_d, best_gi = 1e9, None
            for gi, g in enumerate(gt_items):
                if gi in used_gt:
                    continue
                d = ((inst["cx"] - g["cx"]) ** 2 + (inst["cy"] - g["cy"]) ** 2) ** 0.5
                if d <= 12.0 and d < best_d:
                    best_d, best_gi = d, gi
            matched = best_gi is not None
            if matched:
                used_gt.add(best_gi)
            is_unmatched_fp.append(0 if matched else 1)
            det_entropy.append(float(ens["entropy"][pi]))
            det_maha.append(float(maha[pi]))
            det_disagree.append(float(ens["disagreement"][pi]))
            det_pred_labels.append(int(pred_lbls[pi]))
            det_matched_tp.append(1 if (matched and pred_lbls[pi] == gt_items[best_gi]["label"]) else 0)

    # Spatial distortion summary across all test images
    dens_gt = np.array([x["density_per_mp"] for x in gt_stats])
    dens_pr = np.array([x["density_per_mp"] for x in pred_stats])
    lym_frac_gt = np.array([x["fractions"]["Lymphocyte"] for x in gt_stats])
    lym_frac_pr = np.array([x["fractions"]["Lymphocyte"] for x in pred_stats])
    epi_frac_gt = np.array([x["fractions"]["Epithelial"] for x in gt_stats])
    epi_frac_pr = np.array([x["fractions"]["Epithelial"] for x in pred_stats])

    nn_pairs = [(g["nn_distances"]["epi_to_lym_median_px"], p["nn_distances"]["epi_to_lym_median_px"])
                for g, p in zip(gt_stats, pred_stats)
                if g["nn_distances"]["epi_to_lym_median_px"] is not None
                and p["nn_distances"]["epi_to_lym_median_px"] is not None]

    # OOD separation of unmatched FP detections vs matched TP detections
    fp_arr = np.array(is_unmatched_fp)
    ood_auroc_maha = float(roc_auc_score(fp_arr, np.array(det_maha)))
    ood_auroc_ent = float(roc_auc_score(fp_arr, np.array(det_entropy)))
    ood_auroc_dis = float(roc_auc_score(fp_arr, np.array(det_disagree)))

    # Macrophage FP precision before vs after filtering high-entropy / high-Mahalanobis predictions
    mac_mask = np.array(det_pred_labels) == CLASSES.index("Macrophage")
    tp_arr = np.array(det_matched_tp)
    mac_prec_raw = float(tp_arr[mac_mask].mean()) if mac_mask.any() else 0.0
    ent_arr = np.array(det_entropy)
    maha_arr = np.array(det_maha)
    ent_thr = float(np.percentile(ent_arr, 80))
    maha_thr = float(np.percentile(maha_arr, 80))
    keep_clean = (ent_arr <= ent_thr) & (maha_arr <= maha_thr)
    mac_clean = mac_mask & keep_clean
    mac_prec_filtered = float(tp_arr[mac_clean].mean()) if mac_clean.any() else 0.0

    return {
        "spatial_tme_gt_vs_e2e": {
            "n_test_images": len(gt_stats),
            "density_per_mp_corr": float(np.corrcoef(dens_gt, dens_pr)[0, 1]),
            "density_per_mp_mae": float(np.mean(np.abs(dens_gt - dens_pr))),
            "lymphocyte_frac_mae": float(np.mean(np.abs(lym_frac_gt - lym_frac_pr))),
            "lymphocyte_frac_corr": float(np.corrcoef(lym_frac_gt, lym_frac_pr)[0, 1]),
            "epithelial_frac_mae": float(np.mean(np.abs(epi_frac_gt - epi_frac_pr))),
            "epithelial_frac_corr": float(np.corrcoef(epi_frac_gt, epi_frac_pr)[0, 1]),
            "epi_to_lym_nn_dist_n_pairs": len(nn_pairs),
            "epi_to_lym_nn_dist_mae_px": float(np.mean([abs(a - b) for a, b in nn_pairs])) if nn_pairs else None,
        },
        "e2e_ood_unmatched_detection": {
            "n_matched": int((fp_arr == 0).sum()),
            "n_unmatched": int((fp_arr == 1).sum()),
            "auroc_mahalanobis": ood_auroc_maha,
            "auroc_entropy": ood_auroc_ent,
            "auroc_disagreement": ood_auroc_dis,
            "macrophage_precision_raw_ensemble": mac_prec_raw,
            "macrophage_precision_after_top20pct_uncertain_filter": mac_prec_filtered,
        },
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models_with_temps = load_ensemble_models(ENSEMBLE_SPECS, device)

    df = pd.read_csv("data/nuclei.csv").merge(pd.read_csv("data/splits.csv"), on="patient")
    tr_mask = (df["split"] == "train").to_numpy()
    tr_emb = np.load("data/embeddings_resnet18_ce.npz")["embeddings"].astype(np.float32)[tr_mask]
    tr_y = df["label"].to_numpy(dtype=np.int64)[tr_mask]
    maha_means, maha_prec = fit_mahalanobis_params(tr_emb, tr_y)

    oracle_res = evaluate_oracle_uncertainty_and_xai(models_with_temps, maha_means, maha_prec, device)
    e2e_res = evaluate_e2e_spatial_and_ood(models_with_temps, maha_means, maha_prec, device)

    out = {**oracle_res, **e2e_res}
    Path("results/phase4_spatial_uncertainty_xai.json").write_text(json.dumps(out, indent=2))

    ens = out["ensemble_3seed_test"]
    print("=== 3-SEED CALIBRATED ENSEMBLE (TEST CROPS) ===")
    print(f"Accuracy: {ens['accuracy']:.4f} | Macro-F1: {ens['macro_f1']:.4f} | ECE: {ens['ece']:.4f}")
    print(f"Error Detection AUROC -> Entropy: {ens['error_detection_auroc']['entropy']:.3f} | "
          f"Disagreement: {ens['error_detection_auroc']['disagreement']:.3f} | "
          f"Mahalanobis: {ens['error_detection_auroc']['mahalanobis']:.3f}")
    print("Risk-Coverage (by Entropy):", [(r["coverage"], round(r["macro_f1"], 3), round(r["accuracy"], 3))
                                        for r in ens["risk_coverage_by_entropy"]])

    gf = out["gradcam_faithfulness"]
    print("\n=== GRAD-CAM FAITHFULNESS (200 STRATIFIED TEST CROPS) ===")
    print(f"Conf drop top-25% Grad-CAM: {gf['drop_top25_gradcam']:.4f} vs random-25%: {gf['drop_rand25_baseline']:.4f}")
    print(f"Conf drop mask center 48x48: {gf['drop_mask_center_48x48']:.4f} vs surround: {gf['drop_mask_surround']:.4f} | "
          f"Center energy frac: {gf['gradcam_center_48x48_energy_frac']:.3f}")

    sp = out["spatial_tme_gt_vs_e2e"]
    print("\n=== SPATIAL TME METRICS: GT vs E2E PREDICTED (TEST IMAGES) ===")
    print(f"Density corr: {sp['density_per_mp_corr']:.3f} | Lym frac MAE: {sp['lymphocyte_frac_mae']:.3f} (r={sp['lymphocyte_frac_corr']:.3f}) | "
          f"Epi frac MAE: {sp['epithelial_frac_mae']:.3f} (r={sp['epithelial_frac_corr']:.3f}) | "
          f"Epi->Lym NN dist MAE: {sp['epi_to_lym_nn_dist_mae_px']:.1f} px")

    od = out["e2e_ood_unmatched_detection"]
    print("\n=== E2E OOD / UNCERTAINTY FILTERING ===")
    print(f"Unmatched vs Matched AUROC -> Mahalanobis: {od['auroc_mahalanobis']:.3f} | "
          f"Entropy: {od['auroc_entropy']:.3f} | Disagreement: {od['auroc_disagreement']:.3f}")
    print(f"Macrophage precision: raw ensemble={od['macrophage_precision_raw_ensemble']:.3f} -> "
          f"after filtering top-20% uncertain={od['macrophage_precision_after_top20pct_uncertain_filter']:.3f}")
    print("\nSaved results/phase4_spatial_uncertainty_xai.json and results/stage7_gradcam_examples.png")


if __name__ == "__main__":
    main()
