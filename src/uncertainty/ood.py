"""Calibrated ensemble uncertainty, selective prediction, and Mahalanobis OOD scoring."""

import numpy as np
import torch
import torch.nn.functional as F

from src.models.cnn_baseline import build_resnet18
from src.training.augment import MEAN, STD


def fit_mahalanobis_params(train_embeddings: np.ndarray, train_labels: np.ndarray,
                           num_classes: int = 4, reg: float = 1e-2):
    """Fit class centroids and shared regularized precision matrix strictly on train embeddings."""
    means = np.stack([train_embeddings[train_labels == c].mean(axis=0) for c in range(num_classes)])
    centered = np.concatenate([train_embeddings[train_labels == c] - means[c] for c in range(num_classes)], axis=0)
    cov = np.cov(centered, rowvar=False) + reg * np.eye(train_embeddings.shape[1], dtype=np.float64)
    prec = np.linalg.inv(cov).astype(np.float32)
    return means.astype(np.float32), prec


def mahalanobis_scores(embeddings: np.ndarray, means: np.ndarray, prec: np.ndarray) -> np.ndarray:
    """Return min squared Mahalanobis distance to any in-distribution class centroid."""
    dists = []
    for c in range(len(means)):
        diff = embeddings - means[c]
        md2 = np.sum((diff @ prec) * diff, axis=1)
        dists.append(md2)
    return np.min(np.stack(dists, axis=1), axis=1)


def load_ensemble_models(ckpt_specs: list[tuple[str, float]], device: str):
    """Load list of (checkpoint_path, val_temperature) models."""
    loaded = []
    for path, temp in ckpt_specs:
        m = build_resnet18(pretrained=False).to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        m.eval()
        loaded.append((m, float(temp)))
    return loaded


@torch.no_grad()
def predict_ensemble_with_features(models_with_temps, crops_uint8: np.ndarray,
                                   device: str, batch_size: int = 128) -> dict:
    """Run 3-seed calibrated ensemble on (N, H, W, 3) uint8 crops.

    Returns mean calibrated probs, confidence, predictive entropy, model disagreement,
    and primary-model 512-d embeddings.
    """
    if len(crops_uint8) == 0:
        return {
            "probs": np.zeros((0, 4), dtype=np.float32),
            "confidence": np.zeros((0,), dtype=np.float32),
            "entropy": np.zeros((0,), dtype=np.float32),
            "disagreement": np.zeros((0,), dtype=np.float32),
            "embeddings": np.zeros((0, 512), dtype=np.float32),
        }

    mean = MEAN.to(device)
    std = STD.to(device)
    all_model_probs = []
    primary_feats = []

    for m_idx, (model, temp) in enumerate(models_with_temps):
        probs_chunks = []
        feats_buf = []
        hook = None
        if m_idx == 0:
            hook = model.avgpool.register_forward_hook(
                lambda _m, _in, out: feats_buf.append(out.flatten(1).float().cpu())
            )
        for i in range(0, len(crops_uint8), batch_size):
            xb = torch.from_numpy(crops_uint8[i:i + batch_size]).to(device)
            x = (xb.permute(0, 3, 1, 2).float().div(255.0) - mean) / std
            with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
                logits = model(x)
            probs_chunks.append(F.softmax(logits.float() / temp, dim=1).cpu().numpy())
        if hook is not None:
            hook.remove()
            primary_feats = torch.cat(feats_buf, dim=0).numpy().astype(np.float32)
        all_model_probs.append(np.concatenate(probs_chunks, axis=0))

    stacked = np.stack(all_model_probs, axis=0)  # (M, N, C)
    mean_probs = stacked.mean(axis=0)
    confidence = mean_probs.max(axis=1)
    p_clip = np.clip(mean_probs, 1e-8, 1.0)
    entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
    # Predictive disagreement: mean per-class probability std across ensemble members
    disagreement = stacked.std(axis=0).mean(axis=1)

    return {
        "probs": mean_probs.astype(np.float32),
        "confidence": confidence.astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "disagreement": disagreement.astype(np.float32),
        "embeddings": primary_feats,
    }


def risk_coverage_curve(y_true: np.ndarray, probs: np.ndarray, uncertainty: np.ndarray,
                        coverages=(1.0, 0.95, 0.90, 0.80, 0.70)):
    """Evaluate accuracy and macro-F1 when keeping only the (1 - reject) most certain samples."""
    from sklearn.metrics import f1_score

    order = np.argsort(uncertainty)  # ascending: most certain first
    preds = probs.argmax(axis=1)
    rows = []
    for cov in coverages:
        k = max(int(round(cov * len(y_true))), 1)
        idx = order[:k]
        acc = float((preds[idx] == y_true[idx]).mean())
        f1 = float(f1_score(y_true[idx], preds[idx], labels=[0, 1, 2, 3], average="macro", zero_division=0))
        rows.append({"coverage": float(cov), "n": k, "accuracy": acc, "macro_f1": f1})
    return rows
