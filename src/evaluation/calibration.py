"""Logit extraction, temperature scaling, and Expected Calibration Error (ECE)."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.augment import normalize, to_float


@torch.no_grad()
def predict_logits(model, loader, device):
    """Return raw float32 logits (N, C) and integer labels (N,)."""
    model.eval()
    logits_list, labels_list = [], []
    for xb, yb in loader:
        x = normalize(to_float(xb, device))
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        logits_list.append(logits.float().cpu())
        labels_list.append(yb)
    return torch.cat(logits_list), torch.cat(labels_list)


def fit_temperature(val_logits, val_labels):
    """Fit scalar temperature T > 0 minimizing NLL on validation logits."""
    log_t = nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=100)

    def closure():
        opt.zero_grad()
        t = torch.exp(log_t)
        loss = F.cross_entropy(val_logits / t, val_labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item())


def compute_ece(y_true, probs, n_bins=15):
    """Compute standard top-label Expected Calibration Error."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    conf = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)
