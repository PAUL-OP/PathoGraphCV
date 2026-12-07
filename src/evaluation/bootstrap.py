"""Patient-level bootstrap confidence intervals for cell classification metrics."""

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

from src.preprocessing.constants import CLASSES

LABELS = list(range(len(CLASSES)))


def patient_bootstrap_ci(y_true, probs, patients, n_boot=1000, alpha=0.05, seed=42):
    """Resample PATIENTS with replacement and return (point, low, high) 95% CIs.

    Sampling by patient (not by nucleus) respects correlation within slides/patients.
    """
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    patients = np.asarray(patients)

    unique_pats = np.unique(patients)
    pat_indices = [np.where(patients == p)[0] for p in unique_pats]
    n_pats = len(unique_pats)

    rng = np.random.default_rng(seed)
    stats = {"macro_f1": [], "balanced_accuracy": [], "macro_roc_auc": [],
             "Macrophage_f1": [], "Neutrophil_f1": []}

    for _ in range(n_boot):
        chosen = rng.integers(0, n_pats, size=n_pats)
        idx = np.concatenate([pat_indices[c] for c in chosen])
        yb, pb = y_true[idx], probs[idx]
        yp = pb.argmax(axis=1)

        per_f1 = f1_score(yb, yp, labels=LABELS, average=None, zero_division=0)
        stats["macro_f1"].append(float(per_f1.mean()))
        stats["balanced_accuracy"].append(float(balanced_accuracy_score(yb, yp)))
        stats["Macrophage_f1"].append(float(per_f1[CLASSES.index("Macrophage")]))
        stats["Neutrophil_f1"].append(float(per_f1[CLASSES.index("Neutrophil")]))
        if len(np.unique(yb)) == len(LABELS):
            stats["macro_roc_auc"].append(float(
                roc_auc_score(yb, pb, multi_class="ovr", average="macro", labels=LABELS)))

    # Point estimates on full array
    yp_full = probs.argmax(axis=1)
    per_full = f1_score(y_true, yp_full, labels=LABELS, average=None, zero_division=0)
    points = {
        "macro_f1": float(per_full.mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, yp_full)),
        "macro_roc_auc": float(roc_auc_score(y_true, probs, multi_class="ovr",
                                             average="macro", labels=LABELS)),
        "Macrophage_f1": float(per_full[CLASSES.index("Macrophage")]),
        "Neutrophil_f1": float(per_full[CLASSES.index("Neutrophil")]),
    }

    lo_q, hi_q = 100 * (alpha / 2), 100 * (1 - alpha / 2)
    out = {}
    for k, vals in stats.items():
        arr = np.asarray(vals, dtype=np.float64)
        out[k] = {
            "point": points[k],
            "ci_low": float(np.percentile(arr, lo_q)),
            "ci_high": float(np.percentile(arr, hi_q)),
        }
    return out
