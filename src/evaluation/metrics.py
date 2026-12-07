import numpy as np
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from src.preprocessing.constants import CLASSES

LABELS = list(range(len(CLASSES)))


def compute_metrics(y_true, probs):
    """y_true: (N,) integer labels. probs: (N, 4) predicted class probabilities."""
    probs = probs.astype(np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)     # make rows sum to exactly 1 (sklearn checks)
    y_pred = probs.argmax(axis=1)

    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0)

    return {
        "macro_roc_auc": float(roc_auc_score(y_true, probs, multi_class="ovr",
                                             average="macro", labels=LABELS)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float((y_true == y_pred).mean()),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(support[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }


def print_report(m, title):
    print(f"\n=== {title} ===")
    print(f"macro ROC-AUC (OvR): {m['macro_roc_auc']:.4f} | macro F1: {m['macro_f1']:.4f} | "
          f"balanced accuracy: {m['balanced_accuracy']:.4f} | accuracy: {m['accuracy']:.4f}")
    print(f"{'class':<12}{'precision':>10}{'recall':>9}{'f1':>8}{'support':>9}")
    for c, v in m["per_class"].items():
        print(f"{c:<12}{v['precision']:>10.3f}{v['recall']:>9.3f}{v['f1']:>8.3f}{v['support']:>9d}")
    print("confusion matrix (rows = true class, columns = predicted):")
    for c, row in zip(CLASSES, m["confusion_matrix"]):
        print(f"  {c:<12}", row)