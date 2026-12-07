import numpy as np
import pandas as pd

from .constants import CLASSES


def make_patient_split(df, ratios=(0.70, 0.15, 0.15), n_trials=5000, seed=42):
    """Assign each PATIENT to train/val/test.

    Tries many random assignments and keeps the one where each class's share
    in each split is closest to the target ratios.
    """
    names = ["train", "val", "test"]
    counts = pd.crosstab(df["patient"], df["cell_type"]).reindex(columns=CLASSES, fill_value=0)
    patients = counts.index.to_numpy()
    mat = counts.to_numpy()                       # shape (n_patients, 4)
    totals = mat.sum(axis=0)

    n = len(patients)
    n_train = round(ratios[0] * n)
    n_val = round(ratios[1] * n)

    rng = np.random.default_rng(seed)             # fixed seed = reproducible
    best_loss, best_groups = None, None
    for _ in range(n_trials):
        perm = rng.permutation(n)
        groups = [perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]]
        loss = 0.0
        for g, r in zip(groups, ratios):
            share = mat[g].sum(axis=0) / totals   # fraction of each class that landed in this split
            loss += np.abs(share - r).sum()
        if best_loss is None or loss < best_loss:
            best_loss, best_groups = loss, groups

    assign = {patients[i]: name for name, g in zip(names, best_groups) for i in g}
    out = pd.DataFrame({"patient": list(assign.keys()), "split": list(assign.values())})
    return out, best_loss