"""Phase 0 audit: organ distribution, patient-level bootstrap CIs, and calibration."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.evaluation.bootstrap import patient_bootstrap_ci
from src.evaluation.calibration import compute_ece, fit_temperature, predict_logits
from src.models.cnn_baseline import build_resnet18
from src.preprocessing.constants import CLASSES
from src.preprocessing.tcga_organs import patient_to_organ
from src.training.dataset import CropDataset


def audit_organs():
    df = pd.read_csv("data/nuclei.csv").merge(pd.read_csv("data/splits.csv"), on="patient")
    df["organ"] = df["patient"].map(patient_to_organ)

    print("=== ORGAN DISTRIBUTION (PATIENTS) ===")
    pat_df = df[["patient", "split", "organ"]].drop_duplicates()
    print(pd.crosstab(pat_df["split"], pat_df["organ"], margins=True).to_string())

    print("\n=== ORGAN DISTRIBUTION (NUCLEI) ===")
    print(pd.crosstab(df["split"], df["organ"], margins=True).to_string())
    return df


def main():
    audit_organs()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    val_ds = CropDataset("val")
    test_ds = CropDataset("test")
    val_dl = DataLoader(val_ds, batch_size=128)
    test_dl = DataLoader(test_ds, batch_size=128)

    test_patients = test_ds.df["patient"].to_numpy()
    test_organs = test_ds.df["patient"].map(patient_to_organ).to_numpy()
    test_y = test_ds.labels

    ckpts = sorted(Path("checkpoints").glob("resnet18_*.pt"))
    if not ckpts:
        raise SystemExit("No checkpoints found in checkpoints/resnet18_*.pt")

    audit_results = {}
    print("\n=== CHECKPOINT AUDIT (TEST SET: 95% PATIENT BOOTSTRAP CIs + CALIBRATION) ===")
    for ckpt in ckpts:
        name = ckpt.stem
        model = build_resnet18(pretrained=False).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))

        val_logits, val_y = predict_logits(model, val_dl, device)
        test_logits, _ = predict_logits(model, test_dl, device)

        raw_probs = F.softmax(test_logits, dim=1).numpy()
        temp = fit_temperature(val_logits, val_y)
        cal_probs = F.softmax(test_logits / temp, dim=1).numpy()

        ece_raw = compute_ece(test_y, raw_probs)
        ece_cal = compute_ece(test_y, cal_probs)
        ci = patient_bootstrap_ci(test_y, raw_probs, test_patients, n_boot=1000, seed=42)

        # Per-organ breakdown on test split (accuracy & present-class macro F1)
        y_pred = raw_probs.argmax(axis=1)
        organ_metrics = {}
        for org in sorted(np.unique(test_organs)):
            m = test_organs == org
            present = sorted(np.unique(test_y[m]).tolist())
            f1 = float(f1_score(test_y[m], y_pred[m], labels=present, average="macro", zero_division=0))
            acc = float((test_y[m] == y_pred[m]).mean())
            organ_metrics[org] = {"n": int(m.sum()), "acc": round(acc, 3), "macro_f1_present": round(f1, 3)}

        audit_results[name] = {
            "temperature": round(temp, 4),
            "test_ece_raw": round(ece_raw, 4),
            "test_ece_calibrated": round(ece_cal, 4),
            "bootstrap_95ci": ci,
            "per_organ_test": organ_metrics,
        }

        f1_ci = ci["macro_f1"]
        mac_ci = ci["Macrophage_f1"]
        neu_ci = ci["Neutrophil_f1"]
        print(f"\n[{name}]")
        print(f"  Macro-F1: {f1_ci['point']:.3f} [{f1_ci['ci_low']:.3f}, {f1_ci['ci_high']:.3f}] | "
              f"Macrophage-F1: {mac_ci['point']:.3f} [{mac_ci['ci_low']:.3f}, {mac_ci['ci_high']:.3f}] | "
              f"Neutrophil-F1: {neu_ci['point']:.3f} [{neu_ci['ci_low']:.3f}, {neu_ci['ci_high']:.3f}]")
        print(f"  Calibration -> T={temp:.3f} | Test ECE raw={ece_raw:.4f} -> calibrated={ece_cal:.4f}")
        print(f"  Per-organ test: {organ_metrics}")

    out_path = Path("results/phase0_audit.json")
    out_path.write_text(json.dumps(audit_results, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
