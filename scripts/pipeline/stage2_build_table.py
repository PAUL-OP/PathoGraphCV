import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd

from src.preprocessing.constants import CLASSES
from src.preprocessing.nucleus_table import build_nucleus_table
from src.preprocessing.split import make_patient_split

ROOT = r"data\MoNuSAC_images_and_annotations\MoNuSAC_images_and_annotations"

# ---- 1. build and save the table ----
df = build_nucleus_table(ROOT)
df.to_csv("data/nuclei.csv", index=False)
print(f"Nuclei: {len(df)} | images: {df.image_path.nunique()} | patients: {df.patient.nunique()}")
print(df["cell_type"].value_counts().to_string(), "\n")

# ---- 2. how big are nuclei? (helps choose the crop size) ----
df["size"] = (df[["x_max", "y_max"]].values - df[["x_min", "y_min"]].values).max(axis=1)
print("Nucleus bounding-box size in pixels (longest side):")
print(df.groupby("cell_type")["size"].describe(percentiles=[.5, .95, .99]).round(1).to_string(), "\n")

# ---- 3. per-patient class counts: where do the rare classes live? ----
per_patient = pd.crosstab(df["patient"], df["cell_type"]).reindex(columns=CLASSES, fill_value=0)
print("Nuclei per patient per class:")
print(per_patient.to_string(), "\n")
for c in ["Macrophage", "Neutrophil"]:
    s = per_patient[c].sort_values(ascending=False)
    print(f"{c}: {(s > 0).sum()} of {len(s)} patients have any; "
          f"top-3 patients hold {100 * s.head(3).sum() / s.sum():.0f}% of them")

# ---- 4. patient-level split ----
splits, loss = make_patient_split(df)
splits.to_csv("data/splits.csv", index=False)
merged = df.merge(splits, on="patient")
assert merged.groupby("patient")["split"].nunique().max() == 1, "a patient is in two splits!"

print("\nPatients per split:")
print(splits["split"].value_counts().to_string())
tab = pd.crosstab(merged["split"], merged["cell_type"]).reindex(columns=CLASSES)
print("\nNuclei per split per class:")
print(tab.to_string())
print("\nShare of each class's nuclei in each split (target 70/15/15 %):")
print((100 * tab / tab.sum()).round(1).to_string())