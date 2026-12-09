import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd

from src.preprocessing.constants import CLASSES

df = pd.read_csv("data/nuclei.csv")
splits = pd.read_csv("data/splits.csv")
m = df.merge(splits, on="patient")

print(f"Nuclei: {len(df)} (expect 31406)")
print(df["cell_type"].value_counts().to_string(), "\n")
print("Patients per split:")
print(splits["split"].value_counts().to_string(), "\n")

assert m.groupby("patient")["split"].nunique().max() == 1, "a patient is in two splits!"
assert (df["nucleus_id"].values == range(len(df))).all(), "nucleus_id is not 0..N-1"

tab = pd.crosstab(m["split"], m["cell_type"]).reindex(columns=CLASSES)
print("Nuclei per split per class:")
print(tab.to_string(), "\n")
print("Share of each class in each split (target 70/15/15 %):")
print((100 * tab / tab.sum()).round(1).to_string())