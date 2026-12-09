import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from src.preprocessing.constants import CLASSES
from src.training.augment import augment, to_float
from src.training.dataset import CropDataset

for split in ("train", "val", "test"):
    ds = CropDataset(split)
    counts = ds.df["cell_type"].value_counts().reindex(CLASSES).to_dict()
    print(f"{split}: {len(ds)} crops {counts}")

ds = CropDataset("train")
xb, yb = next(iter(DataLoader(ds, batch_size=8, shuffle=True)))
print("batch:", tuple(xb.shape), xb.dtype, "| labels:", yb.tolist())

original = to_float(xb, "cpu")
augmented = augment(original)

fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
for i in range(8):
    axes[0, i].imshow(original[i].permute(1, 2, 0))
    axes[0, i].set_title(CLASSES[yb[i]], fontsize=9)
    axes[1, i].imshow(augmented[i].permute(1, 2, 0))
    axes[0, i].axis("off"); axes[1, i].axis("off")
axes[0, 0].text(-0.1, 0.5, "original", transform=axes[0, 0].transAxes, rotation=90, va="center", ha="right")
axes[1, 0].text(-0.1, 0.5, "augmented", transform=axes[1, 0].transAxes, rotation=90, va="center", ha="right")
plt.tight_layout()
plt.savefig("results/stage3_augment_check.png", dpi=120)
print("Saved results/stage3_augment_check.png")
plt.show()