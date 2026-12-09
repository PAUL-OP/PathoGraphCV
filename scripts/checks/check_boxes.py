import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from src.preprocessing.constants import CLASSES

df = pd.read_csv("data/nuclei.csv")
crops = np.load("data/crops_128.npy", mmap_mode="r")

rng = np.random.default_rng(2)
fig, axes = plt.subplots(4, 6, figsize=(14, 9.5))
for r, cls in enumerate(CLASSES):
    ids = rng.choice(df.index[df.cell_type == cls], size=6, replace=False)
    for c, i in enumerate(ids):
        row = df.loc[i]
        # top-left corner of the crop, in original-image coordinates
        ox, oy = round(row.cx) - 64, round(row.cy) - 64
        axes[r, c].imshow(crops[i])
        axes[r, c].add_patch(Rectangle(
            (row.x_min - ox, row.y_min - oy),
            row.x_max - row.x_min, row.y_max - row.y_min,
            fill=False, edgecolor="lime", linewidth=1.5))
        axes[r, c].axis("off")
    axes[r, 0].set_title(cls, loc="left", fontsize=11)
plt.tight_layout()
plt.savefig("results/stage2_box_check.png", dpi=120)
print("Saved results/stage2_box_check.png")
plt.show()