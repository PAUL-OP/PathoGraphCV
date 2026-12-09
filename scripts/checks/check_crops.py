import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.constants import CLASSES

df = pd.read_csv("data/nuclei.csv")
crops = np.load("data/crops_128.npy", mmap_mode="r")   # mmap: reads from disk, no 1.5 GB in RAM

# ---- 1. list the centroids that fall outside their image ----
print("Centroids outside the image:")
for path, g in df.groupby("image_path"):
    h, w = cv2.imread(path, cv2.IMREAD_COLOR).shape[:2]
    bad = g[(g.cx < 0) | (g.cx >= w) | (g.cy < 0) | (g.cy >= h)]
    for r in bad.itertuples():
        print(f"  id={r.nucleus_id} {r.cell_type:<10} image={path.split(chr(92))[-1]} "
              f"size(w,h)=({w},{h}) centroid=({r.cx:.1f},{r.cy:.1f}) "
              f"bbox x[{r.x_min:.0f},{r.x_max:.0f}] y[{r.y_min:.0f},{r.y_max:.0f}]")

# ---- 2. bigger grid with a marker at the crop centre ----
rng = np.random.default_rng(1)
fig, axes = plt.subplots(4, 6, figsize=(14, 9.5))
for r, cls in enumerate(CLASSES):
    ids = rng.choice(df.index[df.cell_type == cls], size=6, replace=False)
    for c, i in enumerate(ids):
        axes[r, c].imshow(crops[i])
        axes[r, c].plot(63.5, 63.5, "+", color="lime", markersize=14, markeredgewidth=2)
        axes[r, c].axis("off")
    axes[r, 0].set_title(cls, loc="left", fontsize=11)
plt.tight_layout()
plt.savefig("results/stage2_center_check.png", dpi=120)
print("Saved results/stage2_center_check.png")
plt.show()