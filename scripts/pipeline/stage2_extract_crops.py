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
from src.preprocessing.dataset_utils import load_image_rgb

CROP = 128
HALF = CROP // 2

df = pd.read_csv("data/nuclei.csv")
crops = np.zeros((len(df), CROP, CROP, 3), dtype=np.uint8)
out_of_bounds, touches_border = 0, 0

for image_path, group in df.groupby("image_path"):          # read each image only once
    img = load_image_rgb(image_path)
    h, w = img.shape[:2]
    fill = tuple(int(v) for v in img.reshape(-1, 3).mean(axis=0))   # mean colour (RGB)
    padded = cv2.copyMakeBorder(img, HALF, HALF, HALF, HALF,
                                cv2.BORDER_CONSTANT, value=fill)

    for row in group.itertuples():
        cx, cy = int(round(row.cx)), int(round(row.cy))
        if not (0 <= cx < w and 0 <= cy < h):
            out_of_bounds += 1
            cx, cy = min(max(cx, 0), w - 1), min(max(cy, 0), h - 1)
        if cx - HALF < 0 or cy - HALF < 0 or cx + HALF > w or cy + HALF > h:
            touches_border += 1
        # In padded coordinates the centroid is at (cx + HALF, cy + HALF),
        # so a CROP-sized window centred on it starts at (cx, cy).
        crops[row.nucleus_id] = padded[cy:cy + CROP, cx:cx + CROP]

np.save("data/crops_128.npy", crops)

print(f"crops array: {crops.shape}, {crops.nbytes / 1e6:.0f} MB")
print(f"centroids outside image: {out_of_bounds}")
print(f"crops that needed padding: {touches_border} ({100 * touches_border / len(df):.1f}%)")
print(f"completely black crops: {(crops.reshape(len(df), -1).max(axis=1) == 0).sum()}")

# ---- example grid: 10 random crops per class ----
rng = np.random.default_rng(0)
fig, axes = plt.subplots(4, 10, figsize=(15, 6.5))
for r, cls in enumerate(CLASSES):
    ids = rng.choice(df.index[df.cell_type == cls], size=10, replace=False)
    for c, i in enumerate(ids):
        axes[r, c].imshow(crops[i])
        axes[r, c].axis("off")
    axes[r, 0].set_title(cls, loc="left", fontsize=11)
plt.tight_layout()
plt.savefig("results/stage2_crop_examples.png", dpi=120)
print("Saved results/stage2_crop_examples.png")
plt.show()