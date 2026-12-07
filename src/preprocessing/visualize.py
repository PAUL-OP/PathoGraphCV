import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# RGB colours, one per class
CLASS_COLORS = {
    "Epithelial": (255, 0, 0),      # red
    "Lymphocyte": (0, 200, 0),      # green
    "Macrophage": (0, 120, 255),    # blue
    "Neutrophil": (255, 200, 0),    # yellow
    "Ambiguous":  (200, 0, 255),    # purple
}
DEFAULT_COLOR = (255, 255, 255)


def draw_annotations(image_rgb, nuclei, draw_centroids=True, thickness=1):
    """Return a copy of the image with outlines and centroids drawn on it."""
    canvas = image_rgb.copy()
    for n in nuclei:
        color = CLASS_COLORS.get(n.cell_type, DEFAULT_COLOR)
        pts = np.round(n.polygon).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], isClosed=True, color=color, thickness=thickness)
        if draw_centroids:
            cx, cy = int(round(n.centroid[0])), int(round(n.centroid[1]))
            cv2.circle(canvas, (cx, cy), 2, color, -1)
    return canvas


def show_side_by_side(image_rgb, nuclei, title="", save_path=None):
    annotated = draw_annotations(image_rgb, nuclei)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(image_rgb)
    axes[0].set_title("Original")
    axes[1].imshow(annotated)
    axes[1].set_title("Annotated nuclei")
    for ax in axes:
        ax.axis("off")

    present = sorted({n.cell_type for n in nuclei})
    handles = [Patch(color=np.array(CLASS_COLORS.get(c, DEFAULT_COLOR)) / 255, label=c)
               for c in present]
    axes[1].legend(handles=handles, loc="upper right", fontsize=9)

    fig.suptitle(title)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        print(f"Saved figure to {save_path}")
    plt.show()
    