import numpy as np
import pandas as pd
from PIL import Image

from .constants import CLASS_TO_IDX
from .dataset_utils import find_samples
from .xml_parser import parse_xml


def polygon_area(poly):
    """Shoelace formula: area of a polygon in pixels^2."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def build_nucleus_table(data_root):
    """One row per nucleus across the whole dataset.

    Nuclei whose centroid lies outside the image are dropped: there is
    no visible cell to classify, so a crop would be label noise.
    """
    rows, dropped = [], []
    for s in find_samples(data_root):
        with Image.open(s.image_path) as im:       # reads only the header, fast
            w, h = im.size
        for n in parse_xml(s.xml_path):
            if n.cell_type not in CLASS_TO_IDX:    # skip anything that isn't one of our 4 classes
                continue
            cx, cy = n.centroid
            if not (0 <= cx < w and 0 <= cy < h):
                dropped.append((s.image_path.name, n.cell_type, round(cx, 1), round(cy, 1)))
                continue
            p = n.polygon
            rows.append(dict(
                patient=s.patient,
                image_path=str(s.image_path),
                cell_type=n.cell_type,
                label=CLASS_TO_IDX[n.cell_type],
                cx=cx, cy=cy,
                x_min=p[:, 0].min(), y_min=p[:, 1].min(),
                x_max=p[:, 0].max(), y_max=p[:, 1].max(),
                area=polygon_area(p),
            ))

    print(f"Dropped {len(dropped)} nuclei with centroid outside the image:")
    for d in dropped:
        print("  ", d)

    df = pd.DataFrame(rows)
    df.insert(0, "nucleus_id", np.arange(len(df)))   # row number = ID, used to index crops
    return df