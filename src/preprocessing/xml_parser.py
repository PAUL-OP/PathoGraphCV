from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

# Canonical class names we care about. Anything else is kept under its own name.
CANONICAL = {
    "epithelial": "Epithelial",
    "lymphocyte": "Lymphocyte",
    "macrophage": "Macrophage",
    "neutrophil": "Neutrophil",
    "ambiguous": "Ambiguous",
}


@dataclass
class Nucleus:
    cell_type: str          # e.g. "Lymphocyte"
    polygon: np.ndarray     # shape (N, 2), columns are (x, y)
    centroid: tuple         # (cx, cy) in pixel coordinates


def normalise_label(raw):
    """Clean up a raw label so 'epithelial ' and 'Epithelial' match."""
    if not raw:
        return "Unknown"
    return CANONICAL.get(raw.strip().lower(), raw.strip())


def polygon_centroid(poly):
    """Area-weighted centroid (shoelace formula).

    More accurate than averaging the vertices, because vertices can be
    unevenly spaced along the outline.
    """
    x, y = poly[:, 0], poly[:, 1]
    x_next, y_next = np.roll(x, -1), np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-9:                      # degenerate polygon: fall back to mean
        return float(x.mean()), float(y.mean())
    cx = ((x + x_next) * cross).sum() / (6.0 * area)
    cy = ((y + y_next) * cross).sum() / (6.0 * area)
    return float(cx), float(cy)


def parse_xml(xml_path):
    """Parse one MoNuSAC XML file into a list of Nucleus objects."""
    root = ET.parse(str(xml_path)).getroot()
    nuclei = []

    for annotation in root.iter("Annotation"):
        # The first <Attribute> inside this <Annotation> holds the cell type.
        names = [a.get("Name") for a in annotation.iter("Attribute")]
        cell_type = normalise_label(names[0] if names else None)

        for region in annotation.iter("Region"):
            verts = [(float(v.get("X")), float(v.get("Y")))
                     for v in region.iter("Vertex")]
            if len(verts) < 3:                # a polygon needs at least 3 points
                continue
            poly = np.array(verts, dtype=np.float64)
            nuclei.append(Nucleus(cell_type, poly, polygon_centroid(poly)))

    return nuclei