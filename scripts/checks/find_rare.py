import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from collections import Counter
from src.preprocessing.dataset_utils import find_samples
from src.preprocessing.xml_parser import parse_xml

ROOT = r"data\MoNuSAC_images_and_annotations\MoNuSAC_images_and_annotations"

samples = find_samples(ROOT)
rows = []
for i, s in enumerate(samples):
    counts = Counter(n.cell_type for n in parse_xml(s.xml_path))
    rows.append((i, counts))

for target in ("Macrophage", "Neutrophil"):
    top = sorted(rows, key=lambda r: r[1][target], reverse=True)[:3]
    print(target, "-> (index, count):", [(i, c[target]) for i, c in top])