import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
from collections import Counter
from pathlib import Path
import pandas as pd

from src.preprocessing.dataset_utils import find_samples, load_image_rgb
from src.preprocessing.xml_parser import parse_xml
from src.preprocessing.visualize import show_side_by_side


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/MoNuSAC_images_and_annotations")
    p.add_argument("--index", type=int, default=0, help="which sample to visualize")
    args = p.parse_args()

    samples = find_samples(args.root)
    if not samples:
        raise SystemExit(f"No image/XML pairs found under {args.root}")

    patients = {s.patient for s in samples}
    print(f"Found {len(samples)} image/XML pairs from {len(patients)} patients\n")

    # ---- one sample: load, parse, visualize ----
    s = samples[args.index]
    image = load_image_rgb(s.image_path)
    nuclei = parse_xml(s.xml_path)
    print(f"Sample [{args.index}]: {s.image_path.name}  (patient {s.patient})")
    print(f"Image shape (H, W, C): {image.shape}")
    print(f"Nuclei in this image: {len(nuclei)}")
    print("Per-type counts (this image):", dict(Counter(n.cell_type for n in nuclei)))
    if nuclei:
        print("First nucleus:", nuclei[0].cell_type,
              "| vertices:", len(nuclei[0].polygon),
              "| centroid:", tuple(round(c, 1) for c in nuclei[0].centroid))

    Path("results").mkdir(exist_ok=True)
    show_side_by_side(image, nuclei, title=s.image_path.name,
                      save_path=f"results/stage1_sample_{args.index}.png")

    # ---- whole dataset: count nuclei per cell type ----
    total = Counter()
    for smp in samples:
        total.update(n.cell_type for n in parse_xml(smp.xml_path))

    df = (pd.DataFrame(total.items(), columns=["cell_type", "count"])
            .sort_values("count", ascending=False).reset_index(drop=True))
    df["percent"] = (100 * df["count"] / df["count"].sum()).round(1)
    print("\nNuclei per cell type (whole dataset):")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()