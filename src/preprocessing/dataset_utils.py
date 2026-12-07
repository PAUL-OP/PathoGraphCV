from dataclasses import dataclass
from pathlib import Path
import cv2

IMAGE_EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


@dataclass
class Sample:
    patient: str        # folder name = patient ID
    image_path: Path
    xml_path: Path


def find_samples(data_root):
    """Pair every XML file with the image that has the same name."""
    data_root = Path(data_root)
    samples = []
    for xml_path in sorted(data_root.rglob("*.xml")):
        for ext in IMAGE_EXTS:
            image_path = xml_path.with_suffix(ext)
            if image_path.exists():
                samples.append(Sample(xml_path.parent.name, image_path, xml_path))
                break
    return samples


def load_image_rgb(image_path):
    """Load an image as an RGB NumPy array of shape (H, W, 3).

    OpenCV loads images as BGR, but Matplotlib and PyTorch expect RGB,
    so we convert once, here.
    """
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)