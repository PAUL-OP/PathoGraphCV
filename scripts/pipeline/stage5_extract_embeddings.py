"""Extract 512-d ResNet18 embeddings and logits for all nuclei in data/nuclei.csv."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.cnn_baseline import build_resnet18
from src.training.augment import normalize, to_float


class AllCropsDataset(Dataset):
    def __init__(self, crops_path="data/crops_128.npy", crop_size=128):
        self.crops = np.load(crops_path, mmap_mode="r")
        self.crop_size = crop_size

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, i):
        crop = np.array(self.crops[i])
        if self.crop_size < crop.shape[0]:
            off = (crop.shape[0] - self.crop_size) // 2
            crop = crop[off:off + self.crop_size, off:off + self.crop_size]
        return torch.from_numpy(crop)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/resnet18_ce.pt")
    p.add_argument("--crops", default="data/crops_128.npy")
    p.add_argument("--crop-size", type=int, default=128)
    p.add_argument("--out", default="data/embeddings_resnet18_ce.npz")
    p.add_argument("--batch-size", type=int, default=256)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_resnet18(pretrained=False).to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()

    # Hook penultimate 512-d features right before model.fc
    feats_buf = []
    hook = model.avgpool.register_forward_hook(
        lambda _m, _in, out: feats_buf.append(out.flatten(1).float().cpu())
    )

    dl = DataLoader(AllCropsDataset(args.crops, args.crop_size), batch_size=args.batch_size, shuffle=False)
    logits_list = []
    for xb in dl:
        x = normalize(to_float(xb, device))
        with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
            logits = model(x)
        logits_list.append(logits.float().cpu())

    hook.remove()
    embeddings = torch.cat(feats_buf).numpy().astype(np.float32)
    logits = torch.cat(logits_list).numpy().astype(np.float32)

    df = pd.read_csv("data/nuclei.csv")
    assert len(embeddings) == len(df), f"Mismatch: {len(embeddings)} vs {len(df)}"

    Path(args.out).parent.mkdir(exist_ok=True)
    np.savez(args.out, embeddings=embeddings, logits=logits)
    print(f"Saved {args.out}: embeddings={embeddings.shape}, logits={logits.shape}")


if __name__ == "__main__":
    main()
