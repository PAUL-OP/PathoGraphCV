"""Train ResNet18-UNet (fg + boundary + distance) on MoNuSAC polygon masks."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.detection.masks import rasterize_nuclei
from src.models.unet_resnet18 import ResNet18UNet
from src.preprocessing.dataset_utils import find_samples, load_image_rgb
from src.training.augment import MEAN, STD


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _tile_coords(length: int, tile: int, stride: int) -> list[int]:
    if length <= tile:
        return [0]
    coords = list(range(0, length - tile + 1, stride))
    if coords[-1] != length - tile:
        coords.append(length - tile)
    return coords


def build_or_load_tiles(cache_path="data/seg_tiles_256.npz", tile=256, stride=240, rebuild=False):
    if Path(cache_path).exists() and not rebuild:
        d = np.load(cache_path)
        print(f"Loaded cached tiles from {cache_path}: train={len(d['train_x'])}, val={len(d['val_x'])}")
        return {k: d[k] for k in d.files}

    splits_df = pd.read_csv("data/splits.csv")
    pat_to_split = dict(zip(splits_df["patient"], splits_df["split"]))
    samples = find_samples("data/MoNuSAC_images_and_annotations")

    buf = {"train": {"x": [], "y": []}, "val": {"x": [], "y": []}}
    for s in samples:
        sp = pat_to_split.get(s.patient)
        if sp not in ("train", "val"):
            continue
        img = load_image_rgb(s.image_path)
        h, w = img.shape[:2]
        _, fg, bnd, dist, ignore, _ = rasterize_nuclei(s.xml_path, h, w)

        # Pad smaller images up to at least tile x tile
        pad_h = max(tile - h, 0)
        pad_w = max(tile - w, 0)
        if pad_h > 0 or pad_w > 0:
            fill = tuple(int(v) for v in img.reshape(-1, 3).mean(axis=0))
            img = cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=fill)
            fg = np.pad(fg, ((0, pad_h), (0, pad_w)), constant_values=0)
            bnd = np.pad(bnd, ((0, pad_h), (0, pad_w)), constant_values=0)
            dist = np.pad(dist, ((0, pad_h), (0, pad_w)), constant_values=0)
            ignore = np.pad(ignore.astype(np.uint8), ((0, pad_h), (0, pad_w)), constant_values=1).astype(bool)
            h, w = img.shape[:2]

        # Pack 4 targets into uint8: [fg(0/1), bnd(0/1), dist(0..255), ignore(0/1)]
        target = np.stack([
            fg.astype(np.uint8),
            bnd.astype(np.uint8),
            np.round(dist * 255.0).clip(0, 255).astype(np.uint8),
            ignore.astype(np.uint8),
        ], axis=-1)

        for y0 in _tile_coords(h, tile, stride):
            for x0 in _tile_coords(w, tile, stride):
                t_y = target[y0:y0 + tile, x0:x0 + tile]
                # Keep tiles that aren't 100% ignored
                if t_y[..., 3].mean() > 0.95:
                    continue
                buf[sp]["x"].append(img[y0:y0 + tile, x0:x0 + tile])
                buf[sp]["y"].append(t_y)

    out = {
        "train_x": np.stack(buf["train"]["x"]),
        "train_y": np.stack(buf["train"]["y"]),
        "val_x": np.stack(buf["val"]["x"]),
        "val_y": np.stack(buf["val"]["y"]),
    }
    Path(cache_path).parent.mkdir(exist_ok=True)
    np.savez(cache_path, **out)
    print(f"Built & cached {cache_path}: train={len(out['train_x'])}, val={len(out['val_x'])}")
    return out


def gpu_augment_pair(x, y):
    """Synchronized GPU flips, 90-deg rotations, and image-only color jitter."""
    B, dev = x.size(0), x.device
    fh = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    x = torch.where(fh, x.flip(3), x)
    y = torch.where(fh, y.flip(3), y)

    fv = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    x = torch.where(fv, x.flip(2), x)
    y = torch.where(fv, y.flip(2), y)

    k = torch.randint(0, 4, (B,), device=dev)
    x_out, y_out = x.clone(), y.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            x_out[m] = torch.rot90(x[m], r, dims=(2, 3))
            y_out[m] = torch.rot90(y[m], r, dims=(2, 3))

    gain = 1 + (torch.rand(B, 3, 1, 1, device=dev) - 0.5) * 0.20
    bright = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.30
    x_out = (x_out * gain * bright).clamp(0, 1)
    return x_out, y_out


def masked_bce_dice(logits, target, valid):
    # Compute BCE in fp32 for autocast safety
    logits_f = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp(min=1.0)

    probs = torch.sigmoid(logits_f) * valid
    tgt = target * valid
    inter = (probs * tgt).sum()
    dice = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + tgt.sum() + 1.0)
    return 0.5 * bce + 0.5 * dice


def seg_loss(logits, y_packed):
    fg = y_packed[:, 0:1]
    bnd = y_packed[:, 1:2]
    dist = y_packed[:, 2:3] / 255.0
    valid = 1.0 - y_packed[:, 3:4]

    loss_fg = masked_bce_dice(logits[:, 0:1], fg, valid)
    loss_bnd = masked_bce_dice(logits[:, 1:2], bnd, valid)

    inside = valid * (fg > 0.5).float()
    dist_pred = torch.sigmoid(logits[:, 2:3].float())
    loss_dist = F.smooth_l1_loss(dist_pred * inside, dist * inside, reduction="sum") / inside.sum().clamp(min=1.0)
    return loss_fg + 0.8 * loss_bnd + 1.0 * loss_dist


@torch.no_grad()
def eval_val_dice(model, val_x, val_y, batch_size, device, mean, std):
    model.eval()
    inter, denom = 0.0, 0.0
    for i in range(0, len(val_x), batch_size):
        xb = val_x[i:i + batch_size]
        yb = val_y[i:i + batch_size]
        x = (xb.to(device).permute(0, 3, 1, 2).float().div(255.0) - mean) / std
        y = yb.to(device).permute(0, 3, 1, 2).float()
        with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
            out = model(x)
        pred = (torch.sigmoid(out[:, 0:1].float()) > 0.5)
        tgt = y[:, 0:1] > 0.5
        valid = y[:, 3:4] < 0.5
        p = pred & valid
        t = tgt & valid
        inter += (p & t).sum().item()
        denom += p.sum().item() + t.sum().item()
    return (2.0 * inter) / max(denom, 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--stride", type=int, default=240)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tiles = build_or_load_tiles(stride=args.stride, rebuild=args.rebuild)

    train_x = torch.from_numpy(tiles["train_x"])
    train_y = torch.from_numpy(tiles["train_y"])
    val_x = torch.from_numpy(tiles["val_x"])
    val_y = torch.from_numpy(tiles["val_y"])

    model = ResNet18UNet(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    mean = MEAN.to(device)
    std = STD.to(device)
    Path("checkpoints").mkdir(exist_ok=True)
    ckpt_path = Path("checkpoints/unet_resnet18_seg.pt")

    best_dice, best_epoch = -1.0, 0
    t_start = time.time()
    n_train = len(train_x)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        perm = torch.randperm(n_train)
        for i in range(0, n_train, args.batch_size):
            idx = perm[i:i + args.batch_size]
            xb, yb = train_x[idx], train_y[idx]
            x = xb.to(device).permute(0, 3, 1, 2).float().div(255.0)
            y = yb.to(device).permute(0, 3, 1, 2).float()
            x, y = gpu_augment_pair(x, y)
            x = (x - mean) / std

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.enable_grad():
                loss = seg_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            total_loss += loss.item() * x.size(0)
        sched.step()

        vd = eval_val_dice(model, val_x, val_y, args.batch_size, device, mean, std)
        mark = ""
        if vd > best_dice:
            best_dice, best_epoch = vd, ep
            torch.save(model.state_dict(), ckpt_path)
            mark = "  <- best"
        print(f"epoch {ep:2d} | loss {total_loss / n_train:.4f} | val Dice {vd:.4f} | {time.time() - t0:.1f}s{mark}")

    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min | Best val Dice={best_dice:.4f} (epoch {best_epoch})")
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
