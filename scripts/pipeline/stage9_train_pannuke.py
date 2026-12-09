"""Train a 5-class PanNuke cell classifier (Neoplastic vs Inflammatory/Connective/Dead/Epithelial).

Uses PanNuke standard folds: fold1=train, fold2=val, fold3=test (0.25 um/px).
"""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from torchvision.models import ResNet18_Weights, resnet18

from src.evaluation.calibration import compute_ece, fit_temperature
from src.training.augment import MEAN, STD

PANNUKE_CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]


def fast_augment(x: torch.Tensor) -> torch.Tensor:
    """Fast batch-level flips/rotations + per-crop color jitter."""
    if random.random() < 0.5:
        x = x.flip(3)
    if random.random() < 0.5:
        x = x.flip(2)
    rot = random.randint(0, 3)
    if rot:
        x = torch.rot90(x, rot, dims=(2, 3))
    B, dev = x.size(0), x.device
    gain = 1 + (torch.rand(B, 3, 1, 1, device=dev) - 0.5) * 0.20
    bright = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.25
    return (x * gain * bright).clamp(0, 1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_or_load_pannuke_cache(
    images_npy: str = "data/pannuke_images_256.npy",
    table_csv: str = "data/pannuke_nuclei.csv",
):
    if Path(images_npy).exists() and Path(table_csv).exists():
        imgs = np.load(images_npy, mmap_mode="r")
        df = pd.read_csv(table_csv)
        print(f"Loaded PanNuke cache: {len(imgs)} patches, {len(df)} nuclei")
        return imgs, df

    all_imgs = []
    rows = []
    patch_idx = 0

    for fold_name, split_name in (("fold1", "train"), ("fold2", "val"), ("fold3", "test")):
        ds = load_from_disk(f"data/PanNuke/{fold_name}")
        for i in range(len(ds)):
            rec = ds[i]
            img = np.asarray(rec["image"], dtype=np.uint8)
            all_imgs.append(img)
            tissue = int(rec["tissue"])
            cats = rec["categories"]
            insts = rec["instances"]
            for mask_img, cat in zip(insts, cats):
                m = np.asarray(mask_img, dtype=bool)
                ys, xs = np.where(m)
                if len(ys) < 4:
                    continue
                rows.append({
                    "patch_idx": patch_idx,
                    "split": split_name,
                    "tissue": tissue,
                    "label": int(cat),
                    "cx": float(xs.mean()),
                    "cy": float(ys.mean()),
                })
            patch_idx += 1
        print(f"Indexed {fold_name} ({split_name}): cumulative {len(rows)} nuclei")

    imgs_arr = np.stack(all_imgs, axis=0)  # (7901, 256, 256, 3) uint8 (~1.55 GB)
    np.save(images_npy, imgs_arr)
    df = pd.DataFrame(rows)
    df.to_csv(table_csv, index=False)
    print(f"Saved {images_npy} ({imgs_arr.nbytes / 1e6:.0f} MB) and {table_csv} ({len(df)} rows)")
    return np.load(images_npy, mmap_mode="r"), df


def slice_crops_batch(imgs_all: np.ndarray, patch_means: np.ndarray, patch_ids: np.ndarray,
                      cxs: np.ndarray, cys: np.ndarray, crop_size: int = 128) -> np.ndarray:
    """Fast 128x128 crop extraction from 256x256 PanNuke patches using precomputed patch means."""
    half = crop_size // 2
    n = len(patch_ids)
    out = np.broadcast_to(patch_means[patch_ids][:, None, None, :], (n, crop_size, crop_size, 3)).copy()
    for k in range(n):
        img = imgs_all[patch_ids[k]]
        h, w = img.shape[:2]
        cx, cy = int(round(cxs[k])), int(round(cys[k]))
        x0, y0 = cx - half, cy - half
        x1, y1 = x0 + crop_size, y0 + crop_size
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x1, w), min(y1, h)
        if sx1 > sx0 and sy1 > sy0:
            dx0, dy0 = sx0 - x0, sy0 - y0
            out[k, dy0:dy0 + (sy1 - sy0), dx0:dx0 + (sx1 - sx0)] = img[sy0:sy1, sx0:sx1]
    return out


def build_pannuke_resnet18(pretrained: bool = True) -> nn.Module:
    m = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, len(PANNUKE_CLASSES))
    return m


@torch.no_grad()
def predict_split(model, imgs, patch_means, sub_df: pd.DataFrame, device: str, mean, std, batch_size: int = 128):
    model.eval()
    pids = sub_df["patch_idx"].to_numpy()
    cxs = sub_df["cx"].to_numpy()
    cys = sub_df["cy"].to_numpy()
    logits_l = []
    for i in range(0, len(sub_df), batch_size):
        crops = slice_crops_batch(imgs, patch_means, pids[i:i + batch_size], cxs[i:i + batch_size], cys[i:i + batch_size])
        xb = torch.from_numpy(crops).to(device)
        x = (xb.permute(0, 3, 1, 2).float().div(255.0) - mean) / std
        with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
            logits = model(x)
        logits_l.append(logits.float().cpu())
    return torch.cat(logits_l, dim=0), torch.from_numpy(sub_df["label"].to_numpy(dtype=np.int64).copy())


def score_pannuke(y_true: np.ndarray, probs: np.ndarray) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)
    y_neo = (y_true == 0).astype(np.int64)
    p_neo = probs[:, 0]
    return {
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(5)), average="macro", zero_division=0)),
        "macro_roc_auc": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=list(range(5)))),
        "neoplastic_auroc": float(roc_auc_score(y_neo, p_neo)),
        "neoplastic_f1": float(f1_score(y_neo, (p_neo >= 0.5).astype(np.int64), zero_division=0)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    imgs_all, df = build_or_load_pannuke_cache()
    # Load 1.55 GB array into RAM and precompute per-patch mean colors in <0.2s
    imgs_ram = np.array(imgs_all)
    patch_means = imgs_ram.mean(axis=(1, 2)).astype(np.uint8)

    tr_df = df[df["split"] == "train"].reset_index(drop=True)
    va_df = df[df["split"] == "val"].reset_index(drop=True)
    va_sub_df = va_df.sample(n=min(6000, len(va_df)), random_state=42).reset_index(drop=True)
    te_df = df[df["split"] == "test"].reset_index(drop=True)

    tr_pids = tr_df["patch_idx"].to_numpy()
    tr_cxs = tr_df["cx"].to_numpy()
    tr_cys = tr_df["cy"].to_numpy()
    tr_y = tr_df["label"].to_numpy(dtype=np.int64)

    model = build_pannuke_resnet18(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    mean, std = MEAN.to(device), STD.to(device)
    Path("checkpoints").mkdir(exist_ok=True)
    ckpt_path = Path("checkpoints/pannuke_resnet18_5class.pt")

    best_f1, best_epoch = -1.0, 0
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(len(tr_df))
        tot_loss = 0.0
        for i in range(0, len(perm), args.batch_size):
            idx = perm[i:i + args.batch_size]
            crops = slice_crops_batch(imgs_ram, patch_means, tr_pids[idx], tr_cxs[idx], tr_cys[idx])
            xb = torch.from_numpy(crops).to(device).permute(0, 3, 1, 2).float().div(255.0)
            x = (fast_augment(xb) - mean) / std
            yb = torch.from_numpy(tr_y[idx]).to(device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.enable_grad():
                loss = F.cross_entropy(model(x).float(), yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item() * len(yb)
        sched.step()

        va_logits, va_y_t = predict_split(model, imgs_ram, patch_means, va_sub_df, device, mean, std)
        va_m = score_pannuke(va_y_t.numpy(), F.softmax(va_logits, dim=1).numpy())
        mark = ""
        if va_m["macro_f1"] > best_f1:
            best_f1, best_epoch = va_m["macro_f1"], ep
            torch.save(model.state_dict(), ckpt_path)
            mark = "  <- best"
        print(f"ep {ep:2d} | loss {tot_loss / len(tr_df):.4f} | val Macro-F1 {va_m['macro_f1']:.3f} | "
              f"val Neo-AUROC {va_m['neoplastic_auroc']:.3f} | {time.time() - t0:.1f}s{mark}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    va_logits, va_y_t = predict_split(model, imgs_ram, patch_means, va_df, device, mean, std)
    te_logits, te_y_t = predict_split(model, imgs_ram, patch_means, te_df, device, mean, std)

    temp = fit_temperature(va_logits, va_y_t)
    te_probs_raw = F.softmax(te_logits, dim=1).numpy()
    te_probs_cal = F.softmax(te_logits / temp, dim=1).numpy()
    te_y_np = te_y_t.numpy()

    te_m = score_pannuke(te_y_np, te_probs_cal)
    te_m["temperature"] = temp
    te_m["ece_raw"] = compute_ece(te_y_np, te_probs_raw)
    te_m["ece_calibrated"] = compute_ece(te_y_np, te_probs_cal)
    te_m["best_epoch"] = best_epoch
    te_m["train_minutes"] = (time.time() - t_start) / 60.0

    print("\n=== PANNUKE TEST (FOLD 3, 66,654 NUCLEI) ===")
    print(f"Macro-F1: {te_m['macro_f1']:.4f} | Acc: {te_m['accuracy']:.4f} | Bal-Acc: {te_m['balanced_accuracy']:.4f} | "
          f"Neoplastic AUROC: {te_m['neoplastic_auroc']:.4f} | Neoplastic F1: {te_m['neoplastic_f1']:.4f} | "
          f"ECE: {te_m['ece_raw']:.4f} -> {te_m['ece_calibrated']:.4f} (T={temp:.3f})")

    Path("results/phase3_pannuke_neoplastic.json").write_text(json.dumps(te_m, indent=2))
    print(f"Saved {ckpt_path} and results/phase3_pannuke_neoplastic.json")


if __name__ == "__main__":
    main()
