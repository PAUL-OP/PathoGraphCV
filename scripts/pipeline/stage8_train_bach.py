"""Train Attention-MIL ResNet18 tissue cancer classifier on BACH (3x4 tile bags)."""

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
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from src.evaluation.calibration import compute_ece, fit_temperature
from src.models.tissue_mil import AttnMILTissueNet
from src.tissue.bach import BACH_CLASSES, build_or_load_bach_bags
from src.training.augment import MEAN, STD


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gpu_augment_bags(x: torch.Tensor) -> torch.Tensor:
    """Fast batch-level flips, 90-deg rotations, and per-tile stain/brightness jitter."""
    B, K, C, H, W = x.shape
    flat = x.view(B * K, C, H, W)
    n, dev = flat.size(0), flat.device

    if random.random() < 0.5:
        flat = flat.flip(3)
    if random.random() < 0.5:
        flat = flat.flip(2)
    rot = random.randint(0, 3)
    if rot:
        flat = torch.rot90(flat, rot, dims=(2, 3))

    gain = 1 + (torch.rand(n, 3, 1, 1, device=dev) - 0.5) * 0.20
    bright = 1 + (torch.rand(n, 1, 1, 1, device=dev) - 0.5) * 0.25
    out = (flat * gain * bright).clamp(0, 1)
    return out.view(B, K, C, H, W)


@torch.no_grad()
def predict_bags(model, bags_u8: np.ndarray, device: str, mean, std, batch_size: int = 4):
    model.eval()
    logits_l, embs_l, attn_l, tlog_l = [], [], [], []
    for i in range(0, len(bags_u8), batch_size):
        xb = torch.from_numpy(bags_u8[i:i + batch_size]).to(device)
        x = (xb.permute(0, 1, 4, 2, 3).float().div(255.0) - mean.unsqueeze(1)) / std.unsqueeze(1)
        with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
            logits, emb, attn, tlog = model(x)
        logits_l.append(logits.float().cpu())
        embs_l.append(emb.float().cpu())
        attn_l.append(attn.float().cpu())
        tlog_l.append(tlog.float().cpu())
    return (
        torch.cat(logits_l, dim=0),
        torch.cat(embs_l, dim=0),
        torch.cat(attn_l, dim=0),
        torch.cat(tlog_l, dim=0),
    )


def compute_bach_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = probs.argmax(axis=1)

    # Binary cancer (InSitu + Invasive) vs Non-cancer (Normal + Benign)
    y_bin = (y_true >= 2).astype(np.int64)
    p_cancer = probs[:, 2] + probs[:, 3]
    pred_bin = (p_cancer >= 0.5).astype(np.int64)

    return {
        "accuracy": float((y_pred == y_true).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "macro_roc_auc": float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro", labels=[0, 1, 2, 3])),
        "cancer_binary_auroc": float(roc_auc_score(y_bin, p_cancer)),
        "cancer_binary_f1": float(f1_score(y_bin, pred_bin, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist(),
    }


def train_one_seed(seed: int, bags: np.ndarray, df, epochs: int, batch_size: int, lr: float, device: str):
    set_seed(seed)
    tr_idx = df.index[df["split"] == "train"].to_numpy()
    va_idx = df.index[df["split"] == "val"].to_numpy()
    te_idx = df.index[df["split"] == "test"].to_numpy()

    y_all = df["label"].to_numpy(dtype=np.int64)
    tr_bags, tr_y = bags[tr_idx], y_all[tr_idx]
    va_bags, va_y = bags[va_idx], y_all[va_idx]
    te_bags, te_y = bags[te_idx], y_all[te_idx]

    model = AttnMILTissueNet(num_classes=4, pretrained=True, dropout=0.35).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    mean = MEAN.to(device)
    std = STD.to(device)
    ckpt_path = Path("checkpoints") / f"bach_attnmil_seed{seed}.pt"

    best_f1, best_epoch = -1.0, 0
    t_start = time.time()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(len(tr_bags))
        tot_loss = 0.0
        for i in range(0, len(perm), batch_size):
            b_idx = perm[i:i + batch_size]
            xb = torch.from_numpy(tr_bags[b_idx]).to(device)
            yb = torch.from_numpy(tr_y[b_idx]).to(device)

            x = xb.permute(0, 1, 4, 2, 3).float().div(255.0)
            x = gpu_augment_bags(x)
            x = (x - mean.unsqueeze(1)) / std.unsqueeze(1)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.enable_grad():
                logits, _, _, _ = model(x)
                loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.05)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item() * len(yb)
        sched.step()

        va_logits, _, _, _ = predict_bags(model, va_bags, device, mean, std, batch_size=4)
        va_m = compute_bach_metrics(va_y, F.softmax(va_logits, dim=1).numpy())
        mark = ""
        if va_m["macro_f1"] > best_f1:
            best_f1, best_epoch = va_m["macro_f1"], ep
            torch.save(model.state_dict(), ckpt_path)
            mark = "  <- best"
        print(f"[seed {seed}] ep {ep:2d} | loss {tot_loss / len(tr_bags):.4f} | "
              f"val F1 {va_m['macro_f1']:.3f} | val cancer AUC {va_m['cancer_binary_auroc']:.3f} | "
              f"{time.time() - t0:.1f}s{mark}")

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    va_logits, _, _, _ = predict_bags(model, va_bags, device, mean, std, batch_size=4)
    te_logits, _, te_attn, te_tlog = predict_bags(model, te_bags, device, mean, std, batch_size=4)

    temp = fit_temperature(va_logits, torch.from_numpy(va_y))
    te_probs_raw = F.softmax(te_logits, dim=1).numpy()
    te_probs_cal = F.softmax(te_logits / temp, dim=1).numpy()
    te_m = compute_bach_metrics(te_y, te_probs_cal)
    te_m["ece_raw"] = compute_ece(te_y, te_probs_raw)
    te_m["ece_calibrated"] = compute_ece(te_y, te_probs_cal)
    te_m["temperature"] = temp
    te_m["best_epoch"] = best_epoch
    te_m["train_seconds"] = time.time() - t_start

    return model, te_m, te_probs_cal, te_attn.numpy(), te_tlog.numpy(), te_idx


def save_heatmap_examples(df, te_idx, te_probs, te_attn, te_tlog, out_path="results/stage8_bach_heatmaps.png"):
    # Pick 1 sample per class from test split
    chosen = []
    for cls_i in range(4):
        rel = np.where(df.iloc[te_idx]["label"].to_numpy() == cls_i)[0]
        if len(rel) > 0:
            chosen.append(int(rel[0]))

    fig, axes = plt.subplots(len(chosen), 2, figsize=(10, 3.6 * len(chosen)))
    for r, rel_i in enumerate(chosen):
        row = df.iloc[te_idx[rel_i]]
        img = cv2.cvtColor(cv2.imread(row["image_path"]), cv2.COLOR_BGR2RGB)
        img_small = cv2.resize(img, (512, 384))

        # Combine attention weight & per-tile cancer probability (InSitu + Invasive)
        t_probs = torch.softmax(torch.from_numpy(te_tlog[rel_i]), dim=1).numpy()
        t_cancer = t_probs[:, 2] + t_probs[:, 3]
        grid = (t_cancer * (te_attn[rel_i] / max(te_attn[rel_i].max(), 1e-6))).reshape(3, 4)
        heat_up = cv2.resize(grid.astype(np.float32), (512, 384), interpolation=cv2.INTER_CUBIC)
        heat_up = np.clip(heat_up / max(heat_up.max(), 1e-6), 0, 1)
        cm = cv2.cvtColor(cv2.applyColorMap((heat_up * 255).astype(np.uint8), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_small, 0.58, cm, 0.42, 0)

        p_cls = BACH_CLASSES[int(te_probs[rel_i].argmax())]
        p_canc = te_probs[rel_i, 2] + te_probs[rel_i, 3]
        axes[r, 0].imshow(img_small); axes[r, 0].set_title(f"{row['filename']} | GT: {row['label_name']}"); axes[r, 0].axis("off")
        axes[r, 1].imshow(overlay); axes[r, 1].set_title(f"Pred: {p_cls} | P(Cancer)={p_canc:.2f}"); axes[r, 1].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()
    print(f"Saved {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 0, 1])
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    data = build_or_load_bach_bags()
    df, bags = data["df"], data["bags"]
    mean, std = MEAN.to(device), STD.to(device)

    per_seed = {}
    ens_probs = []
    best_single_f1, best_seed = -1.0, args.seeds[0]
    first_vis = None

    for s in args.seeds:
        model, te_m, te_probs, te_attn, te_tlog, te_idx = train_one_seed(
            s, bags, df, args.epochs, args.batch_size, args.lr, device
        )
        per_seed[str(s)] = te_m
        ens_probs.append(te_probs)
        print(f"-> Test [seed {s}]: Macro-F1={te_m['macro_f1']:.4f} | Acc={te_m['accuracy']:.4f} | "
              f"Cancer-AUROC={te_m['cancer_binary_auroc']:.4f} | ECE={te_m['ece_calibrated']:.4f}\n")
        if te_m["macro_f1"] > best_single_f1:
            best_single_f1 = te_m["macro_f1"]
            best_seed = s
            first_vis = (te_idx, te_probs, te_attn, te_tlog)

    # Export all 400 ROI embeddings from the best seed for Phase 3 cell-graph fusion
    best_model = AttnMILTissueNet(num_classes=4, pretrained=False).to(device)
    best_model.load_state_dict(torch.load(f"checkpoints/bach_attnmil_seed{best_seed}.pt", map_location=device, weights_only=True))
    all_logits, all_embs, all_attn, all_tlog = predict_bags(best_model, bags, device, mean, std, batch_size=4)
    np.savez(
        "data/bach_tissue_embeddings.npz",
        embeddings=all_embs.numpy(),
        logits=all_logits.numpy(),
        attn=all_attn.numpy(),
        tile_logits=all_tlog.numpy(),
        best_seed=np.array([best_seed]),
    )

    te_y = df[df["split"] == "test"]["label"].to_numpy(dtype=np.int64)
    ens_mean_probs = np.mean(ens_probs, axis=0)
    ens_m = compute_bach_metrics(te_y, ens_mean_probs)
    ens_m["ece"] = compute_ece(te_y, ens_mean_probs)

    f1s = [v["macro_f1"] for v in per_seed.values()]
    aucs = [v["cancer_binary_auroc"] for v in per_seed.values()]
    print("=== BACH TISSUE SUMMARY (TEST SPLIT, 60 ROIs) ===")
    print(f"Single-seed Macro-F1: {np.mean(f1s):.4f} +/- {np.std(f1s):.4f} | Cancer AUROC: {np.mean(aucs):.4f} +/- {np.std(aucs):.4f}")
    print(f"3-Seed Ensemble     : Macro-F1={ens_m['macro_f1']:.4f} | Acc={ens_m['accuracy']:.4f} | "
          f"Cancer AUROC={ens_m['cancer_binary_auroc']:.4f} | ECE={ens_m['ece']:.4f}")

    summary = {
        "note": "BACH Photos/ lacks patient IDs; 280/60/60 split is image-stratified.",
        "seeds": args.seeds,
        "best_single_seed": best_seed,
        "per_seed_test": per_seed,
        "mean_std_test": {
            "macro_f1_mean": float(np.mean(f1s)),
            "macro_f1_std": float(np.std(f1s)),
            "cancer_binary_auroc_mean": float(np.mean(aucs)),
            "cancer_binary_auroc_std": float(np.std(aucs)),
        },
        "ensemble_test": ens_m,
    }
    Path("results/phase3_bach_tissue.json").write_text(json.dumps(summary, indent=2))
    save_heatmap_examples(df, *first_vis)


if __name__ == "__main__":
    main()
