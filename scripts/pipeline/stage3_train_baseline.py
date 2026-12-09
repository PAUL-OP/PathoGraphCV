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

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.evaluation.metrics import compute_metrics, print_report
from src.models.cnn_baseline import build_resnet18
from src.preprocessing.constants import CLASSES
from src.training.dataset import CropDataset
from src.training.engine import predict, train_one_epoch
from src.training.losses import make_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_confusion_png(cm, path, title):
    cm = np.array(cm)
    pct = 100 * cm / cm.sum(axis=1, keepdims=True)         # each row sums to 100%
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(4)); ax.set_xticklabels(CLASSES, rotation=30)
    ax.set_yticks(range(4)); ax.set_yticklabels(CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n({pct[i, j]:.0f}%)", ha="center", va="center",
                    color="white" if pct[i, j] > 50 else "black", fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default=None)
    p.add_argument("--loss", default="ce", choices=["ce", "weighted_ce", "focal"])
    p.add_argument("--sampler", default="none", choices=["none", "weighted"])
    p.add_argument("--weight-power", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.name is None:
        args.name = f"resnet18_{args.loss}_{args.sampler}_seed{args.seed}"

    set_seed(args.seed)
    device = "cuda"
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)

    train_ds = CropDataset("train")
    counts = np.bincount(train_ds.labels, minlength=4)
    if args.sampler == "weighted":
        sample_w = 1.0 / counts[train_ds.labels]            # rarer class -> larger weight
        sampler = WeightedRandomSampler(torch.as_tensor(sample_w, dtype=torch.double),
                                        num_samples=len(train_ds), replacement=True)
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, pin_memory=True)
    else:
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_dl = DataLoader(CropDataset("val"), batch_size=128)
    test_dl = DataLoader(CropDataset("test"), batch_size=128)
    loss_fn = make_loss(args.loss, counts.tolist(), device, args.weight_power, args.gamma)

    model = build_resnet18().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")

    ckpt_path = Path("checkpoints") / f"{args.name}.pt"
    best_f1, best_epoch, best_val, history = -1.0, 0, None, []

    train_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        loss = train_one_epoch(model, train_dl, optimizer, scaler, device, loss_fn)
        scheduler.step()
        probs, labels, _ = predict(model, val_dl, device)
        m = compute_metrics(labels, probs)
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": m["macro_f1"],
                        "val_balanced_accuracy": m["balanced_accuracy"], "val_macro_roc_auc": m["macro_roc_auc"]})
        marker = ""
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, best_val = m["macro_f1"], epoch, m
            torch.save(model.state_dict(), ckpt_path)
            marker = "  <- best so far"
        print(f"epoch {epoch:2d} | loss {loss:.4f} | val macro-F1 {m['macro_f1']:.3f} | "
              f"val bal-acc {m['balanced_accuracy']:.3f} | val AUC {m['macro_roc_auc']:.3f} | "
              f"{time.time() - t0:.0f}s{marker}")
    train_seconds = time.time() - train_start

    # ---- final evaluation: best checkpoint, test set, used once ----
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    probs, labels, fwd = predict(model, test_dl, device)
    test = compute_metrics(labels, probs)
    ms_per_crop = 1000 * fwd / len(labels)

    print_report(best_val, f"VALIDATION (best epoch = {best_epoch})")
    print_report(test, "TEST")
    print(f"\ntraining time (incl. per-epoch validation): {train_seconds / 60:.1f} min")
    print(f"inference time (model forward only, batch 128, fp16): {ms_per_crop:.3f} ms per crop")

    save_confusion_png(test["confusion_matrix"], f"results/{args.name}_confusion.png",
                       f"{args.name} - test set")
    with open(f"results/{args.name}.json", "w") as f:
        json.dump({"config": vars(args), "best_epoch": best_epoch, "val": best_val, "test": test,
                   "train_seconds": train_seconds, "inference_ms_per_crop": ms_per_crop,
                   "history": history}, f, indent=2)
    print(f"Saved results/{args.name}.json and results/{args.name}_confusion.png")


if __name__ == "__main__":
    main()