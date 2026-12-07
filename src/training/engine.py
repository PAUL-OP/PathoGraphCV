import time

import torch
import torch.nn.functional as F

from .augment import augment, normalize, to_float


def train_one_epoch(model, loader, optimizer, scaler, device, loss_fn=F.cross_entropy):
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        x = normalize(augment(to_float(xb, device)))       # augmentation happens on the GPU
        y = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):  # mixed precision
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict(model, loader, device):
    """Returns class probabilities, true labels, and seconds spent in the model's forward pass."""
    model.eval()
    probs, labels, forward_seconds = [], [], 0.0
    for xb, yb in loader:
        x = normalize(to_float(xb, device))                # no augmentation at evaluation time
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        torch.cuda.synchronize()
        forward_seconds += time.time() - t0
        probs.append(F.softmax(logits.float(), dim=1).cpu())
        labels.append(yb)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy(), forward_seconds