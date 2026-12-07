import torch
import torch.nn.functional as F


def make_loss(kind, class_counts, device, weight_power=1.0, gamma=2.0):
    """Returns a function loss(logits, labels).

    kind: 'ce' (plain), 'weighted_ce' (inverse-frequency class weights), or 'focal'.
    weight_power: 1.0 = full inverse frequency; 0.5 = square root (gentler).
    """
    counts = torch.tensor(class_counts, dtype=torch.float32)
    w = ((counts.sum() / (len(counts) * counts)) ** weight_power).to(device)
    if kind == "weighted_ce":
        print(f"loss: weighted_ce | class weights {[round(x, 2) for x in w.tolist()]}")
    else:
        print(f"loss: {kind}")

    if kind == "ce":
        return F.cross_entropy
    if kind == "weighted_ce":
        return lambda logits, y: F.cross_entropy(logits.float(), y, weight=w)
    if kind == "focal":
        def focal(logits, y):
            ce = F.cross_entropy(logits.float(), y, reduction="none")   # per-example loss
            pt = torch.exp(-ce)                                         # probability given to the true class
            return ((1 - pt) ** gamma * ce).mean()                      # easy examples count less
        return focal
    raise ValueError(kind)