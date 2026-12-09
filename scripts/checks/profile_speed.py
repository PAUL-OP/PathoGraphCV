import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import time

import torch
from torch.utils.data import DataLoader

from src.models.cnn_baseline import build_resnet18
from src.training.augment import augment, normalize, to_float
from src.training.dataset import CropDataset

dl = DataLoader(CropDataset("train"), batch_size=64, shuffle=True, pin_memory=True)

t0 = time.time()
for i, (xb, yb) in enumerate(dl):
    if i == 39:
        break
per_batch = (time.time() - t0) / 40
print(f"1. data loading only: {per_batch * 1000:.0f} ms/batch -> ~{per_batch * len(dl):.0f} s/epoch")

xb, yb = next(iter(dl))
y = yb.cuda()
model = build_resnet18().cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
scaler = torch.amp.GradScaler("cuda")

def step(aug):
    x = to_float(xb, "cuda")
    x = normalize(augment(x) if aug else x)
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.float16):
        loss = torch.nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()

for aug in (False, True):
    for _ in range(3):
        step(aug)                          # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(20):
        step(aug)
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 20
    print(f"{2 if not aug else 3}. GPU step {'with' if aug else 'without'} augmentation: "
          f"{ms * 1000:.0f} ms -> ~{ms * len(dl):.0f} s/epoch")