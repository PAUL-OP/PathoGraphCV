import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import time

import torch
from torch.utils.data import DataLoader

from src.models.cnn_baseline import build_resnet18
from src.training.augment import normalize, to_float
from src.training.dataset import CropDataset

xb, yb = next(iter(DataLoader(CropDataset("train"), batch_size=64, shuffle=True)))
y = yb.cuda()
rand = torch.randn(64, 3, 128, 128, device="cuda")


def time_variant(label, make_x, pretrained):
    model = build_resnet18(pretrained=pretrained).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    def step():
        x = make_x()
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    for _ in range(3):
        step()                                    # warm-up
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(15):
        step()
    torch.cuda.synchronize()
    ms = (time.time() - t0) / 15 * 1000
    sample = make_x()
    print(f"{label:<52} {ms:5.0f} ms/step   (input contiguous: {sample.is_contiguous()})")


time_variant("A. random input, random weights (old test)", lambda: rand, False)
time_variant("B. real crops via to_float, random weights", lambda: normalize(to_float(xb, "cuda")), False)
time_variant("C. real crops + .contiguous(), random weights", lambda: normalize(to_float(xb, "cuda")).contiguous(), False)
time_variant("D. real crops + .contiguous(), pretrained weights", lambda: normalize(to_float(xb, "cuda")).contiguous(), True)