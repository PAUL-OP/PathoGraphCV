import time
import torch
import torchvision

print("torch", torch.__version__, "| torchvision", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("PyTorch can't see the GPU. Paste the output of: pip list | findstr torch")

print("GPU:", torch.cuda.get_device_name(0))

# One fake training step with ResNet18 on 64 random 128x128 images,
# to confirm the GPU works and to see how much memory and time it needs.
model = torchvision.models.resnet18(weights=None, num_classes=4).cuda()
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
scaler = torch.amp.GradScaler("cuda")
x = torch.randn(64, 3, 128, 128, device="cuda")
y = torch.randint(0, 4, (64,), device="cuda")

torch.cuda.reset_peak_memory_stats()
for step in range(12):
    if step == 2:                      # skip the first steps (GPU warm-up)
        torch.cuda.synchronize(); t0 = time.time()
    opt.zero_grad()
    with torch.autocast("cuda", dtype=torch.float16):   # mixed precision
        loss = torch.nn.functional.cross_entropy(model(x), y)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
torch.cuda.synchronize()

per_step = (time.time() - t0) / 10
print(f"batch of 64: {per_step * 1000:.0f} ms/step, peak GPU memory {torch.cuda.max_memory_allocated() / 1e6:.0f} MB")
print(f"=> one epoch of ~21,900 training crops would take about {21916 / 64 * per_step:.0f} s")