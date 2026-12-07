import torch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)   # ImageNet statistics, which
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)    # ResNet's pretrained weights expect


def to_float(batch_uint8, device):
    """(B,128,128,3) uint8 -> (B,3,128,128) float in [0,1], on the GPU."""
    return batch_uint8.to(device).permute(0, 3, 1, 2).contiguous().float().div(255.0)


def augment(x):
    """Random flips, 90-degree rotations and colour shifts, one set per image."""
    B, dev = x.shape[0], x.device

    flip_h = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    x = torch.where(flip_h, x.flip(3), x)
    flip_v = (torch.rand(B, device=dev) < 0.5)[:, None, None, None]
    x = torch.where(flip_v, x.flip(2), x)

    k = torch.randint(0, 4, (B,), device=dev)           # rotate by 0, 90, 180 or 270 degrees
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    x = out

    gain = 1 + (torch.rand(B, 3, 1, 1, device=dev) - 0.5) * 0.20    # each colour channel +-10%
    bright = 1 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.30  # overall brightness +-15%
    return (x * gain * bright).clamp(0, 1)


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)