"""Grad-CAM visual explanations and perturbation faithfulness checks for ResNet18."""

import numpy as np
import torch
import torch.nn.functional as F

from src.training.augment import MEAN, STD


def compute_gradcam_batch(model, crops_uint8: np.ndarray, device: str, target_classes=None):
    """Compute (N, H, W) normalized Grad-CAM heatmaps on model.layer4[-1]."""
    model.eval()
    mean = MEAN.to(device)
    std = STD.to(device)

    xb = torch.from_numpy(crops_uint8).to(device)
    x = (xb.permute(0, 3, 1, 2).float().div(255.0) - mean) / std

    acts_box = []
    hook = model.layer4[-1].register_forward_hook(lambda _m, _in, out: acts_box.append(out))

    with torch.enable_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1)
        if target_classes is None:
            cls_idx = probs.argmax(dim=1)
        else:
            cls_idx = torch.as_tensor(target_classes, device=device, dtype=torch.long)

        selected = logits.gather(1, cls_idx.unsqueeze(1)).sum()
        acts = acts_box[0]
        grads = torch.autograd.grad(selected, acts, retain_graph=False)[0]

    hook.remove()

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False).squeeze(1)

    cam_np = cam.detach().cpu().numpy()
    # Normalize each map cleanly to [0, 1]
    cmax = cam_np.reshape(len(cam_np), -1).max(axis=1)[:, None, None]
    cam_np = cam_np / np.maximum(cmax, 1e-8)
    return cam_np.astype(np.float32), probs.detach().cpu().numpy()


@torch.no_grad()
def perturbation_faithfulness_test(model, crops_uint8: np.ndarray, cams: np.ndarray,
                                   device: str, seed: int = 42) -> dict:
    """Measure confidence drop under top-25% Grad-CAM masking, random-25% masking,
    center (48x48) masking, and surround masking.
    """
    model.eval()
    mean = MEAN.to(device)
    std = STD.to(device)
    n, h, w, _ = crops_uint8.shape

    xb = torch.from_numpy(crops_uint8).to(device)
    x_orig = (xb.permute(0, 3, 1, 2).float().div(255.0) - mean) / std
    base_probs = F.softmax(model(x_orig), dim=1)
    pred_cls = base_probs.argmax(dim=1)
    base_conf = base_probs.gather(1, pred_cls.unsqueeze(1)).squeeze(1)

    def _conf_drop(keep_mask_np: np.ndarray) -> float:
        m = torch.from_numpy(keep_mask_np.astype(np.float32)).to(device).unsqueeze(1)
        # Replacing masked pixels with 0.0 in normalized space equals ImageNet mean color
        p = F.softmax(model(x_orig * m), dim=1)
        conf = p.gather(1, pred_cls.unsqueeze(1)).squeeze(1)
        return float((base_conf - conf).mean().item())

    # 1. Mask top 25% Grad-CAM pixels vs random 25% pixels
    top25_keep = np.ones((n, h, w), dtype=bool)
    rand25_keep = np.ones((n, h, w), dtype=bool)
    rng = np.random.default_rng(seed)
    for i in range(n):
        thr = np.percentile(cams[i], 75.0)
        top25_keep[i] = cams[i] < thr
        rand_idx = rng.choice(h * w, size=(h * w) // 4, replace=False)
        flat = np.ones(h * w, dtype=bool)
        flat[rand_idx] = False
        rand25_keep[i] = flat.reshape(h, w)

    # 2. Center 48x48 nucleus region vs outer surround
    center_keep = np.ones((n, h, w), dtype=bool)
    c0, c1 = (h - 48) // 2, (h + 48) // 2
    center_keep[:, c0:c1, c0:c1] = False
    surround_keep = ~center_keep

    # Fraction of Grad-CAM energy inside central 48x48 box (14.1% of image area)
    cam_center_energy = float(
        (cams[:, c0:c1, c0:c1].sum(axis=(1, 2)) / np.maximum(cams.sum(axis=(1, 2)), 1e-8)).mean()
    )

    return {
        "n_crops": int(n),
        "mean_base_confidence": float(base_conf.mean().item()),
        "drop_top25_gradcam": _conf_drop(top25_keep),
        "drop_rand25_baseline": _conf_drop(rand25_keep),
        "drop_mask_center_48x48": _conf_drop(center_keep),
        "drop_mask_surround": _conf_drop(surround_keep),
        "gradcam_center_48x48_energy_frac": cam_center_energy,
    }
