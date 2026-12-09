"""Phase 3 controlled fusion study on BACH: Tissue AttnMIL vs Cell-Graph ROIGATv2 vs Late Fusion."""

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
from sklearn.metrics import f1_score, roc_auc_score

from src.api.pipeline import extract_crops
from src.detection.postprocess import maps_to_instances, predict_full_image
from src.graph.builder import _build_edges, compute_morph_features
from src.models.cnn_baseline import build_resnet18
from src.models.graph_models import ROIGATv2
from src.models.unet_resnet18 import ResNet18UNet
from src.preprocessing.stain import match_stain_rgb
from src.spatial.tme_metrics import compute_spatial_metrics
from src.training.augment import MEAN, STD


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def spatial_dict_to_vec(sp: dict) -> np.ndarray:
    """Convert spatial_metrics dict to a fixed 26-d feature vector (missing NN dists -> -1)."""
    nn_keys = ["epi_to_lym_median_px", "lym_to_epi_median_px", "lym_to_lym_median_px", "mac_to_epi_median_px"]
    vec = [
        np.log1p(sp["density_per_mp"]),
        sp["fractions"]["Epithelial"],
        sp["fractions"]["Lymphocyte"],
        sp["fractions"]["Macrophage"],
        sp["fractions"]["Neutrophil"],
        np.log1p(sp["lym_to_epi_ratio"]),
    ]
    for k in nn_keys:
        v = sp["nn_distances"][k]
        vec.append(np.log1p(v) if v is not None else -1.0)
    vec.extend(np.asarray(sp["neighborhood_matrix"], dtype=np.float32).flatten().tolist())
    return np.asarray(vec, dtype=np.float32)


@torch.no_grad()
def extract_or_load_bach_cell_graphs(
    cache_path: str = "data/bach_cell_graphs.pt",
    scale: float = 1.5,
    fg_thresh: float = 0.45,
    seed_thresh: float = 0.55,
):
    if Path(cache_path).exists():
        print(f"Loaded cached BACH cell graphs from {cache_path}")
        return torch.load(cache_path, weights_only=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv("data/bach_splits.csv")

    seg = ResNet18UNet(pretrained=False).to(device)
    seg.load_state_dict(torch.load("checkpoints/unet_resnet18_seg.pt", map_location=device, weights_only=True))
    seg.eval()

    cls_model = build_resnet18(pretrained=False).to(device)
    cls_model.load_state_dict(torch.load("checkpoints/resnet18_ce.pt", map_location=device, weights_only=True))
    cls_model.eval()

    mean, std = MEAN.to(device), STD.to(device)
    rng = np.random.default_rng(42)
    records = []
    t0 = time.time()

    for idx, row in df.iterrows():
        img = cv2.cvtColor(cv2.imread(row["image_path"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if scale != 1.0:
            nh, nw = int(round(img.shape[0] * scale)), int(round(img.shape[1] * scale))
            img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        img = match_stain_rgb(img)
        h, w = img.shape[:2]

        # Non-overlapping stride=256 keeps 400-ROI extraction fast on 4 GB VRAM
        fg_p, bnd_p, dist_p = predict_full_image(seg, img, device, tile=256, stride=256)
        _, instances = maps_to_instances(fg_p, bnd_p, dist_p, fg_thresh=fg_thresh, seed_thresh=seed_thresh)

        if instances:
            crops = extract_crops(img, [(it["cx"], it["cy"]) for it in instances], crop_size=128)
            feats_l, probs_l = [], []
            feats_buf = []
            hook = cls_model.avgpool.register_forward_hook(
                lambda _m, _in, out: feats_buf.append(out.flatten(1).float().cpu())
            )
            for bi in range(0, len(crops), 128):
                xb = torch.from_numpy(crops[bi:bi + 128]).to(device)
                x = (xb.permute(0, 3, 1, 2).float().div(255.0) - mean) / std
                with torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else torch.no_grad():
                    logits = cls_model(x)
                probs_l.append(F.softmax(logits.float(), dim=1).cpu().numpy())
            hook.remove()

            emb = torch.cat(feats_buf, dim=0).numpy().astype(np.float32)
            probs = np.concatenate(probs_l, axis=0)
            pred_lbl = probs.argmax(axis=1)
            morph = compute_morph_features(pd.DataFrame(instances))
            coords = np.array([[it["cx"], it["cy"]] for it in instances], dtype=np.float32)
            ei, ea = _build_edges(coords, mode="knn", k=8, radius=120.0 * scale, shuffle_edges=False, rng=rng)
            ei_shuf, ea_shuf = _build_edges(coords, mode="knn", k=8, radius=120.0 * scale, shuffle_edges=True, rng=rng)
            sp = compute_spatial_metrics(coords, pred_lbl, h, w, k_nbrs=8, radius_px=120.0 * scale)
        else:
            emb = np.zeros((0, 512), dtype=np.float32)
            morph = np.zeros((0, 5), dtype=np.float32)
            ei = np.zeros((2, 0), dtype=np.int64)
            ea = np.zeros((0, 3), dtype=np.float32)
            ei_shuf, ea_shuf = ei, ea
            sp = compute_spatial_metrics(np.zeros((0, 2)), np.zeros((0,), dtype=int), h, w)

        records.append({
            "roi_id": int(row["roi_id"]),
            "split": row["split"],
            "label": int(row["label"]),
            "emb": torch.from_numpy(emb),
            "morph": torch.from_numpy(morph),
            "edge_index": torch.from_numpy(ei),
            "edge_attr": torch.from_numpy(ea),
            "edge_index_shuf": torch.from_numpy(ei_shuf),
            "edge_attr_shuf": torch.from_numpy(ea_shuf),
            "tme_vec": torch.from_numpy(spatial_dict_to_vec(sp)),
        })
        if (idx + 1) % 25 == 0:
            print(f"  extracted {idx + 1}/{len(df)} ROIs ({time.time() - t0:.1f}s)", flush=True)

    torch.save(records, cache_path)
    print(f"Saved {cache_path} in {time.time() - t0:.1f}s")
    return records


def collate_roi_batch(recs, morph_mu, morph_sd, shuffled: bool = False):
    xs, eis, eas, bvecs = [], [], [], []
    offset = 0
    for bi, r in enumerate(recs):
        n = r["emb"].size(0)
        if n > 0:
            m_norm = (r["morph"] - morph_mu) / morph_sd
            xs.append(torch.cat([r["emb"], m_norm], dim=1))
            ei = r["edge_index_shuf"] if shuffled else r["edge_index"]
            ea = r["edge_attr_shuf"] if shuffled else r["edge_attr"]
            if ei.numel() > 0:
                eis.append(ei + offset)
                eas.append(ea)
            bvecs.append(torch.full((n,), bi, dtype=torch.long))
            offset += n
    x = torch.cat(xs, dim=0) if xs else torch.zeros((0, 517), dtype=torch.float32)
    ei = torch.cat(eis, dim=1) if eis else torch.zeros((2, 0), dtype=torch.long)
    ea = torch.cat(eas, dim=0) if eas else torch.zeros((0, 3), dtype=torch.float32)
    bv = torch.cat(bvecs, dim=0) if bvecs else torch.zeros((0,), dtype=torch.long)
    return x, ei, ea, bv, len(recs)


def score_bach(y_true: np.ndarray, probs: np.ndarray) -> dict:
    y_pred = probs.argmax(axis=1)
    y_bin = (y_true >= 2).astype(np.int64)
    p_canc = probs[:, 2] + probs[:, 3]
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
        "accuracy": float((y_true == y_pred).mean()),
        "cancer_binary_auroc": float(roc_auc_score(y_bin, p_canc)),
    }


def run_experiment(kind: str, records: list[dict], tissue_emb: np.ndarray, seed: int, device: str, epochs: int = 80):
    set_seed(seed)
    tr = [r for r in records if r["split"] == "train"]
    va = [r for r in records if r["split"] == "val"]
    te = [r for r in records if r["split"] == "test"]

    # Fit train-only scalers
    tr_morph = torch.cat([r["morph"] for r in tr if r["morph"].size(0) > 0], dim=0)
    m_mu = tr_morph.mean(dim=0, keepdim=True)
    m_sd = tr_morph.std(dim=0, keepdim=True).clamp(min=1e-6)

    tr_tme = torch.stack([r["tme_vec"] for r in tr])
    t_mu = tr_tme.mean(dim=0, keepdim=True)
    t_sd = tr_tme.std(dim=0, keepdim=True).clamp(min=1e-6)

    def _pack(sub, shuffled=False):
        gx, gei, gea, gbv, ng = collate_roi_batch(sub, m_mu, m_sd, shuffled=shuffled)
        tme = ((torch.stack([r["tme_vec"] for r in sub]) - t_mu) / t_sd).to(device)
        tis = torch.from_numpy(tissue_emb[[r["roi_id"] for r in sub]]).to(device)
        y = torch.tensor([r["label"] for r in sub], dtype=torch.long, device=device)
        return gx.to(device), gei.to(device), gea.to(device), gbv.to(device), ng, tme, tis, y

    shuf = kind == "gatv2_shuffled"
    tr_b = _pack(tr, shuffled=shuf)
    va_b = _pack(va, shuffled=shuf)
    te_b = _pack(te, shuffled=shuf)

    if kind == "tme_mlp":
        model = nn.Sequential(
            nn.Linear(26, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.3), nn.Linear(64, 4)
        ).to(device)
        fwd = lambda b: model(b[5])
    elif kind == "tissue_frozen_head":
        model = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(512, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 4)
        ).to(device)
        fwd = lambda b: model(b[6])
    elif kind in ("gatv2", "gatv2_shuffled"):
        model = ROIGATv2(in_dim=517, hidden_dim=128, heads=4, dropout=0.35).to(device)
        fwd = lambda b: model(b[0], b[1], b[2], b[3], b[4])[0]
    elif kind == "fusion":
        gat = ROIGATv2(in_dim=517, hidden_dim=128, heads=4, dropout=0.35).to(device)
        fuse_head = nn.Sequential(
            nn.Linear(512 + 128 + 26, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.35), nn.Linear(128, 4)
        ).to(device)
        model = nn.ModuleDict({"gat": gat, "head": fuse_head})
        fwd = lambda b: model["head"](torch.cat([b[6], model["gat"].encode(b[0], b[1], b[2], b[3], b[4]), b[5]], dim=1))
    else:
        raise ValueError(kind)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1, best_state = -1.0, None
    va_y_np = va_b[7].cpu().numpy()
    te_y_np = te_b[7].cpu().numpy()

    for _ in range(epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(fwd(tr_b), tr_b[7])
        loss.backward()
        opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vp = F.softmax(fwd(va_b), dim=1).cpu().numpy()
        vf1 = score_bach(va_y_np, vp)["macro_f1"]
        if vf1 > best_f1:
            best_f1 = vf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        tp = F.softmax(fwd(te_b), dim=1).cpu().numpy()
    return score_bach(te_y_np, tp)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scale", type=float, default=1.5)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    records = extract_or_load_bach_cell_graphs(scale=args.scale)
    tissue_emb = np.load("data/bach_tissue_embeddings.npz")["embeddings"].astype(np.float32)

    seeds = [42, 0, 1]
    kinds = ["tme_mlp", "gatv2", "gatv2_shuffled", "tissue_frozen_head", "fusion"]
    results = {}

    print(f"\n{'Strategy':<22} {'Test Macro-F1':>16} {'Test Acc':>12} {'Cancer AUROC':>16}")
    print("-" * 70)
    for k in kinds:
        rows = [run_experiment(k, records, tissue_emb, s, device) for s in seeds]
        f1s = [r["macro_f1"] for r in rows]
        accs = [r["accuracy"] for r in rows]
        aucs = [r["cancer_binary_auroc"] for r in rows]
        results[k] = {
            "macro_f1_mean": float(np.mean(f1s)), "macro_f1_std": float(np.std(f1s)),
            "accuracy_mean": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "cancer_auroc_mean": float(np.mean(aucs)), "cancer_auroc_std": float(np.std(aucs)),
        }
        print(f"{k:<22} {np.mean(f1s):.3f} +/- {np.std(f1s):.3f}   "
              f"{np.mean(accs):.3f}        {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")

    Path("results/phase3_bach_fusion.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results/phase3_bach_fusion.json")


if __name__ == "__main__":
    main()
