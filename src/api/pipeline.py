"""Reusable end-to-end PathoGraph-CV inference pipeline (MoNuSAC + PanNuke + BACH)."""

import base64
import json
import sqlite3
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from torchvision.models import resnet18

from src.detection.postprocess import maps_to_instances, predict_full_image
from src.explain.gradcam import compute_gradcam_batch
from src.models.tissue_mil import AttnMILTissueNet
from src.models.unet_resnet18 import ResNet18UNet
from src.preprocessing.constants import CLASSES
from src.preprocessing.dataset_utils import find_samples, load_image_rgb
from src.preprocessing.stain import match_stain_rgb
from src.spatial.tme_metrics import compute_spatial_metrics
from src.tissue.bach import BACH_CLASSES, extract_bach_grid_bags
from src.training.augment import MEAN, STD
from src.uncertainty.ood import (
    fit_mahalanobis_params,
    load_ensemble_models,
    mahalanobis_scores,
    predict_ensemble_with_features,
)

ENSEMBLE_SPECS = [
    ("checkpoints/resnet18_ce.pt", 1.8051),
    ("checkpoints/resnet18_ce_none_seed0.pt", 1.7183),
    ("checkpoints/resnet18_ce_none_seed1.pt", 1.7623),
]

BACH_SPECS = [
    ("checkpoints/bach_attnmil_seed42.pt", 0.7918),
    ("checkpoints/bach_attnmil_seed0.pt", 0.8010),
    ("checkpoints/bach_attnmil_seed1.pt", 1.0338),
]

PANNUKE_CKPT = ("checkpoints/pannuke_resnet18_5class.pt", 1.1957)
PANNUKE_CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]

CLASS_HEX = {
    "Epithelial": "#ef4444",
    "Lymphocyte": "#14b8a6",
    "Macrophage": "#f59e0b",
    "Neutrophil": "#3b82f6",
}


def extract_crops(img_rgb: np.ndarray, coords_xy: list[tuple[float, float]], crop_size: int = 128) -> np.ndarray:
    if not coords_xy:
        return np.zeros((0, crop_size, crop_size, 3), dtype=np.uint8)
    half = crop_size // 2
    h, w = img_rgb.shape[:2]
    fill = tuple(int(v) for v in img_rgb.reshape(-1, 3).mean(axis=0))
    padded = cv2.copyMakeBorder(img_rgb, half, half, half, half, cv2.BORDER_CONSTANT, value=fill)
    out = []
    for cx, cy in coords_xy:
        ix = min(max(int(round(cx)), 0), w - 1)
        iy = min(max(int(round(cy)), 0), h - 1)
        out.append(padded[iy:iy + crop_size, ix:ix + crop_size])
    return np.stack(out)


def _encode_png_b64(img_rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG encode failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


class PathoGraphPipeline:
    """Lazy-loaded inference engine + SQLite/disk cache for analyzed tissue images."""

    def __init__(self, cache_dir: str = "results/web_cache", db_path: str = "results/pathograph.db"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path)
        self._init_db()

        self._seg_model = None
        self._ensemble = None
        self._maha_means = None
        self._maha_prec = None
        self._bach_ensemble = None
        self._pannuke_model = None

    def _init_db(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as con:
            con.execute("""
                CREATE TABLE IF NOT EXISTS analyses (
                    job_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    total_cells INTEGER NOT NULL,
                    uncertain_cells INTEGER NOT NULL,
                    summary_json TEXT NOT NULL
                )
            """)

    def ensure_loaded(self):
        if self._seg_model is None:
            seg = ResNet18UNet(pretrained=False).to(self.device)
            seg.load_state_dict(torch.load("checkpoints/unet_resnet18_seg.pt", map_location=self.device, weights_only=True))
            seg.eval()
            self._seg_model = seg

        if self._ensemble is None:
            specs = [(p, t) for p, t in ENSEMBLE_SPECS if Path(p).exists()]
            self._ensemble = load_ensemble_models(specs, self.device)

        if self._maha_means is None:
            maha_cache = Path("checkpoints/mahalanobis_params.npz")
            if maha_cache.exists():
                d = np.load(maha_cache)
                self._maha_means, self._maha_prec = d["means"], d["prec"]
            elif Path("data/embeddings_resnet18_ce.npz").exists() and Path("data/nuclei.csv").exists():
                df = pd.read_csv("data/nuclei.csv").merge(pd.read_csv("data/splits.csv"), on="patient")
                tr_mask = (df["split"] == "train").to_numpy()
                tr_emb = np.load("data/embeddings_resnet18_ce.npz")["embeddings"].astype(np.float32)[tr_mask]
                tr_y = df["label"].to_numpy(dtype=np.int64)[tr_mask]
                self._maha_means, self._maha_prec = fit_mahalanobis_params(tr_emb, tr_y)
                np.savez(maha_cache, means=self._maha_means, prec=self._maha_prec)

        if self._bach_ensemble is None:
            loaded = []
            for path, temp in BACH_SPECS:
                if Path(path).exists():
                    m = AttnMILTissueNet(num_classes=4, pretrained=False).to(self.device)
                    m.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
                    m.eval()
                    loaded.append((m, temp))
            self._bach_ensemble = loaded

        if self._pannuke_model is None and Path(PANNUKE_CKPT[0]).exists():
            pm = resnet18(weights=None)
            pm.fc = torch.nn.Linear(pm.fc.in_features, len(PANNUKE_CLASSES))
            pm.load_state_dict(torch.load(PANNUKE_CKPT[0], map_location=self.device, weights_only=True))
            pm.to(self.device).eval()
            self._pannuke_model = (pm, PANNUKE_CKPT[1])

    def status(self) -> dict:
        bach_ready = any(Path(p).exists() for p, _ in BACH_SPECS)
        pan_ready = Path(PANNUKE_CKPT[0]).exists()
        return {
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "models": {
                "segmenter": Path("checkpoints/unet_resnet18_seg.pt").exists(),
                "cell_ensemble_count": len([(p, t) for p, t in ENSEMBLE_SPECS if Path(p).exists()]),
                "tissue_cancer_phase3": "ready" if bach_ready else "pending_phase3_download",
                "pannuke_neoplastic": "ready" if pan_ready else "not_loaded",
            },
        }

    def list_sample_images(self, limit: int = 12) -> list[dict]:
        out = []
        # Include held-out BACH test ROIs (1 per class + extra cancer) for Phase 3 demo
        bach_csv = Path("data/bach_splits.csv")
        if bach_csv.exists():
            bdf = pd.read_csv(bach_csv)
            bte = bdf[bdf["split"] == "test"]
            for cls in BACH_CLASSES:
                sub = bte[bte["label_name"] == cls].head(2)
                for _, r in sub.iterrows():
                    out.append({
                        "sample_id": f"bach:{r['filename']}",
                        "label": f"[BACH test · {cls}] {r['filename']}",
                        "dataset": "BACH",
                        "split": "test",
                        "path": str(r["image_path"]),
                    })

        root = Path("data/MoNuSAC_images_and_annotations")
        if root.exists():
            splits = pd.read_csv("data/splits.csv") if Path("data/splits.csv").exists() else None
            test_pats = set(splits[splits["split"] == "test"]["patient"]) if splits is not None else set()
            samples = find_samples(root)
            ordered = [s for s in samples if s.patient in test_pats] + [s for s in samples if s.patient not in test_pats]
            for s in ordered[:max(limit - len(out), 4)]:
                sp = "test" if s.patient in test_pats else "train/val"
                out.append({
                    "sample_id": f"monusac:{s.image_path.name}",
                    "label": f"[MoNuSAC {sp}] {s.image_path.name}",
                    "dataset": "MoNuSAC",
                    "split": sp,
                    "path": str(s.image_path),
                })
        return out

    @torch.no_grad()
    def _predict_pannuke_cells(self, crops_uint8: np.ndarray, batch_size: int = 128):
        if self._pannuke_model is None or len(crops_uint8) == 0:
            return None
        pm, temp = self._pannuke_model
        mean, std = MEAN.to(self.device), STD.to(self.device)
        probs_l = []
        for i in range(0, len(crops_uint8), batch_size):
            xb = torch.from_numpy(crops_uint8[i:i + batch_size]).to(self.device)
            x = (xb.permute(0, 3, 1, 2).float().div(255.0) - mean) / std
            with torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else torch.no_grad():
                logits = pm(x)
            probs_l.append(F.softmax(logits.float() / temp, dim=1).cpu().numpy())
        return np.concatenate(probs_l, axis=0)

    @torch.no_grad()
    def _predict_tissue_bach(self, img_rgb: np.ndarray) -> tuple[dict, np.ndarray | None]:
        if not self._bach_ensemble:
            return {
                "status": "pending_phase3",
                "message": "Tissue-level cancer classification & tumour heatmap activate once Phase 3 (BACH) weights are trained.",
                "tumour_probability": None,
                "predicted_tissue_class": None,
                "probs": None,
                "heatmap_url": None,
            }, None

        bag = extract_bach_grid_bags(img_rgb, tile_size=224)  # (12, 224, 224, 3)
        mean, std = MEAN.to(self.device), STD.to(self.device)
        xb = torch.from_numpy(bag).unsqueeze(0).to(self.device)  # (1, 12, 224, 224, 3)
        x = (xb.permute(0, 1, 4, 2, 3).float().div(255.0) - mean.unsqueeze(1)) / std.unsqueeze(1)

        bag_probs_l, tile_cancer_l, attn_l = [], [], []
        for model, temp in self._bach_ensemble:
            with torch.autocast("cuda", dtype=torch.float16) if self.device == "cuda" else torch.no_grad():
                logits, _, attn, tlog = model(x)
            bp = F.softmax(logits.float() / temp, dim=1).cpu().numpy()[0]
            tp = F.softmax(tlog.float()[0], dim=1).cpu().numpy()
            bag_probs_l.append(bp)
            tile_cancer_l.append(tp[:, 2] + tp[:, 3])
            attn_l.append(attn.float().cpu().numpy()[0])

        mean_probs = np.mean(bag_probs_l, axis=0)
        mean_attn = np.mean(attn_l, axis=0)
        mean_tcancer = np.mean(tile_cancer_l, axis=0)

        pred_i = int(mean_probs.argmax())
        tumour_prob = float(mean_probs[2] + mean_probs[3])

        # Build un-normalized spatial cancer heatmap in [0, 1] (Normal tissues remain cool/transparent)
        attn_rel = mean_attn / max(float(mean_attn.max()), 1e-6)
        grid = (mean_tcancer * (0.4 + 0.6 * attn_rel)).reshape(3, 4).astype(np.float32)
        # Gate smoothly by overall ROI tumour probability so normal/benign tiles don't glow false red
        grid = np.clip(grid * min(max(tumour_prob * 1.4, 0.15), 1.0), 0.0, 1.0)

        h, w = img_rgb.shape[:2]
        heat_up = cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC)
        heat_up = np.clip(heat_up, 0.0, 1.0)

        jet_bgr = cv2.applyColorMap((heat_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
        jet_rgb = cv2.cvtColor(jet_bgr, cv2.COLOR_BGR2RGB)
        alpha = np.where(heat_up > 0.18, np.clip((heat_up - 0.18) / 0.82 * 185.0, 0, 185), 0).astype(np.uint8)
        rgba = np.dstack([jet_rgb, alpha])

        return {
            "status": "ready",
            "message": "3-seed BACH Attention-MIL tissue staging (breast-trained research model).",
            "predicted_tissue_class": BACH_CLASSES[pred_i],
            "tumour_probability": round(tumour_prob, 4),
            "probs": {c: round(float(mean_probs[i]), 4) for i, c in enumerate(BACH_CLASSES)},
            "heatmap_url": None,  # filled with job_id below
        }, rgba

    def analyze_image(
        self,
        img_rgb: np.ndarray,
        filename: str,
        fg_thresh: float = 0.45,
        seed_thresh: float = 0.55,
        um_per_px: float | None = None,
        k_nbrs: int = 8,
        radius_px: float = 120.0,
        stain_match: bool = False,
        scale_factor: float = 1.0,
    ) -> dict:
        self.ensure_loaded()
        t0 = time.time()
        h, w = img_rgb.shape[:2]
        scale_factor = float(max(min(scale_factor, 2.5), 0.5))

        # 1. Optional scale & stain harmonisation for cell detection
        scaled_raw = img_rgb if abs(scale_factor - 1.0) < 1e-3 else cv2.resize(
            img_rgb, (int(round(w * scale_factor)), int(round(h * scale_factor))), interpolation=cv2.INTER_LINEAR
        )
        seg_input = match_stain_rgb(scaled_raw) if stain_match else scaled_raw

        fg_p, bnd_p, dist_p = predict_full_image(self._seg_model, seg_input, self.device, tile=256, stride=224)
        _, instances = maps_to_instances(fg_p, bnd_p, dist_p, fg_thresh=fg_thresh, seed_thresh=seed_thresh)

        # 2. Extract 128x128 crops at harmonized scale for MoNuSAC (stain-matched) & PanNuke (raw multi-stain)
        centers = [(inst["cx"], inst["cy"]) for inst in instances]
        crops_monusac = extract_crops(seg_input, centers)
        ens = predict_ensemble_with_features(self._ensemble, crops_monusac, device=self.device)
        if self._maha_means is not None and len(instances) > 0:
            maha = mahalanobis_scores(ens["embeddings"], self._maha_means, self._maha_prec)
        else:
            maha = np.zeros((len(instances),), dtype=np.float32)

        crops_pannuke = crops_monusac if not stain_match else extract_crops(scaled_raw, centers)
        pan_probs = self._predict_pannuke_cells(crops_pannuke)

        probs = ens["probs"]
        pred_idx = probs.argmax(axis=1) if len(instances) > 0 else np.zeros((0,), dtype=int)

        # Map coordinates back to original (w, h) image space
        inv_s = 1.0 / scale_factor
        coords = (
            np.array([[inst["cx"] * inv_s, inst["cy"] * inv_s] for inst in instances], dtype=np.float32)
            if instances else np.zeros((0, 2), dtype=np.float32)
        )

        # 3. Spatial graph edges (k-NN within radius_px in original image pixels)
        edges = []
        if len(instances) > 1:
            tree = cKDTree(coords)
            k_eff = min(k_nbrs + 1, len(instances))
            dists, nbrs = tree.query(coords, k=k_eff)
            seen = set()
            for i in range(len(instances)):
                for d, j in zip(dists[i], nbrs[i]):
                    if j == i or d > radius_px:
                        continue
                    a, b = min(i, int(j)), max(i, int(j))
                    if (a, b) not in seen:
                        seen.add((a, b))
                        edges.append([a, b, round(float(d), 1)])

        # 4. Assemble per-nucleus records
        nuclei = []
        uncertain_count = 0
        neoplastic_count = 0
        for i, inst in enumerate(instances):
            cls_i = int(pred_idx[i])
            conf = float(ens["confidence"][i])
            ent = float(ens["entropy"][i])
            dis = float(ens["disagreement"][i])
            md = float(maha[i])
            is_uncertain = bool(ent > 0.75 or conf < 0.65 or md > 500.0)
            if is_uncertain:
                uncertain_count += 1

            neo_prob = float(pan_probs[i, 0]) if pan_probs is not None else None
            pan_cls = PANNUKE_CLASSES[int(pan_probs[i].argmax())] if pan_probs is not None else None
            if neo_prob is not None and neo_prob >= 0.5:
                neoplastic_count += 1

            poly_orig = [[round(pt[0] * inv_s, 1), round(pt[1] * inv_s, 1)] for pt in inst["polygon"]]
            nuclei.append({
                "id": int(inst["id"]),
                "cx": round(float(coords[i, 0]), 2),
                "cy": round(float(coords[i, 1]), 2),
                "bbox": [round(inst["x_min"] * inv_s, 1), round(inst["y_min"] * inv_s, 1),
                         round(inst["x_max"] * inv_s, 1), round(inst["y_max"] * inv_s, 1)],
                "area": round(float(inst["area"]) * (inv_s ** 2), 1),
                "polygon": poly_orig,
                "cell_type": CLASSES[cls_i],
                "label": cls_i,
                "probs": {c: round(float(probs[i, ci]), 4) for ci, c in enumerate(CLASSES)},
                "confidence": round(conf, 4),
                "entropy": round(ent, 4),
                "disagreement": round(dis, 4),
                "mahalanobis": round(md, 2),
                "uncertain": is_uncertain,
                "neoplastic_prob": round(neo_prob, 4) if neo_prob is not None else None,
                "pannuke_type": pan_cls,
            })

        # 5. Spatial TME statistics
        spatial = compute_spatial_metrics(coords, pred_idx, h, w, k_nbrs=k_nbrs, radius_px=radius_px, um_per_px=um_per_px)

        # 6. Tissue-level cancer analysis + smooth tumour heatmap (Phase 3 BACH)
        tissue_res, heatmap_rgba = self._predict_tissue_bach(img_rgb)

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        job_id = uuid.uuid4().hex[:12]
        if heatmap_rgba is not None:
            tissue_res["heatmap_url"] = f"/api/analyses/{job_id}/heatmap"

        result = {
            "job_id": job_id,
            "filename": filename,
            "width": int(w),
            "height": int(h),
            "elapsed_ms": elapsed_ms,
            "preprocessing": {"stain_match": stain_match, "scale_factor": scale_factor},
            "disclaimer": "Research prototype only — not clinically validated or intended for diagnosis.",
            "image_url": f"/api/analyses/{job_id}/image",
            "nuclei": nuclei,
            "edges": edges,
            "spatial_metrics": spatial,
            "tissue_analysis": tissue_res,
            "summary": {
                "total_cells": len(nuclei),
                "uncertain_cells": uncertain_count,
                "neoplastic_cells": neoplastic_count if pan_probs is not None else None,
                "counts": spatial["counts"],
                "density_per_mp": round(spatial["density_per_mp"], 1),
                "lym_to_epi_ratio": round(spatial["lym_to_epi_ratio"], 3),
            },
        }

        # Persist image PNG + optional heatmap RGBA + result JSON + SQLite index
        job_dir = self.cache_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(job_dir / "image.png"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
        if heatmap_rgba is not None:
            cv2.imwrite(str(job_dir / "heatmap.png"), cv2.cvtColor(heatmap_rgba, cv2.COLOR_RGBA2BGRA))
        (job_dir / "result.json").write_text(json.dumps(result))

        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (job_id, filename, time.time(), w, h, len(nuclei), uncertain_count, json.dumps(result["summary"])),
            )
        return result

    def get_analysis(self, job_id: str) -> dict | None:
        p = self.cache_dir / job_id / "result.json"
        if not p.exists():
            return None
        return json.loads(p.read_text())

    def list_analyses(self, limit: int = 20) -> list[dict]:
        with sqlite3.connect(self.db_path) as con:
            rows = con.execute(
                "SELECT job_id, filename, created_at, width, height, total_cells, uncertain_cells, summary_json "
                "FROM analyses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "job_id": r[0],
                "filename": r[1],
                "created_at": r[2],
                "width": r[3],
                "height": r[4],
                "total_cells": r[5],
                "uncertain_cells": r[6],
                "summary": json.loads(r[7]),
            }
            for r in rows
        ]

    def get_nucleus_gradcam(self, job_id: str, nucleus_id: int) -> dict | None:
        self.ensure_loaded()
        res = self.get_analysis(job_id)
        img_path = self.cache_dir / job_id / "image.png"
        if res is None or not img_path.exists():
            return None

        match = next((n for n in res["nuclei"] if n["id"] == nucleus_id), None)
        if match is None:
            return None

        img_rgb = load_image_rgb(img_path)
        prep = res.get("preprocessing", {})
        sf = float(prep.get("scale_factor", 1.0))
        sm = bool(prep.get("stain_match", False))
        if abs(sf - 1.0) > 1e-3:
            img_rgb = cv2.resize(img_rgb, (int(round(img_rgb.shape[1] * sf)), int(round(img_rgb.shape[0] * sf))))
        if sm:
            img_rgb = match_stain_rgb(img_rgb)

        crop = extract_crops(img_rgb, [(match["cx"] * sf, match["cy"] * sf)], crop_size=128)
        primary_model = self._ensemble[0][0]
        cams, _ = compute_gradcam_batch(primary_model, crop, device=self.device, target_classes=[match["label"]])

        heat = cv2.applyColorMap((cams[0] * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(crop[0], 0.55, heat, 0.45, 0)

        return {
            "nucleus": match,
            "crop_b64": _encode_png_b64(crop[0]),
            "gradcam_b64": _encode_png_b64(overlay),
            "note": "Grad-CAM shows coarse 4x4 layer4 activation regions; use alongside calibrated confidence & OOD score.",
        }

    def to_geojson(self, job_id: str) -> dict | None:
        res = self.get_analysis(job_id)
        if res is None:
            return None
        features = []
        for n in res["nuclei"]:
            ring = [[float(pt[0]), float(pt[1])] for pt in n["polygon"]]
            if ring and ring[0] != ring[-1]:
                ring.append(ring[0])
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "id": n["id"],
                    "classification": {"name": n["cell_type"], "color": CLASS_HEX[n["cell_type"]]},
                    "confidence": n["confidence"],
                    "entropy": n["entropy"],
                    "mahalanobis": n["mahalanobis"],
                    "uncertain": n["uncertain"],
                    "neoplastic_prob": n.get("neoplastic_prob"),
                    "pannuke_type": n.get("pannuke_type"),
                    "area_px": n["area"],
                },
            })
        return {"type": "FeatureCollection", "features": features}
