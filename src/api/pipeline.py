"""Reusable end-to-end PathoGraph-CV inference pipeline for Phase 5 API."""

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
from scipy.spatial import cKDTree

from src.detection.postprocess import maps_to_instances, predict_full_image
from src.explain.gradcam import compute_gradcam_batch
from src.models.unet_resnet18 import ResNet18UNet
from src.preprocessing.constants import CLASSES
from src.preprocessing.dataset_utils import find_samples, load_image_rgb
from src.spatial.tme_metrics import compute_spatial_metrics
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
        self._tissue_model = None  # Reserved for Phase 3 (BACH tumour classifier)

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

    def status(self) -> dict:
        return {
            "device": self.device,
            "gpu_name": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "models": {
                "segmenter": Path("checkpoints/unet_resnet18_seg.pt").exists(),
                "cell_ensemble_count": len([(p, t) for p, t in ENSEMBLE_SPECS if Path(p).exists()]),
                "tissue_cancer_phase3": "ready" if self._tissue_model is not None else "pending_phase3_download",
            },
        }

    def list_sample_images(self, limit: int = 8) -> list[dict]:
        root = Path("data/MoNuSAC_images_and_annotations")
        if not root.exists():
            return []
        splits = pd.read_csv("data/splits.csv") if Path("data/splits.csv").exists() else None
        test_pats = set(splits[splits["split"] == "test"]["patient"]) if splits is not None else set()
        samples = find_samples(root)
        # Prefer held-out test split samples first for honest demoing
        ordered = [s for s in samples if s.patient in test_pats] + [s for s in samples if s.patient not in test_pats]
        out = []
        for idx, s in enumerate(ordered[:limit]):
            out.append({
                "sample_id": s.image_path.name,
                "patient": s.patient,
                "split": "test" if s.patient in test_pats else "train/val",
                "path": str(s.image_path),
            })
        return out

    def analyze_image(
        self,
        img_rgb: np.ndarray,
        filename: str,
        fg_thresh: float = 0.45,
        seed_thresh: float = 0.55,
        um_per_px: float | None = None,
        k_nbrs: int = 8,
        radius_px: float = 120.0,
    ) -> dict:
        self.ensure_loaded()
        t0 = time.time()
        h, w = img_rgb.shape[:2]

        # 1. Segment & extract instances
        fg_p, bnd_p, dist_p = predict_full_image(self._seg_model, img_rgb, self.device)
        _, instances = maps_to_instances(fg_p, bnd_p, dist_p, fg_thresh=fg_thresh, seed_thresh=seed_thresh)

        # 2. Classify with 3-seed calibrated ensemble + Mahalanobis OOD
        crops = extract_crops(img_rgb, [(inst["cx"], inst["cy"]) for inst in instances])
        ens = predict_ensemble_with_features(self._ensemble, crops, device=self.device)
        if self._maha_means is not None and len(instances) > 0:
            maha = mahalanobis_scores(ens["embeddings"], self._maha_means, self._maha_prec)
        else:
            maha = np.zeros((len(instances),), dtype=np.float32)

        probs = ens["probs"]
        pred_idx = probs.argmax(axis=1) if len(instances) > 0 else np.zeros((0,), dtype=int)

        # 3. Build spatial graph edges (k-NN capped by radius_px)
        coords = np.array([[inst["cx"], inst["cy"]] for inst in instances], dtype=np.float32) if instances else np.zeros((0, 2))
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
        for i, inst in enumerate(instances):
            cls_i = int(pred_idx[i])
            conf = float(ens["confidence"][i])
            ent = float(ens["entropy"][i])
            dis = float(ens["disagreement"][i])
            md = float(maha[i])
            is_uncertain = bool(ent > 0.75 or conf < 0.65 or md > 500.0)
            if is_uncertain:
                uncertain_count += 1
            nuclei.append({
                "id": int(inst["id"]),
                "cx": round(float(inst["cx"]), 2),
                "cy": round(float(inst["cy"]), 2),
                "bbox": [inst["x_min"], inst["y_min"], inst["x_max"], inst["y_max"]],
                "area": float(inst["area"]),
                "polygon": inst["polygon"],
                "cell_type": CLASSES[cls_i],
                "label": cls_i,
                "probs": {c: round(float(probs[i, ci]), 4) for ci, c in enumerate(CLASSES)},
                "confidence": round(conf, 4),
                "entropy": round(ent, 4),
                "disagreement": round(dis, 4),
                "mahalanobis": round(md, 2),
                "uncertain": is_uncertain,
            })

        # 5. Spatial TME statistics
        spatial = compute_spatial_metrics(coords, pred_idx, h, w, k_nbrs=k_nbrs, radius_px=radius_px, um_per_px=um_per_px)

        elapsed_ms = round((time.time() - t0) * 1000, 1)
        job_id = uuid.uuid4().hex[:12]

        result = {
            "job_id": job_id,
            "filename": filename,
            "width": int(w),
            "height": int(h),
            "elapsed_ms": elapsed_ms,
            "disclaimer": "Research prototype only — not clinically validated or intended for diagnosis.",
            "image_url": f"/api/analyses/{job_id}/image",
            "nuclei": nuclei,
            "edges": edges,
            "spatial_metrics": spatial,
            "tissue_analysis": {
                "status": "pending_phase3",
                "message": "Tissue-level cancer classification & tumour heatmap activate once Phase 3 (BACH) weights are trained.",
                "tumour_probability": None,
                "predicted_tissue_class": None,
                "heatmap_url": None,
            },
            "summary": {
                "total_cells": len(nuclei),
                "uncertain_cells": uncertain_count,
                "counts": spatial["counts"],
                "density_per_mp": round(spatial["density_per_mp"], 1),
                "lym_to_epi_ratio": round(spatial["lym_to_epi_ratio"], 3),
            },
        }

        # Persist image PNG + result JSON + SQLite index
        job_dir = self.cache_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(job_dir / "image.png"), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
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
        crop = extract_crops(img_rgb, [(match["cx"], match["cy"])], crop_size=128)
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
                    "area_px": n["area"],
                },
            })
        return {"type": "FeatureCollection", "features": features}
