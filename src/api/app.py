"""FastAPI server for PathoGraph-CV interactive pathology dashboard."""

import html
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.pipeline import PathoGraphPipeline
from src.preprocessing.constants import CLASSES
from src.preprocessing.dataset_utils import load_image_rgb

app = FastAPI(title="PathoGraph-CV API", version="0.6.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = PathoGraphPipeline()


@app.get("/api/health")
def health():
    return pipeline.status()


@app.get("/api/samples")
def samples():
    return {"samples": pipeline.list_sample_images(limit=12)}


@app.get("/api/analyses")
def list_analyses():
    return {"analyses": pipeline.list_analyses()}


@app.get("/api/analyses/{job_id}")
def get_analysis(job_id: str):
    res = pipeline.get_analysis(job_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return res


@app.get("/api/analyses/{job_id}/image")
def get_analysis_image(job_id: str):
    img_path = pipeline.cache_dir / job_id / "image.png"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(img_path, media_type="image/png")


@app.get("/api/analyses/{job_id}/heatmap")
def get_analysis_heatmap(job_id: str):
    hm_path = pipeline.cache_dir / job_id / "heatmap.png"
    if not hm_path.exists():
        raise HTTPException(status_code=404, detail="Heatmap not found")
    return FileResponse(hm_path, media_type="image/png")


@app.get("/api/analyses/{job_id}/nucleus/{nucleus_id}/gradcam")
def get_nucleus_gradcam(job_id: str, nucleus_id: int):
    res = pipeline.get_nucleus_gradcam(job_id, nucleus_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Nucleus or analysis not found")
    return res


@app.get("/api/analyses/{job_id}/geojson")
def export_geojson(job_id: str):
    gj = pipeline.to_geojson(job_id)
    if gj is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    return JSONResponse(
        content=gj,
        headers={"Content-Disposition": f'attachment; filename="pathograph_{job_id}.geojson"'},
    )


@app.get("/api/analyses/{job_id}/report")
def export_html_report(job_id: str):
    res = pipeline.get_analysis(job_id)
    if res is None:
        raise HTTPException(status_code=404, detail="Analysis not found")

    sp = res["spatial_metrics"]
    nn = sp["nn_distances"]
    ta = res["tissue_analysis"]
    rows_cls = "".join(
        f"<tr><td>{c}</td><td>{sp['counts'][c]}</td><td>{100 * sp['fractions'][c]:.1f}%</td>"
        f"<td>{sp['class_density_per_mp'][c]:.1f}</td></tr>"
        for c in CLASSES
    )
    nbr_rows = "".join(
        f"<tr><th>{CLASSES[i]}</th>"
        + "".join(f"<td>{100 * val:.1f}%</td>" for val in sp["neighborhood_matrix"][i])
        + "</tr>"
        for i in range(len(CLASSES))
    )
    nn_html = "".join(
        f"<li><b>{k}:</b> {f'{v:.1f} px' if v is not None else 'N/A'}</li>"
        for k, v in nn.items()
    )
    neo = res["summary"].get("neoplastic_cells")
    neo_line = f"<li><b>PanNuke Neoplastic Cells (P &ge; 0.5):</b> {neo}</li>" if neo is not None else ""
    tissue_line = (
        f"<li><b>Tissue Staging (BACH AttnMIL):</b> {html.escape(str(ta['predicted_tissue_class']))} "
        f"(Cancer Prob: {100 * ta['tumour_probability']:.1f}%)</li>"
        if ta.get("status") == "ready"
        else f"<li><b>Tissue Staging:</b> {html.escape(ta['message'])}</li>"
    )

    body = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>PathoGraph-CV Report - {html.escape(res['filename'])}</title>
<style>
body {{ font-family: system-ui, sans-serif; max-width: 860px; margin: 2rem auto; color: #1e293b; line-height: 1.5; }}
.warn {{ background: #fef3c7; border-left: 4px solid #d97706; padding: 10px 14px; margin-bottom: 18px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 20px; }}
th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; }}
th {{ background: #f1f5f9; }}
</style></head><body>
<h1>PathoGraph-CV Analysis Report</h1>
<div class="warn"><b>Disclaimer:</b> {html.escape(res['disclaimer'])}</div>
<p><b>Image:</b> {html.escape(res['filename'])} ({res['width']} &times; {res['height']} px) &nbsp;|&nbsp;
<b>Job ID:</b> {res['job_id']} &nbsp;|&nbsp; <b>Inference:</b> {res['elapsed_ms']} ms</p>
<h2>Summary</h2>
<ul>
  <li><b>Detected Nuclei:</b> {res['summary']['total_cells']} (Uncertain/OOD: {res['summary']['uncertain_cells']})</li>
  {neo_line}
  {tissue_line}
  <li><b>Cell Density:</b> {res['summary']['density_per_mp']} cells / MP</li>
  <li><b>Lymphocyte-to-Epithelial Ratio:</b> {res['summary']['lym_to_epi_ratio']}</li>
</ul>
<h2>Cell Composition (MoNuSAC 4-Class)</h2>
<table><tr><th>Class</th><th>Count</th><th>Fraction</th><th>Density (/MP)</th></tr>{rows_cls}</table>
<h2>Nearest-Neighbor Distances (Median)</h2>
<ul>{nn_html}</ul>
<h2>Spatial Neighborhood Composition (k=8 within 120 px)</h2>
<table><tr><th>Center \\ Neighbor</th>{''.join(f'<th>{c}</th>' for c in CLASSES)}</tr>{nbr_rows}</table>
</body></html>"""
    return HTMLResponse(
        content=body,
        headers={"Content-Disposition": f'attachment; filename="pathograph_report_{job_id}.html"'},
    )


@app.post("/api/analyze")
async def analyze(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    fg_thresh: float = Form(default=0.45),
    seed_thresh: float = Form(default=0.55),
    um_per_px: float | None = Form(default=None),
    stain_match: bool = Form(default=False),
    scale_factor: float = Form(default=1.0),
):
    if file is not None:
        raw = await file.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="Unsupported or unreadable image file")
        img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        name = file.filename or "uploaded_image.png"
    elif sample_id:
        samples_list = pipeline.list_sample_images(limit=50)
        match = next((s for s in samples_list if s["sample_id"] == sample_id or Path(s["path"]).name == sample_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_id}")
        img_rgb = load_image_rgb(match["path"])
        name = Path(match["path"]).name
        # Auto-harmonize BACH samples (0.42 um/px pale H&E) if caller left defaults
        if match["dataset"] == "BACH":
            stain_match = True
            scale_factor = 1.5
            if um_per_px is None:
                um_per_px = 0.42
    else:
        raise HTTPException(status_code=400, detail="Provide either an uploaded file or sample_id")

    return pipeline.analyze_image(
        img_rgb,
        filename=name,
        fg_thresh=fg_thresh,
        seed_thresh=seed_thresh,
        um_per_px=um_per_px,
        stain_match=stain_match,
        scale_factor=scale_factor,
    )


frontend_dist = Path("frontend/dist")
if frontend_dist.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")
