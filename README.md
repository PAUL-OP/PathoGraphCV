# PathoGraph-CV

**Graph-Based Spatial Intelligence for Cancer Histopathology Analysis**

> [!WARNING]
> **Research & Educational Prototype Only:** Nothing in this repository is clinically validated or cleared for diagnostic use.

PathoGraph-CV is a modular histopathology analysis pipeline and interactive web platform built on PyTorch, FastAPI, and React. Starting from H&E tissue images, it performs automatic nucleus instance segmentation, 3-seed calibrated 4-class cell classification (`Epithelial`, `Lymphocyte`, `Macrophage`, `Neutrophil`), PanNuke 5-class neoplastic cell scoring, BACH breast tissue cancer staging (`Normal`, `Benign`, `InSitu`, `Invasive`) with ROI-gated tumour heatmaps, out-of-distribution (OOD) uncertainty flagging, spatial tumor-microenvironment (TME) analytics, per-cell Grad-CAM inspection, and QuPath-compatible GeoJSON/HTML report export.

---

## 1. Quick Start — Run the Web Dashboard

### Prerequisites
- Python **3.11** (CUDA GPU recommended; tested on NVIDIA GeForce RTX 2050 4 GB)
- **Node.js** & **npm** (tested with Node v24 / npm 11)

### 1. Python environment setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Core dependencies (install CUDA-enabled PyTorch matching your GPU first if needed)
pip install -r requirements.txt
pip install torch torchvision scikit-learn scipy fastapi uvicorn python-multipart
```

### 2. Build the React frontend
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```

### 3. Start the FastAPI server (serves both API & built UI)
```powershell
.\venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.

---

## 2. How to Use the Dashboard

1. **Analyze an Image:**
   - Click **`+ Upload Image`** in the top bar to upload any `.png`, `.jpg`, or `.tif`/`.tiff` H&E microscopy image, **or**
   - Select a held-out MoNuSAC or BACH image from the dropdown and click **`Run Sample`**.
   - *(Optional)* Enter `um/px` (microns per pixel, e.g. `0.25` for 40× or `0.42` for BACH) to compute physical cell density (`/mm²`) and apply scale+stain matching to MoNuSAC's detector.
2. **Explore Controls (Above the Image):**
   - **Viewer Layers:** Toggle translucent nucleus polygons, centroids, spatial neighbor graph (`k=8` within `120 px`), magenta uncertainty/OOD rings, and the **Tumour Heatmap** (Phase 3 BACH attention overlay).
   - **Confidence Filter:** Slide the threshold (`25%–95%`) and optionally toggle **Hide Below Threshold** to isolate high-confidence cells.
   - **Cell Composition:** View overall proportions and click any cell class (`Epithelial`, `Lymphocyte`, `Macrophage`, `Neutrophil`) to show/hide it on the viewer.
   - **Recent Analyses:** Re-open any previous run saved in local SQLite (`results/pathograph.db`).
3. **Interactive Tissue Viewer (Center):**
   - **Scroll** to zoom, **drag** to pan, **hover** over a nucleus for its predicted class, calibrated confidence, and PanNuke **Neoplastic Prob**, and **click** any nucleus to inspect it.
4. **Inspect & Export Results (Below the Image):**
   - **Cell Inspector:** Displays calibrated 4-class probabilities, PanNuke neoplastic probability, predictive entropy, 3-seed ensemble disagreement, Mahalanobis OOD distance, and the `128×128` crop + `Layer 4` **Grad-CAM** overlay.
   - **Tissue Cancer Staging (Phase 3):** Displays BACH 3-seed ensemble staging probabilities (`Normal`, `Benign`, `InSitu`, `Invasive`) and overall tumour probability.
   - **Spatial TME Statistics:** Total nuclei, uncertain count, cell density, Lymphocyte-to-Epithelial ratio, and median `Epi → Lym` nearest-neighbor distance.
   - **Neighborhood Composition (`k=8`):** $4\times 4$ spatial interaction heatmap showing the average neighbor composition surrounding each cell type.
   - **Export:** Download **GeoJSON** (opens directly in QuPath), a self-contained **HTML Report**, or **Raw JSON**.

---

## 3. Pipeline & Measured Benchmarks (MoNuSAC)

All splits are strictly **patient-level** (`32` train / `7` val / `7` test patients; `31,406` nuclei across `209` images).

| Component | Implementation | Key Measured Result (`test` split) |
| :--- | :--- | :--- |
| **Cell Classifier (3-seed)** | `ResNet18` (`128×128` crops, ImageNet init, plain CE, temp-scaled) | Single-seed mean Macro-F1 `0.834 ± 0.016`; **3-seed calibrated ensemble: `0.8492` Macro-F1, `0.9307` Acc, `0.0169` ECE** |
| **Morphology + Graph Study** | `NodeMLP` vs `NodeGCN` vs `NodeGATv2` (`512-d` CNN + `5-d` geometry) | **`NodeMLP` (no edges): `0.855 ± 0.001` Macro-F1** (Macrophage F1 `0.804 → 0.856`); graph edges on `128×128` crops did not beat `NodeMLP` or shuffled-edge control (`0.846`) |
| **Nucleus Segmenter** | `ResNet18-UNet` (`fg` + `2-px boundary` + `distance`) + seeded EDT watershed | `Mean Dice = 0.7737`, **`Mean PQ = 0.5755` (`SQ = 0.7918`)**, Detection `Recall = 0.8985` |
| **End-to-End (No GT Centroids)** | `UNet → Watershed → ResNet18` | `Macro Typed F1 = 0.5872` (precision affected by valid unannotated cells in MoNuSAC) |
| **Uncertainty & Selective Pred.** | Entropy, 3-seed disagreement, Mahalanobis OOD (`train`-fitted) | Error detection **Entropy AUROC `0.935`**; rejecting top `10%` uncertain boosts Macro-F1 `0.849 → 0.946` |
| **Spatial TME Error (GT vs E2E)** | Per-image density, class fractions, nearest-neighbor distances | Density `r = 0.982`, Lym frac `r = 0.929` (`MAE = 0.091`), Epi frac `r = 0.954` (`MAE = 0.089`) |
| **Tissue Cancer Staging (BACH)** | 3-seed `AttnMILTissueNet` (`3×4` `224×224` bags, `280/60/60` split) | Single-seed mean `Macro-F1 = 0.838 ± 0.028`, **3-seed ensemble: `0.8657` Macro-F1, `1.0000` Cancer AUROC (`60` test ROIs)** |
| **Neoplastic Cell Classifier (PanNuke)** | 5-class `ResNet18` (`fold1` train → `fold2` val → `fold3` `66,654` nuclei test) | **`Macro-F1 = 0.7756`**, `Acc = 0.8279`, **`Neoplastic F1 = 0.8848`**, **`Neoplastic AUROC = 0.9668`** |
| **BACH Cell-Graph + Fusion Ablation** | Stain+scale matched cell graphs + `ROIGATv2` vs `AttnMIL` late fusion (3 seeds) | `ROIGATv2`: `0.447` F1 vs shuffled-edge `0.476` F1; `fusion`: `0.821 ± 0.008` F1, `1.000` Cancer AUROC |

---

## 4. Reproducing the Pipeline Stages

Place the MoNuSAC dataset under `data/MoNuSAC_images_and_annotations/`, then run:

```powershell
# Stage 1–2: Explore data, build patient splits & extract 128x128 crops
.\venv\Scripts\python.exe stage1_explore.py
.\venv\Scripts\python.exe stage2_build_table.py
.\venv\Scripts\python.exe stage2_extract_crops.py

# Stage 3–4: Train ResNet18 baselines, summarize & audit (organs, 95% bootstrap CIs, calibration)
.\venv\Scripts\python.exe stage3_train_baseline.py --loss ce --sampler none --seed 42
.\venv\Scripts\python.exe stage4_summary.py
.\venv\Scripts\python.exe stage4_audit.py

# Phase 1: Extract embeddings & run controlled spatial graph ablation
.\venv\Scripts\python.exe stage5_extract_embeddings.py
.\venv\Scripts\python.exe stage5_graph_study.py

# Phase 2: Train ResNet18-UNet segmenter & evaluate end-to-end detect-and-classify
.\venv\Scripts\python.exe stage6_train_segmenter.py --epochs 12 --batch-size 8
.\venv\Scripts\python.exe stage6_eval_end_to_end.py

# Phase 4: Spatial TME error analysis, 3-seed uncertainty/OOD & Grad-CAM faithfulness
.\venv\Scripts\python.exe stage7_spatial_uncertainty_xai.py

# Phase 3: BACH tissue MIL, PanNuke neoplastic classifier & cell-graph fusion ablation
.\venv\Scripts\python.exe stage8_train_bach.py --epochs 12 --batch-size 4 --seeds 42 0 1
.\venv\Scripts\python.exe stage9_train_pannuke.py --epochs 4 --batch-size 64
.\venv\Scripts\python.exe stage8_bach_fusion.py
```

---

## 5. Project Structure

```text
PathoGraph-CV/
├── docs/PLAN.md                # Full expansion roadmap (Phases 0–5)
├── HANDOFF.md                  # Cross-session project context & status log
├── src/
│   ├── preprocessing/          # XML parser, nucleus table, patient split, TCGA organ map, RGB stain matcher
│   ├── tissue/                 # Phase 3 BACH loader, stratified splits & 3x4 224x224 tile bag builder
│   ├── models/                 # ResNet18, ResNet18-UNet, AttnMILTissueNet, NodeMLP/NodeGCN/NodeGATv2/ROIGATv2
│   ├── training/               # CropDataset (mmap), GPU augmentations, losses, AMP loop
│   ├── detection/              # Polygon mask rasterizer, sliding-window + find_objects EDT watershed
│   ├── graph/                  # Spatial k-NN / radius cell graph builder & controls
│   ├── spatial/                # TME metrics (density, Lym:Epi, NN distances, 4x4 matrix)
│   ├── uncertainty/            # 3-seed calibrated ensemble, Mahalanobis OOD, risk-coverage
│   ├── explain/                # Grad-CAM & perturbation faithfulness checks
│   ├── evaluation/             # Classification, bootstrap CI, calibration, PQ/typed-det metrics
│   └── api/                    # FastAPI inference service, SQLite history, BACH heatmap, GeoJSON & reports
├── frontend/                   # React + Vite interactive pathology dashboard
├── data/                       # (gitignored) MoNuSAC, BACH, PanNuke, cached .npy/.npz/.pt
├── checkpoints/                # (gitignored) Trained .pt weights & Mahalanobis params
└── results/                    # Metric JSONs, plots, confusion matrices
```
