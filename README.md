# PathoGraph-CV

**Graph-Based Spatial Intelligence for Cancer Histopathology Analysis**

> [!WARNING]
> **Research & Educational Prototype Only:** Nothing in this repository is clinically validated or cleared for diagnostic use.

PathoGraph-CV is an end-to-end histopathology analysis pipeline and interactive web platform built on **PyTorch**, **FastAPI**, and **React**. Given any H&E microscopy image, it runs:
- **Automatic nucleus instance segmentation** (`ResNet18-UNet` + seeded EDT watershed)
- **3-seed calibrated 4-class cell classification** (`Epithelial`, `Lymphocyte`, `Macrophage`, `Neutrophil` trained on **MoNuSAC**)
- **5-class neoplastic cell scoring** (`Neoplastic`, `Inflammatory`, `Connective`, `Dead`, `Epithelial` trained on **PanNuke**)
- **Breast tissue cancer staging & tumour heatmaps** (`Normal`, `Benign`, `InSitu`, `Invasive` trained on **BACH** via `AttnMILTissueNet`)
- **Uncertainty & OOD detection** (predictive entropy, 3-seed disagreement, Mahalanobis distance) + per-cell **Grad-CAM**
- **Spatial tumour-microenvironment (TME) analytics** (`k=8` neighbor graph, density, `Lym:Epi` ratio, `Epi → Lym` nearest-neighbor distance, `4×4` interaction matrix) + **QuPath GeoJSON / HTML / JSON** export

---

## 1. Quick Start — Run the Web Dashboard

### Prerequisites
- **Python 3.11+** (CUDA GPU strongly recommended; tested on NVIDIA GeForce RTX 2050 4 GB with `torch 2.15.0+cu132`)
- **Node.js & npm** (tested with Node v24 / npm 11)

### Step 1: Clone & create Python virtual environment
```powershell
git clone https://github.com/PAUL-OP/PathoGraphCV.git
cd PathoGraphCV

python -m venv venv
.\venv\Scripts\Activate.ps1
```
*(Linux/macOS: `source venv/bin/activate`)*

> [!TIP]
> If you have an NVIDIA GPU, install CUDA-enabled `torch` and `torchvision` from [pytorch.org](https://pytorch.org/get-started/locally/) **before** installing `requirements.txt` so pip does not overwrite them with CPU wheels.

```powershell
pip install -r requirements.txt
```

### Step 2: Build the React frontend
```powershell
npm --prefix frontend install
npm --prefix frontend run build
```
*(For live frontend development with hot-reload, run `npm --prefix frontend run dev` alongside the FastAPI server.)*

### Step 3: Ensure model checkpoints exist
`checkpoints/` and `data/` are excluded from Git because of file size. Before starting the dashboard, either **place your trained checkpoints** in `checkpoints/` or train them using the Stage scripts in Section 4:
- Required for nucleus detection & 4-class cell ensemble:
  - `checkpoints/unet_resnet18_seg.pt`
  - `checkpoints/resnet18_ce.pt`, `checkpoints/resnet18_ce_none_seed0.pt`, `checkpoints/resnet18_ce_none_seed1.pt`
  - `checkpoints/mahalanobis_params.npz`
- Optional Phase 3 add-ons (dashboard degrades gracefully if absent):
  - `checkpoints/bach_attnmil_seed42.pt`, `bach_attnmil_seed0.pt`, `bach_attnmil_seed1.pt` (BACH tissue staging + tumour heatmap)
  - `checkpoints/pannuke_resnet18_5class.pt` (PanNuke neoplastic cell probability)

### Step 4: Launch the FastAPI + React dashboard
```powershell
.\venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in your browser.
*(If port `8000` is already in use, change `--port 8000` to `--port 8001` and open `http://127.0.0.1:8001`.)*

---

## 2. How to Use the Dashboard

1. **Run an Analysis:**
   - Click **`+ Upload Image`** to upload any `.png`, `.jpg`, or `.tif`/`.tiff` H&E microscopy image, **or**
   - Pick a held-out **MoNuSAC** or **BACH** test image from the dropdown and click **`Run Sample`**.
   - *(Optional)* Set **`um/px`** (`0.25` for 40× MoNuSAC, `0.42` for BACH) to compute physical cell density (`/mm²`); otherwise density is reported per megapixel (`/MP`).
   - *(Optional)* Toggle **`Stain+Scale Match`** in the top bar when running non-TCGA / pale H&E images (such as BACH) so MoNuSAC's segmenter scales and matches stain color to its training domain.
2. **Viewer Layers & Confidence Filter (Above the Image):**
   - Toggle translucent **Nucleus Polygons**, **Centroids**, **Spatial Graph (`k=8`)**, **Uncertain Rings (Magenta)**, and **Tumour Heatmap** (Phase 3 BACH Attention-MIL overlay).
   - Slide the **Confidence Filter (`25%–95%`)** and toggle **Hide Below Threshold** to isolate high-confidence detections.
   - Click any cell class in **Cell Composition** to filter that class on/off in the viewer.
3. **Interactive Canvas Viewer:**
   - **Scroll** to zoom, **drag** to pan, **hover** over any nucleus for its MoNuSAC class, calibrated confidence, and PanNuke **Neoplastic Prob**, and **click** any nucleus to open it in the inspector.
4. **Inspect & Export Results (Below the Image):**
   - **Tissue Cancer Staging (BACH):** Shows `Normal`, `Benign`, `InSitu`, and `Invasive` probabilities plus `P(Cancer)` (breast-trained research model).
   - **Cell Inspector:** Shows calibrated 4-class probabilities, PanNuke neoplastic score, predictive entropy, 3-seed disagreement, Mahalanobis OOD distance, and the `128×128` crop alongside its `Layer 4` **Grad-CAM** heatmap.
   - **Spatial TME Statistics & Neighborhood Composition (`k=8`):** Total nuclei, uncertain/neoplastic counts, cell density, `Lymphocyte : Epithelial` ratio, median `Epi → Lym` distance, and the `4×4` neighborhood interaction matrix.
   - **Export:** Download **GeoJSON (QuPath)**, a standalone **HTML Report**, or **Raw JSON**.

---

## 3. Measured Benchmarks & Honest Findings

All evaluations use strict **patient-level** splits (`32/7/7` patients on MoNuSAC; `31,406` nuclei across `209` images), **stratified ROI splits** (`280/60/60` on BACH), or **official PanNuke folds** (`fold1` train → `fold2` val → `fold3` test).

| Component | Implementation | Key Measured Result (`test` split) |
| :--- | :--- | :--- |
| **Cell Classifier (Single-Seed)** | `ResNet18` (`128×128` crops, ImageNet init, plain CE, temp-scaled) | Macro-F1 `0.834 ± 0.016`, Bal-Acc `0.897 ± 0.011`, AUC `0.989`; ECE `0.040–0.045 → 0.010–0.016` |
| **Cell Classifier (3-Seed Ensemble)** | Seeds `42, 0, 1` temperature-scaled | **Macro-F1 `0.8492`**, **Acc `0.9307`**, ECE `0.0169` |
| **Morphology vs. Spatial Graph** | `NodeMLP` vs. `NodeGCN` vs. `NodeGATv2` (`512-d` CNN + `5-d` geometry) | **`NodeMLP` (no edges): `0.855 ± 0.001`** (Macrophage F1 `0.804 → 0.856`); `NodeGATv2` `0.843` vs. shuffled-edge `0.846` |
| **Nucleus Segmenter** | `ResNet18-UNet` (`fg` + `2-px boundary` + `dist`) + seeded EDT watershed | **Mean Dice `0.7737`**, Mean IoU `0.6497`, **Mean PQ `0.5755`** (`SQ 0.7918`), Detection Recall `0.8985` |
| **End-to-End (No GT Centroids)** | `UNet → Watershed → ResNet18` | **Macro Typed F1 `0.5872`** (`P = 0.6385` affected by valid unannotated nuclei in MoNuSAC) |
| **Uncertainty & Selective Prediction** | Entropy, 3-seed disagreement, Mahalanobis OOD (`train`-fitted) | Misclassification **Entropy AUROC `0.935`**; dropping top `10%` / `20%` uncertain boosts **Macro-F1 `0.849 → 0.946 / 0.986`** |
| **Spatial TME Error (GT vs. E2E)** | Per-image density, fractions & NN distances | Density **`r = 0.982`**, Lym frac `r = 0.929` (`MAE 0.091`), Epi frac `r = 0.954` (`MAE 0.089`) |
| **Tissue Cancer Staging (BACH)** | 3-seed `AttnMILTissueNet` (`3×4` `224×224` bags, `60` test ROIs) | Single-seed `0.838 ± 0.028` Macro-F1; **3-seed ensemble: `0.8657` Macro-F1, `0.8667` Acc, `1.0000` Cancer AUROC** |
| **Neoplastic Cells (PanNuke)** | 5-class `ResNet18` (`fold3` `66,654` nuclei test) | **Macro-F1 `0.7756`**, Acc `0.8279`, **Neoplastic F1 `0.8848`**, **Neoplastic AUROC `0.9668`** |
| **BACH Cell-Graph Fusion Ablation** | Harmonized cell graphs + `ROIGATv2` vs. `AttnMIL` late fusion (3 seeds) | `ROIGATv2`: `0.447` vs. shuffled-edge `0.476` F1; `fusion`: `0.821 ± 0.008` F1, `1.000` Cancer AUROC |

> [!NOTE]
> **Key Research Takeaway:** Controlled shuffled-edge ablations showed that while spatial cell graphs accurately reconstruct TME biomarkers (`r = 0.98` density), GNN message passing did **not** outperform `NodeMLP` (`128×128` crops already contain local neighbor context) or `AttnMILTissueNet` (tissue tiles already capture gland architecture). Keeping specialized cell and tissue models decoupled gave the best empirical accuracy.

---

## 4. Datasets & Reproducing the Pipeline

Run all scripts from the **repository root** (`PathoGraph-CV/`):

### Data placement
- **MoNuSAC:** Place under `data/MoNuSAC_images_and_annotations/MoNuSAC_images_and_annotations/` (patient folders with `.tif` + `.xml`).
- **BACH (ICIAR2018):** Place `Photos/` (`Normal`, `Benign`, `InSitu`, `Invasive`) and `microscopy_ground_truth.csv` under `data/BACH/ICIAR2018_BACH_Challenge/`.
- **PanNuke:** `scripts/pipeline/stage9_train_pannuke.py` uses `RationAI/PanNuke` cached via Hugging Face `datasets` in `data/PanNuke/fold{1,2,3}`.

### Pipeline commands (in order)
```powershell
# Stages 1–2: Explore MoNuSAC, build patient splits & extract 128x128 crops
.\venv\Scripts\python.exe scripts\pipeline\stage1_explore.py
.\venv\Scripts\python.exe scripts\pipeline\stage2_build_table.py
.\venv\Scripts\python.exe scripts\pipeline\stage2_extract_crops.py

# Stages 3–4: Train ResNet18 cell baselines (3 seeds), summarize & audit
.\venv\Scripts\python.exe scripts\pipeline\stage3_train_baseline.py --loss ce --sampler none --seed 42 --name resnet18_ce
.\venv\Scripts\python.exe scripts\pipeline\stage3_train_baseline.py --loss ce --sampler none --seed 0
.\venv\Scripts\python.exe scripts\pipeline\stage3_train_baseline.py --loss ce --sampler none --seed 1
.\venv\Scripts\python.exe scripts\pipeline\stage4_summary.py
.\venv\Scripts\python.exe scripts\pipeline\stage4_audit.py

# Phase 1: Extract embeddings & run controlled spatial graph ablation
.\venv\Scripts\python.exe scripts\pipeline\stage5_extract_embeddings.py
.\venv\Scripts\python.exe scripts\pipeline\stage5_graph_study.py

# Phase 2: Train ResNet18-UNet segmenter & evaluate end-to-end pipeline
.\venv\Scripts\python.exe scripts\pipeline\stage6_train_segmenter.py --epochs 12 --batch-size 8
.\venv\Scripts\python.exe scripts\pipeline\stage6_eval_end_to_end.py

# Phase 4: Spatial TME error analysis, 3-seed uncertainty/OOD & Grad-CAM faithfulness
.\venv\Scripts\python.exe scripts\pipeline\stage7_spatial_uncertainty_xai.py

# Phase 3: BACH tissue MIL, PanNuke neoplastic classifier & cell-graph fusion study
.\venv\Scripts\python.exe scripts\pipeline\stage8_train_bach.py --epochs 12 --batch-size 4 --seeds 42 0 1
.\venv\Scripts\python.exe scripts\pipeline\stage9_train_pannuke.py --epochs 4 --batch-size 64
.\venv\Scripts\python.exe scripts\pipeline\stage8_bach_fusion.py
```

### Diagnostic & verification utilities (`scripts/checks/`)
```powershell
.\venv\Scripts\python.exe scripts\checks\stage3_check_gpu.py
.\venv\Scripts\python.exe scripts\checks\check_split.py
.\venv\Scripts\python.exe scripts\checks\check_boxes.py
.\venv\Scripts\python.exe scripts\checks\check_crops.py
.\venv\Scripts\python.exe scripts\checks\stage3_check_data.py
.\venv\Scripts\python.exe scripts\checks\find_rare.py
.\venv\Scripts\python.exe scripts\checks\profile_speed.py
.\venv\Scripts\python.exe scripts\checks\profile_variants.py
```

---

## 5. Project Structure

```text
PathoGraph-CV/
├── README.md                    # Setup, usage guide, benchmarks & layout
├── HANDOFF.md                   # Detailed technical log & metrics across phases
├── requirements.txt             # Python dependencies
├── docs/
│   └── PLAN.md                  # Phased expansion architecture & roadmap
├── src/
│   ├── preprocessing/           # XML parser, nucleus table, patient split, TCGA organ map, RGB stain matcher
│   ├── tissue/                  # BACH dataset loader, stratified splits & 3x4 224x224 tile bags
│   ├── models/                  # ResNet18, ResNet18-UNet, AttnMILTissueNet, NodeMLP/NodeGCN/NodeGATv2/ROIGATv2
│   ├── training/                # CropDataset (mmap), GPU augmentations, focal/CE losses, AMP training loop
│   ├── detection/               # Polygon mask rasterizer, sliding-window + find_objects EDT watershed
│   ├── graph/                   # Per-image k-NN / radius spatial cell graph builder & shuffled controls
│   ├── spatial/                 # TME metrics (density, Lym:Epi, NN distances, 4x4 neighborhood matrix)
│   ├── uncertainty/             # 3-seed calibrated ensemble, Mahalanobis OOD, risk-coverage curves
│   ├── explain/                 # Layer-4 Grad-CAM & perturbation faithfulness evaluation
│   ├── evaluation/              # Classification, patient bootstrap CI, ECE calibration, PQ/typed-det metrics
│   └── api/                     # FastAPI inference service, SQLite history, BACH heatmap, GeoJSON & HTML export
├── scripts/
│   ├── pipeline/                # Stage 1–9 reproducible training & evaluation scripts
│   └── checks/                  # Dataset, split, box/crop, GPU & throughput verification scripts
├── frontend/                    # React + Vite interactive pathology dashboard (`dist/` gitignored)
├── data/                        # (gitignored) Raw datasets & cached .npy/.npz/.pt artifacts
├── checkpoints/                 # (gitignored) Trained .pt weights & Mahalanobis params
└── results/                     # Metric JSONs, confusion matrices, diagnostic plots & web runtime DB
```
