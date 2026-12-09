# PathoGraph-CV — Project Handoff & Context

> **How to use this file:** When starting a new chat or switching models, tell the assistant:
> *"Read `HANDOFF.md` first to understand the project state, what is already done, and what needs to be done next."*
> Update the **Completed** and **What Needs To Be Done** sections as you finish tasks.

---

## 1. Project Overview

- **Goal:** Multi-class classification of histopathology nuclei from the **MoNuSAC** dataset (`data/MoNuSAC_images_and_annotations`) into 4 classes:
  - `0: Epithelial`
  - `1: Lymphocyte`
  - `2: Macrophage`
  - `3: Neutrophil`
  *(defined in `src/preprocessing/constants.py`)*
- **Current Approach:** 128×128 RGB nucleus crops (`data/crops_128.npy`) trained with a pretrained **ResNet18** baseline (`src/models/cnn_baseline.py`), comparing class-imbalance strategies (`ce`, `weighted_ce`, `focal`, and `WeightedRandomSampler`).
- **Environment:** Windows, Python virtual environment in `.\venv\` (PyTorch with CUDA, `numpy`, `pandas`, `opencv-python`, `matplotlib`). Always run Python via `.\venv\Scripts\python.exe`.

---

## 2. Repository Structure

| Path | Purpose |
| :--- | :--- |
| `scripts/pipeline/stage1_explore.py` | Dataset exploration & sample visualizations |
| `scripts/pipeline/stage2_build_table.py`, `stage2_extract_crops.py` | Build `data/nuclei.csv`, `data/splits.csv`, and `data/crops_*.npy` |
| `scripts/checks/` | `check_boxes.py`, `check_crops.py`, `check_split.py`, `find_rare.py`, `stage3_check_*.py`, `profile_*.py` |
| `scripts/pipeline/stage3_train_baseline.py` | Main ResNet18 training + val/test evaluation script |
| `scripts/pipeline/stage4_summary.py`, `stage4_audit.py` | Multi-seed summary table + organ audit, 95% patient bootstrap CIs & calibration |
| `scripts/pipeline/stage5_extract_embeddings.py` | Extracts `512-d` ResNet18 embeddings + logits to `data/embeddings_resnet18_ce.npz` |
| `scripts/pipeline/stage5_graph_study.py` | Phase 1 controlled spatial graph study (`NodeMLP`, `NodeGCN`, `NodeGATv2`, shuffled edges) |
| `scripts/pipeline/stage6_train_segmenter.py` | Phase 2 `ResNet18-UNet` training (`fg` + `boundary` + `dist` on MoNuSAC polygons) |
| `scripts/pipeline/stage6_eval_end_to_end.py` | Phase 2 end-to-end `UNet -> Watershed -> ResNet18 (+ NodeMLP)` evaluation |
| `scripts/pipeline/stage7_spatial_uncertainty_xai.py` | Phase 4 spatial TME error analysis, 3-seed ensemble uncertainty/OOD & Grad-CAM checks |
| `scripts/pipeline/stage8_train_bach.py` | Phase 3 BACH 4-class breast tissue `AttnMILTissueNet` 3-seed training + ROI heatmaps |
| `scripts/pipeline/stage8_bach_fusion.py` | Phase 3 scale+stain harmonized cell graphs, `ROIGATv2`, and late-fusion ablation |
| `scripts/pipeline/stage9_train_pannuke.py` | Phase 3 PanNuke 5-class neoplastic nucleus classifier (`fold1 -> fold2 -> fold3`) |
| `src/tissue/` | Phase 3 BACH loader, stratified `280/60/60` split, and `3x4` `224x224` tile bag extractor (`bach.py`) |
| `src/api/` | Phase 5 FastAPI backend (`pipeline.py`, `app.py`): inference, SQLite cache, Grad-CAM, BACH heatmap, GeoJSON & HTML report |
| `frontend/` | Phase 5 React + Vite dashboard (`App.jsx`, `styles.css`, built to `frontend/dist/`) |
| `docs/PLAN.md` | Consolidated expansion plan & phased roadmap |
| `src/preprocessing/` | XML parser, nucleus table, patient split, TCGA organ map, tissue-masked RGB stain matcher (`stain.py`) |
| `src/detection/` | `masks.py` (XML rasterizer w/ Ambiguous ignore), `postprocess.py` (sliding-window + `find_objects` EDT watershed) |
| `src/spatial/` | `tme_metrics.py` (density, composition, nearest-neighbor distances, 4×4 neighborhood matrix) |
| `src/uncertainty/` | `ood.py` (3-seed calibrated ensemble, entropy, disagreement, Mahalanobis OOD, risk-coverage) |
| `src/explain/` | `gradcam.py` (`ResNet18` layer4 Grad-CAM + perturbation faithfulness tests) |
| `src/training/` | `dataset.py`, `augment.py`, `losses.py`, `engine.py` |
| `src/models/` | `cnn_baseline.py`, `graph_models.py` (`NodeMLP`/`NodeGCN`/`NodeGATv2`/`ROIGATv2`), `unet_resnet18.py`, `tissue_mil.py` |
| `src/graph/builder.py` | Per-image spatial cell graphs (k-NN / radius, edge `[dist, dx, dy]`, morph features, shuffled-edge control) |
| `src/evaluation/` | `metrics.py`, `bootstrap.py`, `calibration.py`, `seg_metrics.py` (Dice, IoU, PQ, typed det F1) |
| `data/` | MoNuSAC (`nuclei.csv`, `crops_*.npy`, `seg_tiles_256.npz`), BACH (`bach_splits.csv`, `bach_bags_224.npz`, `bach_cell_graphs.pt`), PanNuke (`pannuke_images_256.npy`, `pannuke_nuclei.csv`) |
| `checkpoints/` | Saved best-val-F1 model weights (`*.pt`) |
| `results/` | Evaluation JSONs, confusion matrix PNGs, and stage check plots |

---

## 3. What Has Been Done

### Stage 1 & Stage 2 — Data & Preprocessing (Complete)
- Parsed MoNuSAC XML annotations and built `data/nuclei.csv`.
- Created patient-level train/val/test splits in `data/splits.csv`.
- Extracted crop arrays (`data/crops_96.npy` and `data/crops_128.npy`).
- Generated verification plots in `results/` (`stage1_sample_*.png`, `stage2_box_check.png`, `stage2_center_check.png`, `stage2_crop_examples.png`, `stage3_augment_check.png`).

### Stage 3 & Phase 0 — Baseline Training & Consolidation Audit (Complete for `ce`/`weighted` 3-seed)
- Completed **8 baseline runs** (`ResNet18`, `epochs=15`, `batch_size=64`, `lr=3e-4`, ~6.3–6.8 min/run):
  - **`ce` + `none` (3 seeds: 0, 1, 42):** Val F1 `0.890 ± 0.004` | **Test Macro-F1 `0.834 ± 0.016`** | Bal-Acc `0.897 ± 0.011` | AUC `0.989 ± 0.000`
  - **`ce` + `weighted` (3 seeds: 0, 1, 42):** Val F1 `0.894 ± 0.001` | Test Macro-F1 `0.812 ± 0.018` | Bal-Acc `0.901 ± 0.009` | AUC `0.988 ± 0.002`
  - **`focal` + `none` (seed 42):** Val F1 `0.875` | Test Macro-F1 `0.810` | Bal-Acc `0.877` | AUC `0.987`
  - **`weighted_ce` + `none` (seed 42):** Val F1 `0.894` | Test Macro-F1 `0.752` | Bal-Acc `0.898` | AUC `0.985`
- Added Phase 0 audit ([stage4_audit.py](file:///c:/Users/Acer/Desktop/PathoGraph-CV/stage4_audit.py), [bootstrap.py](file:///c:/Users/Acer/Desktop/PathoGraph-CV/src/evaluation/bootstrap.py), [calibration.py](file:///c:/Users/Acer/Desktop/PathoGraph-CV/src/evaluation/calibration.py), [tcga_organs.py](file:///c:/Users/Acer/Desktop/PathoGraph-CV/src/preprocessing/tcga_organs.py)) and saved [docs/PLAN.md](file:///c:/Users/Acer/Desktop/PathoGraph-CV/docs/PLAN.md):
  - **Organ audit (`32/7/7` patient split):** `val` has **0 Breast** patients (`3 Kidney, 1 Lung, 3 Prostate`); `test` has **0 Prostate** patients (`1 Breast, 2 Kidney, 4 Lung`). Test Kidney accuracy (`0.750–0.809`) lags Breast (`0.915–0.980`) and Lung (`0.930–0.974`).
  - **Temperature scaling:** Dropped `ce` Test ECE from `0.0396–0.0453` down to `0.0103–0.0155` (`T ~ 1.5–1.86`).
  - **95% Patient Bootstrap CIs (`results/phase0_audit.json`):** Wide intervals on rare classes (e.g., `resnet18_ce` Macro-F1 `0.841 [0.766, 0.916]`, Neutrophil-F1 `0.697 [0.480, 0.862]`).

### Phase 1 — Spatial Cell Graph & GATv2 Study (Complete on `128×128` embeddings)
- Extracted `512-d` ResNet18 embeddings + `5-d` leak-free nuclear morphology (`log_area, log_w, log_h, aspect, extent`) for all `31,406` nuclei (`data/embeddings_resnet18_ce.npz`).
- Built pure-PyTorch `NodeMLP` (no-graph control), `NodeGCN`, and multi-head `NodeGATv2` (`src/models/graph_models.py`) + spatial graph builder (`src/graph/builder.py`) and evaluated 10 controlled experiments × 3 seeds (`0, 1, 42`) in `stage5_graph_study.py` (`results/phase1_graph_study.json`):
  - **Frozen CNN Reference (test):** Macro-F1 `0.841` (`Mac-F1 = 0.804`, `Neu-F1 = 0.697`)
  - **`mlp_no_graph` (CNN + morph, no edges):** Val `0.875 ± 0.001` | **Test `0.855 ± 0.001`** (`Mac-F1 = 0.856`, `Neu-F1 = 0.695`) — best test score!
  - **`gcn_knn8`:** Val `0.891 ± 0.002` | Test `0.845 ± 0.004`
  - **`gatv2_knn8_h4`:** Val `0.889 ± 0.002` | Test `0.843 ± 0.005` (`knn12`/`rad120`: `0.849 ± 0.009–0.010`)
  - **`gatv2_knn8_h4_SHUFFLED` (control):** Val `0.894 ± 0.001` | Test `0.846 ± 0.005`
- **Honest Takeaway:** Adding nuclear morphology via `NodeMLP` improved Test Macro-F1 (`0.841 -> 0.855`, Macrophage `+0.052`), while graph message passing on `128×128` embeddings did **not** beat the `NodeMLP` or shuffled-edge controls on single-cell classification (because `128×128` crops already include neighboring cells). Spatial graphs remain directly useful for **ROI/tissue-level classification (Phase 3)** and **spatial TME metrics (Phase 4)**, and can optionally be tested on tight `64×64` crops.

### Phase 2 — Automatic Nucleus Detection, Segmentation & End-to-End Pipeline (Complete)
- Built `ResNet18-UNet` (`src/models/unet_resnet18.py`) predicting 3 pixel channels (`foreground`, `2-px boundary`, `normalized distance`), rasterizing MoNuSAC XML polygons (`src/detection/masks.py`, treating `Ambiguous` regions as don't-care) and extracting separated instances via Hann-blended sliding-window inference + seeded EDT watershed (`src/detection/postprocess.py`).
- Trained `ResNet18-UNet` for 12 epochs (`stride=240`, `batch_size=8`, `1,598 train / 313 val` 256×256 tiles, `Best val Dice = 0.7984` at epoch 12) -> `checkpoints/unet_resnet18_seg.pt`.
- Evaluated end-to-end (`stage6_eval_end_to_end.py`, `results/phase2_e2e.json`, `results/stage6_e2e_samples.png`) with `val`-tuned watershed (`fg_thresh=0.45`, `seed_thresh=0.55`, `val PQ=0.5836`):
  - **Test Segmentation & Detection:** `Mean Dice = 0.7737` | `Mean IoU = 0.6497` | **`Mean PQ = 0.5755`** (`SQ = 0.7918`) | Micro Detection `P=0.6385, R=0.8985, F1=0.7465` (`TP=4108, FP=2326, FN=464`).
  - **Test End-to-End Typed Detection F1 (no GT centroids):** `UNet -> ResNet18` **`Macro Typed F1 = 0.5872`** (`Epi 0.738, Lym 0.813, Mac 0.210, Neu 0.588`); `UNet -> ResNet18+NodeMLP` `0.5851`.
  - **Root Cause of FP Gap (`P=0.6385`, Mac `P=0.121`):** Visual check (`stage6_e2e_samples.png`) confirms MoNuSAC has many unannotated edge/stromal/lymphocyte nuclei that the detector validly finds, plus forced 4-class classification without OOD/confidence filtering turns extra detections into Macrophage FPs.

### Phase 4 — Spatial TME Metrics, Uncertainty/OOD & Grad-CAM (Complete)
- Built reusable modules (`src/spatial/tme_metrics.py`, `src/uncertainty/ood.py`, `src/explain/gradcam.py`) and evaluated via `stage7_spatial_uncertainty_xai.py` (`results/phase4_spatial_uncertainty_xai.json`, `results/stage7_gradcam_examples.png`):
  - **3-Seed Calibrated Ensemble (`ce+none` seeds 42, 0, 1 w/ val-fitted T):** Test Acc `0.9307`, **Macro-F1 `0.8492`**, ECE `0.0169`.
  - **Error Detection & Selective Prediction:** Entropy achieves **`0.935` AUROC** for catching misclassified test crops (`Disagreement: 0.905`, `Mahalanobis: 0.709`). Rejecting just the top 5% / 10% / 20% most uncertain cells boosts Macro-F1 from `0.849` → **`0.917` (95% cov) → `0.946` (90% cov) → `0.986` (80% cov)**!
  - **Spatial TME Validity (GT vs E2E predicted across test images):** Density `r = 0.982`, Lymphocyte fraction `MAE = 0.091 (r = 0.929)`, Epithelial fraction `MAE = 0.089 (r = 0.954)`, Epi→Lym NN dist `MAE = 117.5 px`.
  - **E2E Unmatched vs Matched AUROC:** `Entropy 0.694`, `Disagreement 0.690`, `Mahalanobis 0.610` (modest because many unmatched detections are real unannotated cells rather than artifacts).
  - **Grad-CAM Faithfulness Check (200 crops):** Masking center `48×48` nucleus drops confidence by `0.2668` vs surround `0.1496` (model genuinely relies on center cell), while coarse `4×4` `layer4` Grad-CAM top-25% masking (`0.2473`) drops less than random-25% pixel-noise masking (`0.5227`)—confirming Grad-CAM is only a coarse visual aid.

### Phase 3 — Tissue Cancer Detection, Neoplastic Cells & Cross-Dataset Fusion (Complete)
- **Datasets Acquired & Cached:**
  - **BACH (ICIAR2018):** `400` breast H&E microscopy ROIs (`Normal: 100`, `Benign: 100`, `InSitu: 100`, `Invasive: 100`, `1536×2048` `.tif`, `0.42 um/px`), stratified `280 / 60 / 60` split (`data/bach_splits.csv`), tiled into `3×4` `224×224` bags (`data/bach_bags_224.npz`).
  - **PanNuke (`RationAI/PanNuke`):** `7,901` patches (`data/pannuke_images_256.npy`) and `189,115` nuclei across 5 classes (`Neoplastic`, `Inflammatory`, `Connective`, `Dead`, `Epithelial`, `data/pannuke_nuclei.csv`; fold1 `63,023` train / fold2 `59,687` val / fold3 `66,654` test).
- **BACH Tissue Cancer Classifier (`stage8_train_bach.py`, `src/models/tissue_mil.py`, `results/phase3_bach_tissue.json`):**
  - `AttnMILTissueNet` (`ResNet18` + gated attention MIL pooling + ROI/tile heads) trained for 12 epochs across 3 seeds (`42, 0, 1` → `checkpoints/bach_attnmil_seed{42,0,1}.pt`).
  - **Single-seed Test Mean (`60` ROIs):** `Macro-F1 = 0.8380 ± 0.0282` | `Cancer AUROC (InSitu+Invasive vs Normal+Benign) = 0.9970 ± 0.0042` (`42: 0.7991 / 0.9911`, `0: 0.8499 / 1.0000`, `1: 0.8652 / 1.0000`).
  - **3-Seed Calibrated Ensemble (`60` test ROIs):** **`Macro-F1 = 0.8657` | `Acc = 0.8667` | `Cancer AUROC = 1.0000` | `ECE = 0.0829`**.
- **PanNuke 5-Class Neoplastic Cell Classifier (`stage9_train_pannuke.py`, `checkpoints/pannuke_resnet18_5class.pt`, `results/phase3_pannuke_neoplastic.json`):**
  - Trained on fold1 (`63k`), validated on fold2 (`59.6k`), tested on fold3 (`66,654` nuclei, `4` epochs): **`Macro-F1 = 0.7756` | `Acc = 0.8279` | `Bal-Acc = 0.7736` | `Neoplastic F1 = 0.8848` | `Neoplastic AUROC = 0.9668`** | ECE `0.0294 → 0.0023` (`T = 1.196`).
- **Cross-Dataset Stain + Scale Harmonisation & `find_objects` Speedup:**
  - MoNuSAC's segmenter (`0.25 um/px`, dark TCGA H&E) dropped to only `3–36` detections on pale BACH (`0.42 um/px`) without adaptation. Adding `1.5×` scale matching and tissue-masked RGB stain matching (`src/preprocessing/stain.py`, targeting MoNuSAC tissue RGB mean `[144.2, 67.5, 167.9]`) recovered `200` (`n001.tif`) and `692` (`iv001.tif`) detections.
  - Replaced the `np.where(inst_map == inst_id)` full-image loop in `src/detection/postprocess.py` (`maps_to_instances`) with `scipy.ndimage.find_objects(inst_map)`, cutting `2304×3072` BACH inference (`unet=2.49s + watershed=0.85s`) to `3.34s` total.
- **Controlled BACH Cell-Graph & Late Fusion Ablation (`stage8_bach_fusion.py`, `ROIGATv2`, `results/phase3_bach_fusion.json`):**
  - Extracted harmonized cell graphs for all `400` BACH ROIs (`data/bach_cell_graphs.pt`, `1714.5s`) and ran 3-seed (`42, 0, 1`) ablations:
    - `tme_mlp`: Macro-F1 `0.432 ± 0.100`, Acc `0.439`, Cancer AUROC `0.726 ± 0.043`
    - `gatv2`: Macro-F1 `0.447 ± 0.026`, Acc `0.456`, Cancer AUROC `0.834 ± 0.020`
    - `gatv2_shuffled`: Macro-F1 `0.476 ± 0.021`, Acc `0.483`, Cancer AUROC `0.858 ± 0.009`
    - `tissue_frozen_head`: Macro-F1 `0.826 ± 0.020`, Acc `0.828`, Cancer AUROC `0.999 ± 0.001`
    - `fusion`: Macro-F1 `0.821 ± 0.008`, Acc `0.822`, Cancer AUROC `1.000 ± 0.001`
  - **Honest Takeaway:** `ROIGATv2` alone (`0.447` F1) did not surpass the shuffled-edge control (`0.476` F1), and late `fusion` (`0.821` F1) matched rather than exceeded `AttnMILTissueNet` (`0.838` single-seed, `0.8657` 3-seed ensemble). The dashboard therefore keeps the specialized tissue cancer model and cell/PanNuke ensemble cleanly decoupled.

### Phase 5 — Interactive Web Dashboard (Complete — Phase 3 Wired Live)
- Built **FastAPI** backend (`src/api/pipeline.py`, `src/api/app.py`) + **React/Vite** viewer (`frontend/src/App.jsx`, built to `frontend/dist/`) with SQLite job persistence (`results/pathograph.db`) and disk cache (`results/web_cache/`).
- Features: `.png/.jpg/.tif` upload + 1-click MoNuSAC & BACH held-out test sample runner, pan/zoom HTML5 canvas viewer, polygon/centroid/spatial-graph (`k=8`)/magenta uncertainty/BACH **Tumour Heatmap** overlays, optional **Stain+Scale Match** toggle, live confidence threshold slider, click-a-nucleus **Grad-CAM** + MoNuSAC 4-class + **PanNuke Neoplastic Prob** inspector, spatial TME stats + $4\times 4$ neighborhood matrix, BACH **Tissue Cancer Staging** card (`Normal/Benign/InSitu/Invasive` + ROI-gated tumour probability), and QuPath-compatible GeoJSON & HTML report export.
- Verified end-to-end on RTX 2050: MoNuSAC `TCGA-55-1594-01Z-00-DX1_001.tif` (`382` cells, `2,557 ms`); BACH `bach:is001.tif` (`669` cells, `245` neoplastic, `6,877 ms`, `InSitu` prob `0.9602`, tumour prob `0.996`, heatmap + report + GeoJSON HTTP `200`).

### Git State
- Initial commit `0e34ba2` on `main` (`origin`: `https://github.com/PAUL-OP/PathoGraphCV.git`). Commit all Phase 0–5 additions (tracked scripts, `src/`, `frontend/src/`, `results/*.json`, `results/*.png`, `docs/PLAN.md`, `README.md`, `HANDOFF.md`) — `.gitignore` already excludes `data/`, `checkpoints/`, `results/web_cache/`, `results/pathograph.db`, `frontend/dist/`, and `frontend/node_modules/`.

---

## 4. Known Issues & What Needs To Be Done

1. ~~**Fix `stage4_summary.py` aggregation bug:**~~ *(Done)*
2. **Optional polish / future work (not blocking):**
   - Run `seed 0, 1` for `focal` and `weighted_ce --weight-power 0.5` if desired, and/or evaluate on the **official MoNuSAC test set** (`101` images / `25` patients).
   - Optional Phase 1 tight-crop control: train `ResNet18` on `64×64` tight crops to isolate pure nuclear vs neighborhood context.
   - True WSI gigapixel tiling (e.g. OpenSlide + DeepZoom on BACH `.svs` WSIs) remains a natural future extension beyond ROI microscopy images.
3. ~~**Version control cleanup:**~~ *(Done — `.gitignore` updated to exclude datasets, checkpoints, runtime DB/cache, and frontend build outputs)*
4. ~~**Phase 2 — Automatic Nucleus Detection & Segmentation:**~~ *(Done — `checkpoints/unet_resnet18_seg.pt`, `results/phase2_e2e.json`, `results/stage6_e2e_samples.png`)*
5. ~~**Phase 3 — Tissue Cancer Staging, Neoplastic Cells & Fusion Ablation:**~~ *(Done — `checkpoints/bach_attnmil_seed*.pt`, `checkpoints/pannuke_resnet18_5class.pt`, `results/phase3_*.json`, wired live into FastAPI + React)*
6. ~~**Phase 5 — Interactive Dashboard:**~~ *(Done — launch via `uvicorn src.api.app:app --port 8000`)*

---

## 5. Useful Commands

```powershell
# Run baseline training
.\venv\Scripts\python.exe scripts\pipeline\stage3_train_baseline.py --loss ce --sampler none --seed 0

# Summarize & audit all checkpoints (organs, 95% bootstrap CIs, calibration)
.\venv\Scripts\python.exe scripts\pipeline\stage4_summary.py
.\venv\Scripts\python.exe scripts\pipeline\stage4_audit.py

# Extract embeddings and run Phase 1 controlled spatial graph study
.\venv\Scripts\python.exe scripts\pipeline\stage5_extract_embeddings.py
.\venv\Scripts\python.exe scripts\pipeline\stage5_graph_study.py

# Train Phase 2 nucleus segmenter and run end-to-end evaluation
.\venv\Scripts\python.exe scripts\pipeline\stage6_train_segmenter.py --epochs 12 --batch-size 8
.\venv\Scripts\python.exe scripts\pipeline\stage6_eval_end_to_end.py

# Run Phase 4 spatial TME, uncertainty/OOD, and Grad-CAM audit
.\venv\Scripts\python.exe scripts\pipeline\stage7_spatial_uncertainty_xai.py

# Phase 3: BACH tissue MIL, PanNuke neoplastic cell classifier, & cell-graph fusion study
.\venv\Scripts\python.exe scripts\pipeline\stage8_train_bach.py --epochs 12 --batch-size 4 --seeds 42 0 1
.\venv\Scripts\python.exe scripts\pipeline\stage9_train_pannuke.py --epochs 4 --batch-size 64
.\venv\Scripts\python.exe scripts\pipeline\stage8_bach_fusion.py

# Launch Phase 5 web dashboard (serves built React UI + FastAPI at http://127.0.0.1:8000)
.\venv\Scripts\uvicorn.exe src.api.app:app --host 127.0.0.1 --port 8000
```
