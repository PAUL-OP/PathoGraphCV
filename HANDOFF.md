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
| `stage1_explore.py` | Dataset exploration & sample visualizations |
| `stage2_build_table.py`, `stage2_extract_crops.py` | Build `data/nuclei.csv`, `data/splits.csv`, and `data/crops_*.npy` |
| `check_boxes.py`, `check_crops.py`, `check_split.py` | Verification scripts for bounding boxes, crops, and patient splits |
| `stage3_check_data.py`, `stage3_check_gpu.py` | DataLoader / augmentation & CUDA checks |
| `profile_speed.py`, `profile_variants.py` | Training/augmentation throughput profiling |
| `stage3_train_baseline.py` | Main ResNet18 training + val/test evaluation script |
| `stage4_summary.py` | Aggregates `results/resnet18_*.json` into a summary table |
| `src/preprocessing/` | XML parser, nucleus table builder, patient-level split, visualization |
| `src/training/` | `dataset.py` (`CropDataset` with `mmap_mode="r"`), `augment.py` (GPU flips, 90° rotations, color/brightness jitter), `losses.py` (`ce`, `weighted_ce`, `focal`), `engine.py` |
| `src/models/cnn_baseline.py` | `build_resnet18(num_classes=4, pretrained=True)` |
| `src/evaluation/metrics.py` | Macro-F1, balanced accuracy, macro ROC-AUC, per-class precision/recall |
| `data/` | Raw MoNuSAC data, `nuclei.csv`, `splits.csv`, `crops_96.npy`, `crops_128.npy` |
| `checkpoints/` | Saved best-val-F1 model weights (`*.pt`) |
| `results/` | Evaluation JSONs, confusion matrix PNGs, and stage check plots |

---

## 3. What Has Been Done

### Stage 1 & Stage 2 — Data & Preprocessing (Complete)
- Parsed MoNuSAC XML annotations and built `data/nuclei.csv`.
- Created patient-level train/val/test splits in `data/splits.csv`.
- Extracted crop arrays (`data/crops_96.npy` and `data/crops_128.npy`).
- Generated verification plots in `results/` (`stage1_sample_*.png`, `stage2_box_check.png`, `stage2_center_check.png`, `stage2_crop_examples.png`, `stage3_augment_check.png`).

### Stage 3 — Baseline Training & Imbalance Experiments (Partially Complete)
- Implemented `CropDataset`, GPU-based augmentations (`src/training/augment.py`), `ResNet18` baseline, `AdamW` + `CosineAnnealingLR` + AMP (`GradScaler`), and loss/sampler options in `stage3_train_baseline.py`.
- Completed **4 baseline runs** (all with `ResNet18`, `epochs=15`, `batch_size=64`, `lr=3e-4`, `seed=42`, ~6.8 min/run):

| Loss | Sampler | Seed | Val Macro-F1 | Test Macro-F1 | Test Bal-Acc | Test AUC | Macrophage P / R | Neutrophil P / R |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ce` | `none` | 42 | 0.887 | **0.841** | **0.898** | **0.989** | 0.708 / 0.930 | 0.611 / 0.812 |
| `ce` | `weighted` | 42 | **0.895** | 0.828 | 0.891 | 0.987 | 0.606 / 0.965 | 0.677 / 0.765 |
| `focal` | `none` | 42 | 0.875 | 0.810 | 0.877 | 0.987 | 0.559 / 0.884 | 0.629 / 0.776 |
| `weighted_ce` | `none` | 42 | 0.894 | 0.752 | **0.898** | 0.985 | 0.381 / 0.953 | 0.514 / 0.859 |

*(Checkpoints and JSON/confusion-matrix outputs are saved in `checkpoints/` and `results/`.)*

- Fixed `stage4_summary.py` (`MergeError` when joining 2-level MultiIndex with `runs` count) — runs cleanly now.

### Git State
- Clean initial commit on `main` (code, `HANDOFF.md`, and `results/` tracked; `data/`, `checkpoints/`, and `venv/` excluded via `.gitignore`).
- Remote `origin`: `https://github.com/PAUL-OP/PathoGraphCV.git`.

---

## 4. Known Issues & What Needs To Be Done

1. ~~**Fix `stage4_summary.py` aggregation bug (Line 26):**~~ *(Done)*
2. **Run multi-seed experiments:**
   - Only `seed=42` has been run so far (so `std` across seeds is `NaN`). Run additional seeds (e.g., `--seed 0`, `--seed 1`) for the main strategies (`ce + none`, `ce + weighted`, `focal + none`, `weighted_ce + none`) and/or `weighted_ce` with softer `--weight-power` (e.g., `0.5`) to reduce Macrophage false positives.
3. ~~**Version control cleanup:**~~ *(Done — `.gitignore` updated and clean initial commit created on `main`)*
4. **Next modeling / project milestones (Planned):**
   - Evaluate stronger CNN/ViT backbones or context/multi-scale crops (`96` vs `128`).
   - Move from single-nucleus crop classification toward spatial/graph modeling (**PathoGraph**).

---

## 5. Useful Commands

```powershell
# Run baseline training (example: focal loss, seed 0)
.\venv\Scripts\python.exe stage3_train_baseline.py --loss focal --sampler none --seed 0

# Summarize all completed runs
.\venv\Scripts\python.exe stage4_summary.py
```
