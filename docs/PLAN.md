# PathoGraph-CV: Master Expansion Plan

> Consolidated from the project architecture & expansion plan (Dec 7, 2026) and adapted for local **RTX 2050 (4 GB VRAM)** execution. Research prototype only — not clinically validated.

---

## Core Architecture Principle
Use **three modular, separate components** sharing one **data contract** (nuclei GeoJSON/table + embedding array + tissue tile predictions) and combined in the dashboard—not one monolithic network:
1. **Nucleus Detection & Segmentation:** Pretrained **HoVer-Net** (or lightweight **ResNet18-UNet + Watershed** fallback if Windows wheels conflict), benchmarked against MoNuSAC polygons.
2. **Cell Classification + Spatial GAT:** Existing **ResNet18** baseline + **PyTorch Geometric `GATv2`** on spatial cell graphs (`k-NN` / radius) with strict controls (MLP-only no-graph control + shuffled-edge control).
3. **Cancer Tissue Detection & Localization:** Lightweight **BACH** (400 ROIs + 10 annotated WSIs; ~2–3 GB, practical on RTX 2050) for `Normal / Benign / In situ / Invasive` tissue classification + Grad-CAM heatmaps (with optional **PanNuke** for `Neoplastic` nucleus label; **CAMELYON16** subset only if disk/GPU budget allows).

---

## Phased Roadmap

| Phase | Scope | Status / Exit Criteria |
| :--- | :--- | :--- |
| **Phase 0: Consolidate** | Multi-seed Stage 4 (`seed 0, 1, 42` + `weight_power 0.5`), organ distribution audit, patient-level bootstrap 95% CIs, temperature scaling + ECE, optional official MoNuSAC test set eval. | `stage4_summary.py` + `stage4_audit.py` complete with mean±std, CIs, organ breakdown, and calibration. |
| **Phase 1: Graph Study** | Export tight-crop (`64×64`) & `128×128` embeddings; run MLP (no-graph), GCN, `GATv2` (multi-head + edge features), and **shuffled-edge** control. | Honest quantitative verdict on whether spatial edges improve cell classification. |
| **Phase 2: Nucleus Detection** | Run pretrained HoVer-Net (or MoNuSAC-trained U-Net+Watershed) on test images; compute Dice, IoU, PQ, and **end-to-end typed detection F1**. | Pipeline runs on raw images without XML ground-truth centroids. |
| **Phase 3: Tissue Cancer Detection** | Acquire **BACH** (ROIs + WSI XML masks); train tissue classifier + Grad-CAM; validate localization; optionally test `[tissue || cell-graph]` late fusion. | Held-out tissue AUROC/F1 and validated suspicious-region heatmaps. |
| **Phase 4: Spatial TME, Uncertainty & OOD** | Cell density, composition, nearest-neighbor distances (with error propagation check); ensemble/MC-dropout uncertainty + Mahalanobis OOD detection. | Calibrated confidence & OOD flags tested on leave-one-organ-out. |
| **Phase 5: Interactive Dashboard** | FastAPI backend + React viewer (pan/zoom, cell polygon overlays, tumour heatmap toggle, spatial TME charts, confidence filter, JSON/HTML report export). | Working end-to-end demo on uploaded tissue images. |
