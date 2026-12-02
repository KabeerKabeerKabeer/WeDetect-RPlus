# Extra Deliverable: Base Paper Reimplementation & Improvement (`WeDetect-R+` on MS COCO val2017)

This folder preserves the complete, independently verified reproduction and general-domain improvement of our primary assigned paper **WeDetect: Fast Open-Vocabulary Object Detection as Retrieval** (Fu et al., *CVPR 2026*) on **MS COCO 2017** + **LVIS v1** (60 seen / 20 strictly held-out zero-shot unseen classes across 6 stress regimes), executed on Google Colab Tesla T4 GPU.

## Contents
- `WeDetect_RPlus_BasePaper_Report.pdf` — Complete 8-page research report on MS COCO `WeDetect-StressBench`
- `WeDetect_RPlus_BasePaper_Presentation.pptx` — 14-slide presentation deck
- `results/` — Verified JSON metrics (`ablation_and_comparison.json`, `training_histories.json`, `qualitative_manifest.json`)
- `figures/` — All 300-DPI plots (`fig1`–`fig6`) and side-by-side before/after failure visuals
- `checkpoints/` — Trained `cl_adapter.pth` (Orthogonal Procrustes + Zero-Shot Bridge) and `vis_adapter.pth` (Self-Distilled GroupNorm-SE FPN Adapter)

## Summary of Base-Paper Results (MS COCO val2017, 6 Stress Regimes)
- **Baseline WeDetect-Base (EN)**: `37.13%` Mean AP (`44.30%` Clean, `52.54%` Unseen-20, `31.43%` Small/Crowd, `35.34%` Low-Light, `29.95%` Fog+Blur, `29.25%` Occlusion+Noise)
- **WeDetect-R+ Full**: **`40.66%` Mean AP (`+3.53 AP`)** — **`+4.36 AP`** Clean EN, **`+3.54 AP`** Strict Zero-Shot Unseen-20, **`+5.83 AP` (`+5.76 AP_s`)** Small/Crowd, **`+4.11 AP`** Low-Light, **`+1.98 AP`** (`+2.52` Fast) Fog+Blur, and **`+1.34 AP`** (`+2.01` M1) Occlusion+Noise.
