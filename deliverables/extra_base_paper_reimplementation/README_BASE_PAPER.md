# Extra Deliverable: Base Paper Reimplementation & Improvement (`WeDetect-R+` on MS COCO val2017)

This folder contains the standalone report and slide deck for the base paper reimplementation and general-domain improvement of **WeDetect: Fast Open-Vocabulary Object Detection as Retrieval** (Fu et al., *CVPR 2026*) on **MS COCO 2017** + **LVIS v1** (60 seen / 20 held-out zero-shot unseen classes across 6 evaluation regimes), executed on Google Colab Tesla T4 GPU.

## Contents in This Folder
- `WeDetect_RPlus_BasePaper_Report.pdf` — 8-page report on MS COCO `WeDetect-StressBench`
- `WeDetect_RPlus_BasePaper_Presentation.pptx` — 14-slide presentation deck

## Shared Artifacts at Repository Root
To avoid duplicating binary checkpoints, figures, and JSON files, the underlying base-paper outputs are stored at the repository root:
- `../../results/` — `ablation_and_comparison.json`, `training_histories.json`, `qualitative_manifest.json`
- `../../figures/` — `fig1_baseline_failure_profile.png` through `fig6_qualitative_before_after.png`, plus `qual_*.png`
- `../../checkpoints/` — `cl_adapter.pth` and `vis_adapter.pth`

## Summary of Base-Paper Results (MS COCO val2017, 6 Regimes)
- **Baseline WeDetect-Base (EN)**: `37.13%` Mean AP (`44.30%` Clean, `52.54%` Unseen-20, `31.43%` Small/Crowd, `35.34%` Low-Light, `29.95%` Fog+Blur, `29.25%` Occlusion+Noise)
- **WeDetect-R+ Full**: `40.66%` Mean AP (`+3.53` AP) — `+4.36` AP Clean EN, `+3.54` AP Zero-Shot Unseen-20, `+5.83` AP (`+5.76 AP_s`) Small/Crowd, `+4.11` AP Low-Light, `+1.98` AP (`+2.52` Fast) Fog+Blur, and `+1.34` AP (`+2.01` M1) Occlusion+Noise.
