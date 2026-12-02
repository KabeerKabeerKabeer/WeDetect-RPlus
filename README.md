# WeDetect-R+: Overcoming Cross-Lingual, Environmental & Scale Bottlenecks in Retrieval-Based Open-Vocabulary Object Detection

**FAST-NUCES — Department of AI & DS | Computer Vision (Fall 2026) | Group G-09**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KabeerKabeerKabeer/WeDetect-RPlus/blob/main/notebooks/01_wedetect_rplus_colab.ipynb)

## Overview
This project reproduces and systematically stress-tests **WeDetect: Fast Open-Vocabulary Object Detection as Retrieval** (Fu et al., *CVPR 2026*, `arXiv:2512.12309`)—grounded alongside **RF-DETR** (*ICLR 2026*) and **SL-HOI** (*CVPR 2026*)—and introduces **WeDetect-R+**, a modular, parameter-efficient (<0.9% extra parameters) upgrade resolving four empirically verified baseline failure modes:

1. **Cross-Lingual Prompt Collapse (`CL-Adapter`)**: Fuses an **Exact Orthogonal Procrustes rotation** (`R^T R = I`, fitted on 1,143 strictly leak-free LVIS+COCO bilingual pairs with 71 overlapping terms excluded) with a strictly zero-shot open-vocabulary neural semantic bridge (`Helsinki-NLP/opus-mt-en-zh`). Raises held-out LVIS Top-1 retrieval accuracy from **70.2% → 81.3%** and lifts Unseen-20 EN↔ZH alignment from **0.9319 → 0.9638** with **0.00 ms per-image latency overhead**.
2. **Photometric & Environmental Robustness (`3-Branch Physics Restorer` + Semantic-Branch `Vis-Adapter`)**: Combines zero-clean-distortion physics guards (Denoise-First Retinex Low-Light Guard, Gentle Dark Channel Prior Dehazing, Immerkaer Noise Guard) with GroupNorm+SE FPN adapters (356K params, 0.33% of WeDetect-Base) applied strictly to `cls_preds` (zero bounding-box jitter) and trained via class-agnostic clean-teacher 768-D self-distillation.
3. **Small-Object Scale Collapse & Non-Fusion Collisions (`Scale-Gated SA-WBF`)**: Batched `2×2` overlapping FP16 tiled retrieval that preserves 100% of global medium/large boxes while injecting small objects (`area < 5.5%`), paired with cone-calibrated semantic conflict suppression.

---

## Verified Quantitative Results (Colab Tesla T4 GPU, Exact `pycocotools.COCOeval`)

| Model / Ablation Variant | Clean (EN) | Unseen-20 Zero-Shot | Small & Crowd | Low-Light / Night | Fog + Blur | Occl. + Noise | **Mean (6 Regimes)** | Clean FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Baseline WeDetect (Native ZH)* | *53.41* | *58.73* | *38.07* | *42.86* | *35.53* | *35.00* | *43.93* | *15.0* |
| **M0: Baseline WeDetect (EN)** | 44.30 | 52.54 | 31.43 | 35.34 | 29.95 | 29.25 | **37.13** | 15.0 |
| **M1: + CL-Adapter** | 47.71 | 55.75 | 34.50 | 38.30 | 31.92 | **31.26** | **39.91** | **15.6** |
| **M2: + Vis-Adapter (WeDetect-R+ Fast)** | 47.46 | 55.06 | 33.96 | 38.99 | **32.47** | 30.62 | **39.76** | 10.9 |
| **M3: + SA-WBF (WeDetect-R+ Full)** | **48.66** | **56.08** | **37.26** | **39.45** | 31.93 | 30.59 | **40.66** | 3.0 |
| **Gain (WeDetect-R+ Full vs. Baseline EN)** | **+4.36** | **+3.54** | **+5.83** *(+5.76 AP_s)* | **+4.11** | **+1.98** *(+2.52 Fast)* | **+1.34** *(+2.01 M1)* | **+3.53 AP** | Pareto |

### Visual Comparisons (Baseline WeDetect vs. WeDetect-R+)

![Systematic Ablation Comparison](figures/fig2_ablation_comparison.png)

![Before vs. After Failure-Case Visual Grid](figures/fig6_qualitative_before_after_grid.png)

---

## Deliverables Included in Repository
- **Codebase (Baseline vs. Improved clearly separated)**: `src/baseline/`, `src/improved/`, `src/data/`, `src/evaluation/`, `src/demo/`
- **Trained Adapter Checkpoints**: `checkpoints/cl_adapter.pth` (2.37 MB), `checkpoints/vis_adapter.pth` (1.44 MB)
- **Dataset & Stress-Test Documentation + Manifest**: [docs/DATASET.md](docs/DATASET.md), [data/splits/splits_manifest.json](data/splits/splits_manifest.json)
- **Raw Verified Metrics & Training Logs**: `results/ablation_and_comparison.json`, `results/training_histories.json`, `results/qualitative_manifest.json`
- **Publication Figures (300 DPI)**: `figures/fig1`–`fig6` & individual before/after comparisons
- **Final Research Report (PDF)**: [report/WeDetect_RPlus_Final_Report.pdf](report/WeDetect_RPlus_Final_Report.pdf)
- **Final Presentation (14 Slides, PPTX)**: [presentation/WeDetect_RPlus_Presentation.pptx](presentation/WeDetect_RPlus_Presentation.pptx)
- **Colab End-to-End Pipeline & Live Gradio Demo**: [notebooks/01_wedetect_rplus_colab.ipynb](notebooks/01_wedetect_rplus_colab.ipynb) & [src/demo/app.py](src/demo/app.py)

---

## Quick Start (Google Colab GPU)
1. Click the **Open in Colab** badge above (or open `notebooks/01_wedetect_rplus_colab.ipynb`).
2. Select **Runtime → Change runtime type → T4 GPU** and run Cells 1–5 to reproduce all results end-to-end.
3. Run Cell 6 to launch the **Interactive Gradio Side-by-Side Live Demo** (`share=True`) for before/after demonstration on custom open-vocabulary English prompts and stress-test conditions!

## Citation & Attribution
- **Baseline Model**: Adapted from [WeChatCV/WeDetect](https://github.com/WeChatCV/WeDetect) (GPL-v3) — Fu et al., *"WeDetect: Fast Open-Vocabulary Object Detection as Retrieval"*, CVPR 2026 (`arXiv:2512.12309`).
- **Related Papers**: Robinson et al., *"RF-DETR: Neural Architecture Search for Real-Time Detection Transformers"*, ICLR 2026; Sun et al., *"Streamlined Open-Vocabulary Human-Object Interaction Detection (SL-HOI)"*, CVPR 2026.
