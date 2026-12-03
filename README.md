# WeDetect-SafePPE: Factory Safety Monitoring (PPE Compliance & Industrial Hazard Detection)

**FAST-NUCES — Department of AI & DS | Computer Vision (Fall 2026) | Group G-09**

[![Open PPE Pipeline in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KabeerKabeerKabeer/WeDetect-RPlus/blob/main/notebooks/02_factory_safety_ppe_colab.ipynb)

## 1. Project Overview
This repository implements **WeDetect-SafePPE**, an open-vocabulary factory safety monitoring system built on **WeDetect-Base** (Fu et al., *CVPR 2026*). The system addresses occupational safety surveillance: detecting Personal Protective Equipment (`helmet`, `vest`, `person`) and missing-PPE violations (`no-helmet`, `no-vest`), while preserving zero-shot detection of unseen heavy machinery (`excavator`, `dump truck`, `wheel loader`) and providing a qualitative **Safe-HOI** surveillance HUD for exclusion-zone intrusion and worker-machinery proximity alerts.

**Role of the three assigned 2026 papers:**
- **WeDetect (CVPR 2026):** Core reproduced dual-tower retrieval baseline (`ConvNeXt-Base` + `CSPRepBiFPAN` + `XLM-RoBERTa-Base` + `BNContrastiveHead`).
- **RF-DETR (ICLR 2026):** Benchmark source (Roboflow 100 Construction Safety) and accuracy-latency Pareto framing (`Fast` single-pass vs. `Full` tiled mode).
- **SL-HOI (CVPR 2026):** Inspiration for freezing the foundation backbone (97.36% frozen, 2.64% trainable adapters) and framing worker-PPE / worker-machinery alerts as Human-Object Interaction reasoning.

**Core Finding:** Zero-shot `WeDetect-Base` detects positive classes (`helmet`, `person`, `vest`) reasonably well but fails on absence/violation classes (`no-helmet` AP@50 = `0.10`, `no-vest` AP@50 = `0.19`, Violation F1 = `0.0`). Training a small frozen-backbone adapter (`2.83M` params, 2.64% of base) on 997 labeled RF100 images raises `no-helmet` AP@50 to `51.09` (`M2`) / `51.99` (`M3`), `no-vest` AP@50 to `74.55` (`M2`) / `72.93` (`M3`), and Violation F1 to `68.0` (`M2`) / `70.3` (`M3`). Most of the `+11.55` (`M2`) / `+11.31` (`M3`) mean AP gain comes from domain adaptation on these two violation classes rather than improved relative corruption robustness.

---

## 2. Verified Experimental Results (Colab Tesla T4, `pycocotools.COCOeval`)

### 2.1 Five-Regime PPE Ablation (RF100, 209 Eval Images)
*Violation F1 measures bounding-box detection of `no-helmet` and `no-vest` only (IoU >= 0.45, conf >= 0.30).*

| Model / Ablation Variant | Clean | Small / Site | Low-Light | Fog + Blur | Occl. + Noise | **Mean (5 Reg.)** | **Viol. F1** | Clean FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Zero-Shot WeDetect (ZH)* | *27.15* | *26.13* | *27.46* | *26.96* | *22.15* | *25.97* | *1.2* | *15.1* |
| **M0: Zero-Shot WeDetect (EN)** | 27.71 | 26.79 | 26.36 | 26.15 | 21.90 | **25.78** | **0.0** | 15.5 |
| **M1: + CL-Bridge (Zero-Shot)** | 26.78 | 25.26 | 25.69 | 25.25 | 20.57 | **24.71** | 0.0 | 14.7 |
| **M2: SafePPE Fast (CCTV)** | **40.10** | **38.47** | **37.71** | **38.50** | **31.90** | **37.34** | 68.0 | **10.4** |
| **M3: SafePPE Full (+SA-WBF)** | 39.84 | 38.24 | **37.71** | 38.35 | 31.32 | **37.09** | **70.3** | 2.8 |
| **Delta (M2 Fast vs. M0 EN)** | **+12.39** | **+11.68** | **+11.35** | **+12.35** | **+10.00** | **+11.55** | **+68.0 pts** | -5.1 FPS |
| **Delta (M3 Full vs. M0 EN)** | **+12.13** | **+11.45** | **+11.35** | **+12.20** | **+9.42** | **+11.31** | **+70.3 pts** | -12.7 FPS |

### 2.2 Relative Corruption Retention (`Retention = regime_AP / clean_AP * 100`)

| Model | Small / Site | Low-Light | Fog + Blur | Occlusion + Noise |
|---|---:|---:|---:|---:|
| **M0: Baseline WeDetect (EN)** | 96.7% | 95.1% | 94.4% | 79.0% |
| **M2: SafePPE Fast** | 95.9% | 94.0% | 96.0% | 79.6% |
| **M3: SafePPE Full (+SA-WBF)** | 96.0% | 94.7% | 96.3% | 78.6% |

Relative retention is nearly identical across M0, M2, and M3: synthetic low-light and fog barely degraded the baseline, and occlusion+noise is the only meaningfully stressful regime (`~79%` retention for all models).

### 2.3 Per-Class Clean AP@50 & Small Zero-Shot Heavy Machinery Check
- **RF100 Clean AP@50 (`M0 EN -> M2 Fast / M3 Full`):** `helmet` `92.68 -> 93.52 / 94.00`; `no-helmet` (n=35) `0.10 -> 51.09 / 51.99`; `no-vest` (n=150) `0.19 -> 74.55 / 72.93`; `person` `83.10 -> 89.19 / 89.16`; `vest` `82.61 -> 87.95 / 87.30`.
- **Cross-Domain Heavy Machinery (`keremberke`, 27 machinery-containing images, 43 boxes, 0 `truck` GT):** mAP `45.37 -> 45.03` (AP@50 `52.14 -> 51.30`), with per-class AP changes of `dump truck` (`-8.32`: `65.52 -> 57.20`), `excavator` (`+8.87`: `15.21 -> 24.08`, n=3), and `wheel loader` (`-1.56`: `55.37 -> 53.81`).

---

## 3. Installation & How to Run

### 3.1 Installation
```bash
git clone https://github.com/KabeerKabeerKabeer/WeDetect-RPlus.git
cd WeDetect-RPlus
pip install -r requirements.txt
```
Pretrained `WeDetect-Base` weights (`fushh7/WeDetect/wedetect_base.pth`) and the RF100/`keremberke` datasets are downloaded automatically from Hugging Face Hub on first run. Compact trained adapter checkpoints (`checkpoints/ppe_adapter.pth`, `checkpoints/cl_adapter.pth`) are already included in this repository.

### 3.2 Running Baseline, Improved System, Evaluation & Live Demo
- **Recommended (Google Colab GPU):** Open [`notebooks/02_factory_safety_ppe_colab.ipynb`](notebooks/02_factory_safety_ppe_colab.ipynb) and run Cells 1-5 to reproduce baseline evaluation (`M0-ZH`, `M0-EN`, `M1`), adapter training (`M2`), full evaluation (`M2`, `M3`, zero-shot machinery), plots, PDF report, and PPTX slides.
- **CLI End-to-End Pipeline (Baseline + Training + Evaluation + Figures + Report):**
  ```bash
  python -u run_ppe_experiments.py
  ```
- **Regenerate Report PDF & Presentation PPTX from Saved Results (No Re-training):**
  ```bash
  python scripts/build_ppe_report_pdf.py
  python scripts/build_ppe_presentation_pptx.py
  ```
- **Launch Interactive Gradio Live Demo (Baseline vs. WeDetect-SafePPE + Qualitative Safe-HOI HUD):**
  ```bash
  python -m src.demo.ppe_safety_app
  ```
  Or uncomment and run **Cell 6** in `notebooks/02_factory_safety_ppe_colab.ipynb` for a shareable Colab URL.

---

## 4. Expected Outputs & Deliverables
- **Final Project Report (PDF):** [`report/Factory_Safety_PPE_Final_Report.pdf`](report/Factory_Safety_PPE_Final_Report.pdf)
- **Final Presentation (PPTX):** [`presentation/Factory_Safety_PPE_Presentation.pptx`](presentation/Factory_Safety_PPE_Presentation.pptx)
- **Dataset Documentation & Demo Script:** [`docs/DATASET_PPE.md`](docs/DATASET_PPE.md), [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md)
- **Quantitative Results (JSON):** [`results/ppe_ablation_results.json`](results/ppe_ablation_results.json), [`results/ppe_training_history.json`](results/ppe_training_history.json)
- **Generated Figures & Before/After Comparisons:**
  - Ablation & Per-Class Charts: [`figures/ppe_fig1_baseline_failures.png`](figures/ppe_fig1_baseline_failures.png), [`figures/ppe_fig2_ablation_regimes.png`](figures/ppe_fig2_ablation_regimes.png), [`figures/ppe_fig3_per_class_and_machinery.png`](figures/ppe_fig3_per_class_and_machinery.png), [`figures/ppe_fig4_training_and_pareto.png`](figures/ppe_fig4_training_and_pareto.png)
  - Qualitative Surveillance HUD Comparisons: [`figures/ppe_fig5_surveillance_hud_grid.png`](figures/ppe_fig5_surveillance_hud_grid.png), [`figures/ppe_hud_clean.png`](figures/ppe_hud_clean.png), [`figures/ppe_hud_low_light.png`](figures/ppe_hud_low_light.png), [`figures/ppe_hud_fog_blur.png`](figures/ppe_hud_fog_blur.png), [`figures/ppe_hud_occlusion_noise.png`](figures/ppe_hud_occlusion_noise.png), [`figures/ppe_hud_machinery_hazard.png`](figures/ppe_hud_machinery_hazard.png)

![Factory Safety PPE Ablation](figures/ppe_fig2_ablation_regimes.png)

---

## 5. Extra Deliverable: Base Paper Reimplementation on MS COCO (`WeDetect-R+`)
A standalone reproduction and general-domain analysis of `WeDetect-Base` on MS COCO `val2017` (6 stress regimes + 20 strictly held-out unseen classes, `37.13 -> 40.66` mean AP) is provided as an extra deliverable in [`deliverables/extra_base_paper_reimplementation/`](deliverables/extra_base_paper_reimplementation/README_BASE_PAPER.md) (report PDF, slides PPTX, and summary; shared checkpoints, JSONs, and figures remain at top-level `checkpoints/`, `results/`, and `figures/`, runnable via [`notebooks/01_wedetect_rplus_colab.ipynb`](notebooks/01_wedetect_rplus_colab.ipynb)).

---

## 6. License & Attribution
- **Baseline Code License:** `src/baseline/wedetect_model.py` and `data/texts/` are adapted from [WeChatCV/WeDetect](https://github.com/WeChatCV/WeDetect), which is licensed under the **GNU General Public License v3.0 (GPL-v3)**. Accordingly, derivative baseline code in this repository is subject to GPL-v3 terms.
- **Datasets:** RF100 Construction Safety (`Francesco/construction-safety-gsnvb`) and `keremberke/construction-safety-object-detection` are used under **CC BY 4.0**.
- **Papers Cited:** Fu et al. (*WeDetect*, CVPR 2026); Robinson et al. (*RF-DETR*, ICLR 2026); Sun et al. (*SL-HOI*, CVPR 2026).
