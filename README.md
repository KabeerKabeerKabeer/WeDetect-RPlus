# WeDetect-SafePPE: Real-Time Open-Vocabulary Factory Safety Monitoring, PPE Compliance & Spatial Hazard Detection

**FAST-NUCES — Department of AI & DS | Computer Vision (Fall 2026) | Group G-09**

[![Open PPE Pipeline in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KabeerKabeerKabeer/WeDetect-RPlus/blob/main/notebooks/02_factory_safety_ppe_colab.ipynb)
&nbsp;
[![Open Extra Base-Paper Pipeline in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KabeerKabeerKabeer/WeDetect-RPlus/blob/main/notebooks/01_wedetect_rplus_colab.ipynb)

---

## Project Mission — Factory Safety Monitoring
Intelligent industrial video surveillance verifying **Personal Protective Equipment (PPE) compliance** (`helmet`, `no-helmet`, `vest`, `no-vest`, `person`) in real time while detecting hazardous events including **unauthorized personnel in exclusion zones** and **heavy machinery operating dangerously close to workers** (`excavator`, `dump truck`, `wheel loader`, `truck`, `forklift`, `crane`).

Our architecture unifies our three assigned 2026 research papers:
1. **WeDetect (Fu et al., CVPR 2026) — Core Baseline**: Fast non-fusion dual-tower retrieval detector (`ConvNeXt-Base` + `CSPRepBiFPAN` + `XLM-RoBERTa-Base`).
2. **SL-HOI (Sun et al., CVPR 2026) — Frozen-Foundation Adaptation & Safe-HOI**: Inspires our parameter-efficient `PPE-Adapter` (**2.64% trainable parameters, 97.36% frozen**) with Clean-Teacher OVD Distillation (preserving **99.3%** zero-shot heavy machinery detection!) + our **Safe-HOI** spatial interaction engine for worker PPE compliance, polygonal exclusion zones, and machinery proximity hazards.
3. **RF-DETR (Robinson et al., ICLR 2026) — Pareto CCTV Modes**: Motivates our **RF100 Construction Safety** benchmark + dual **Fast CCTV (10.4 FPS)** vs. **Full SA-WBF Audit** accuracy-latency Pareto operating points.

---

## Verified Factory Safety Results (Google Colab Tesla T4 GPU, Exact `pycocotools.COCOeval`)

### 1. Five-Regime Industrial CCTV Ablation (RF100 Construction Safety PPE)

| Model / Ablation Variant | Clean CCTV | Small / Distant | Night Low-Light | Dust / Fog+Blur | Occl. + Noise | **Mean (5 Reg.)** | **PPE Viol. F1** | Clean FPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Zero-Shot WeDetect (Native ZH)* | *27.15* | *26.13* | *27.46* | *26.96* | *22.15* | *25.97* | *1.2%* | *15.1* |
| **M0: Zero-Shot WeDetect (EN)** | 27.71 | 26.79 | 26.36 | 26.15 | 21.90 | **25.78** | **0.0%** | 15.5 |
| **M1: + CL-Bridge (Zero-Shot)** | 26.78 | 25.26 | 25.69 | 25.25 | 20.57 | **24.71** | 0.0% | 14.7 |
| **M2: WeDetect-SafePPE Fast (CCTV)** | **40.10** *(79.3 AP50)* | **38.47** *(80.0 AP50)* | **37.71** | **38.50** | **31.90** | **37.34** | 68.0% | **10.4** |
| **M3: WeDetect-SafePPE Full (+SA-WBF)** | 39.84 *(79.1 AP50)* | 38.24 *(79.8 AP50)* | **37.71** *(12.1 AP_s)* | 38.35 | 31.32 | **37.09** | **70.3%** | 2.8 |
| **Gain (WeDetect-SafePPE vs. Baseline EN)** | **+12.39 AP** *(+27.5 AP50)* | **+11.68 AP** *(+27.4 AP50)* | **+11.35 AP** *(3.1× AP_s)* | **+12.35 AP** *(+24.9 AP50)* | **+10.00 AP** *(+23.6 AP50)* | **+11.56 AP** | **+70.3%** | Pareto |

### 2. Per-Class PPE Compliance & Cross-Domain Zero-Shot Heavy Machinery Retention

| Metric (Clean AP@50 %) | `helmet` | `no-helmet` *(Violation!)* | `no-vest` *(Violation!)* | `person` | `vest` | **Unseen Heavy Machinery (`keremberke`)** |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline Zero-Shot WeDetect (EN)** | 92.68 | **0.10** | **0.19** | 83.10 | 82.61 | 52.14 *(45.37 AP)* |
| **WeDetect-SafePPE (Ours)** | **94.00** | **51.99** *(+51.9!)* | **74.55** *(+74.4!)* | **89.19** | **87.95** | **51.30** *(45.03 AP — 99.3% retained!)* |

![Factory Safety PPE Ablation](figures/ppe_fig2_ablation_regimes.png)

![Per-Class PPE & Zero-Shot Heavy Machinery Retention](figures/ppe_fig3_per_class_and_machinery.png)

![Industrial Surveillance HUD Before vs After](figures/ppe_fig5_surveillance_hud_grid.png)

---

## Complete Submission Deliverables

### Primary Topic Deliverables — Factory Safety Monitoring (PPE & Hazard Detection)
- **Final Project Report (PDF):** [`report/Factory_Safety_PPE_Final_Report.pdf`](report/Factory_Safety_PPE_Final_Report.pdf)
- **Final Presentation (15 Slides, PPTX):** [`presentation/Factory_Safety_PPE_Presentation.pptx`](presentation/Factory_Safety_PPE_Presentation.pptx)
- **Dataset & Stress-Test Documentation:** [`docs/DATASET_PPE.md`](docs/DATASET_PPE.md)
- **Trained Adapter Checkpoints:** [`checkpoints/ppe_adapter.pth`](checkpoints/ppe_adapter.pth) (11.3 MB) + [`checkpoints/cl_adapter.pth`](checkpoints/cl_adapter.pth) (2.4 MB)
- **Verified Metrics & 300-DPI Figures:** [`results/ppe_ablation_results.json`](results/ppe_ablation_results.json), [`results/ppe_training_history.json`](results/ppe_training_history.json), `figures/ppe_*.png`
- **Colab End-to-End Pipeline & Live Surveillance Gradio Demo:** [`notebooks/02_factory_safety_ppe_colab.ipynb`](notebooks/02_factory_safety_ppe_colab.ipynb) & [`src/demo/ppe_safety_app.py`](src/demo/ppe_safety_app.py)

### Extra Deliverable — Base Paper Reimplementation & Improvement on MS COCO (`WeDetect-R+`)
Archived completely inside [`deliverables/extra_base_paper_reimplementation/`](deliverables/extra_base_paper_reimplementation/README_BASE_PAPER.md):
- **Base-Paper Report (8-Page PDF):** [`deliverables/extra_base_paper_reimplementation/WeDetect_RPlus_BasePaper_Report.pdf`](deliverables/extra_base_paper_reimplementation/WeDetect_RPlus_BasePaper_Report.pdf)
- **Base-Paper Presentation (14-Slide PPTX):** [`deliverables/extra_base_paper_reimplementation/WeDetect_RPlus_BasePaper_Presentation.pptx`](deliverables/extra_base_paper_reimplementation/WeDetect_RPlus_BasePaper_Presentation.pptx)
- **Verified COCO StressBench Gains (6 Regimes + 20 Strict Zero-Shot Unseen Classes):** `37.13% → 40.66%` Mean AP (`+4.36` Clean EN, `+3.54` Unseen-20 Zero-Shot, `+5.83` Small/Crowd, `+4.11` Low-Light)
- **Colab Notebook:** [`notebooks/01_wedetect_rplus_colab.ipynb`](notebooks/01_wedetect_rplus_colab.ipynb)

---

## Citation & Attribution
- **Primary Paper:** Fu et al., *"WeDetect: Fast Open-Vocabulary Object Detection as Retrieval"*, CVPR 2026 (`WeChatCV/WeDetect`, GPL-v3).
- **Related Papers:** Robinson et al., *"RF-DETR: Neural Architecture Search for Real-Time Detection Transformers"*, ICLR 2026; Sun et al., *"Streamlined Open-Vocabulary Human-Object Interaction Detection (SL-HOI)"*, CVPR 2026.
- **Datasets:** Roboflow 100 Construction Safety (`Francesco/construction-safety-gsnvb`, CC BY 4.0) & `keremberke/construction-safety-object-detection` (CC BY 4.0).
