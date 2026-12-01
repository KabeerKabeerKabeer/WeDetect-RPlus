# WeDetect-R+: Cross-Lingual, Corruption-Robust & Scale-Aware Open-Vocabulary Object Detection

**FAST-NUCES — Department of AI & DS | Computer Vision (Fall 2026) | Group G-09**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KabeerKabeerKabeer/WeDetect-RPlus/blob/main/notebooks/01_wedetect_rplus_colab.ipynb)

## Overview
This project reproduces and systematically stress-tests **WeDetect: Fast Open-Vocabulary Object Detection as Retrieval** (Fu et al., *CVPR 2026*, `arXiv:2512.12309`)—grounded alongside **RF-DETR** (*ICLR 2026*) and **SL-HOI** (*CVPR 2026*)—and introduces **WeDetect-R+**, a modular, parameter-efficient upgrade resolving four empirically verified baseline failure modes:

1. **Cross-Lingual Prompt Collapse (`CL-Adapter`)**: WeDetect's XLM-RoBERTa tower was predominantly fine-tuned on Chinese labels, degrading English open-vocabulary retrieval. Our lightweight Residual Cross-Lingual Alignment Adapter (~0.6M params) trained on leak-free LVIS + seen-COCO bilingual pairs with Cosine + Symmetric InfoNCE + Anchor Identity losses restores English detection and transfers **zero-shot** to 20 strictly held-out unseen categories with **0 ms runtime overhead**.
2. **Photometric & Environmental Robustness (`Vis-Adapter` + Adaptive Luminance Guard)**: Under low-light, fog/motion blur, and occlusion/noise, visual features drift off `BNContrastiveHead`'s clean running statistics. Our batch-invariant `GroupNorm + SE` zero-initialized FPN Residual Adapters (~0.31M params, <0.3% of WeDetect-Base) trained via **class-agnostic clean-teacher self-distillation** recover corrupted representations while mathematically preserving zero-shot open-vocabulary alignment.
3. **Small-Object Scale Collapse & Non-Fusion Cross-Class Hallucinations (`SA-WBF`)**: Batched `2×2` overlapping tiled retrieval fused via border-penalized Weighted Box Fusion (WBF) and text-embedding-guided Semantic Conflict Suppression boosts `AP_s` and dense-crowd recall while providing dual **Fast (single-pass)** and **Full (high-recall)** Accuracy-Latency Pareto operating points.

---

## Repository Structure
```text
WeDetect-RPlus/
├── configs/
│   └── experiment_config.yaml      # Deterministic seeds, split sizes, hyperparameters
├── data/texts/                     # Official COCO & LVIS bilingual vocabularies (from WeChatCV/WeDetect)
├── docs/
│   └── DATASET.md                  # Full dataset, split hygiene, and stress-test documentation
├── notebooks/
│   └── 01_wedetect_rplus_colab.ipynb # One-click Google Colab GPU end-to-end pipeline + Gradio demo
├── src/
│   ├── baseline/                   # Exact reproducible WeDetect (CVPR 2026) standalone PyTorch model
│   │   └── wedetect_model.py
│   ├── data/                       # COCO val2017 downloader, leak-free splits, physical corruptions
│   │   ├── corruptions.py
│   │   └── prepare_splits.py
│   ├── improved/                   # Our WeDetect-R+ modules (clearly separated from baseline)
│   │   ├── cl_adapter.py           # Module 1: Cross-Lingual Residual Alignment + Prompt Ensemble
│   │   ├── vis_adapter.py          # Module 2: Self-Distilled GroupNorm-SE FPN Adapter + Luminance Guard
│   │   └── sa_wbf.py               # Module 3: Scale-Aware Tiled Retrieval + WBF + Conflict Suppression
│   ├── evaluation/                 # Exact COCOeval benchmarking, ablations & 300-DPI figure plotting
│   │   ├── benchmark.py
│   │   └── plotting.py
│   └── demo/
│       └── app.py                  # Interactive Gradio side-by-side live demo (Baseline vs. WeDetect-R+)
├── run_all_experiments.py          # Single-command reproducible pipeline (train + eval + plots)
├── checkpoints/                    # Compact trained WeDetect-R+ adapters (`cl_adapter.pth`, `vis_adapter.pth`)
├── results/                        # Full JSON metrics, ablation tables & training logs
├── figures/                        # Publication-grade 300-DPI plots & before/after visual comparisons
├── report/                         # Final research article report (PDF)
└── presentation/                   # Final 10-15 min PowerPoint deck (PPTX)
```

---

## Quick Start (Google Colab GPU — Recommended)
1. Click the **Open in Colab** badge above (or open `notebooks/01_wedetect_rplus_colab.ipynb` in Google Colab).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells to automatically download COCO `val2017` and official `fushh7/WeDetect` (`wedetect_base.pth`), train both lightweight adapters, execute all 6 stress-test evaluations + ablations, generate figures, and launch the live Gradio demo!

## CLI Usage
```bash
pip install -r requirements.txt

# Run the complete baseline + training + ablation + plotting pipeline
python run_all_experiments.py

# Launch interactive side-by-side live demo (requires checkpoints/wedetect_base.pth + trained adapters)
python -m src.demo.app
```

---

## Citation & Attribution
- **Baseline Model**: Adapted from [WeChatCV/WeDetect](https://github.com/WeChatCV/WeDetect) (GPL-v3) — Fu et al., *"WeDetect: Fast Open-Vocabulary Object Detection as Retrieval"*, CVPR 2026 (`arXiv:2512.12309`).
- **Related Literature**: Robinson et al., *"RF-DETR: Neural Architecture Search for Real-Time Detection Transformers"*, ICLR 2026; Sun et al., *"Streamlined Open-Vocabulary Human-Object Interaction Detection (SL-HOI)"*, CVPR 2026.
