# Dataset & Stress-Test Benchmark Documentation (`WeDetect-StressBench`)

## 1. Data Sources & Licensing
- **Primary Visual Dataset**: **MS COCO 2017 Validation Set** (`val2017`, 5,000 natural images across 80 object categories with bounding-box annotations `instances_val2017.json`), licensed under Creative Commons Attribution 4.0 (CC BY 4.0).
  - Source: [https://cocodataset.org/](https://cocodataset.org/)
- **Bilingual Open-Vocabulary Concept Corpus**: **LVIS v1 (1,203 categories)** & **COCO (80 categories)** aligned English/Chinese category vocabularies from the official `WeChatCV/WeDetect` repository (`data/texts/`).
  - Source: [https://github.com/WeChatCV/WeDetect](https://github.com/WeChatCV/WeDetect) (GPL-v3) & [https://www.lvisdataset.org/](https://www.lvisdataset.org/).

## 2. Dataset Size, Format & Strictly Leak-Free Partitioning
All splits are generated deterministically (`seed=42`) by `src/data/prepare_splits.py` and recorded in `data/splits/splits_manifest.json` in standard COCO JSON format (`images`, `annotations`, `categories`):

| Split | Images | Role | Leakage Guarantee |
|---|---:|---|---|
| `train_adapt` | 800 | Self-distilled training of `Vis-Adapter` | **0% image overlap** with any evaluation split |
| `eval_clean` | 500 | Stratified standard evaluation across all 80 COCO classes (minimum 4 images per rare class) | Disjoint from `train_adapt` |
| `eval_unseen20` | 500 (20 held-out classes) | Strict **Zero-Shot Open-Vocabulary** test (`bicycle`, `airplane`, `truck`, `fire hydrant`, `stop sign`, `bird`, `horse`, `elephant`, `zebra`, `umbrella`, `frisbee`, `baseball bat`, `tennis racket`, `wine glass`, `banana`, `carrot`, `cake`, `laptop`, `refrigerator`, `teddy bear`) | **Excluded** from both COCO and LVIS bilingual pairs via exact + token/substring filtering |
| `eval_small_crowd` | 250 | Hard small-object & dense-crowd subset (`>=3` small GT boxes with `area < 32×32 px` OR `>=10` GT instances) | Disjoint from `train_adapt` |

## 3. Preprocessing Pipeline
1. **Standard WeDetect Baseline Preprocessing**: Aspect-ratio-preserving `letterbox` resize to `640×640` with gray padding `(114, 114, 114)` and RGB pixel scaling `[0, 1]`.
2. **WeDetect-R+ Adaptive Luminance Guard**: Lightweight pre-check on mean perceived luminance ($\mu = 0.299R + 0.587G + 0.114B$). Well-lit images ($\mu \ge 55$) pass through untouched; severely underexposed images ($\mu < 55$) receive adaptive gamma lifting, gentle LAB-space CLAHE (`clipLimit=2.2`), and edge-preserving bilateral denoising.

## 4. Curated Failure-Case & Stress-Test Scenarios
Every corruption is deterministic per `(image_id, regime)` seed (`src/data/corruptions.py`) so baseline and improved models are scored on pixel-identical inputs:
1. **S1 — Cross-Lingual English Prompt Shift (`clean_en`)**: Standard English COCO prompts queried directly against WeDetect's Chinese-dominant XLM-RoBERTa text tower.
2. **S2 — Strict Zero-Shot Unseen Open-Vocabulary (`unseen20_en`)**: 20 held-out English categories never seen during `CL-Adapter` training.
3. **S3 — Small-Object & Dense Crowd (`small_crowd_en`)**: High instance count and sub-`32×32 px` targets exposing WeDetect's stride-8 640×640 bottleneck.
4. **S4 — Low-Light / Night Sensor Degradation (`low_light_en`)**: Exposure compression ($\gamma=2.7$, gain $0.50$), cool night cast, and signal-dependent Poisson shot + Gaussian read noise.
5. **S5 — Atmospheric Fog / Haze & Motion Blur (`fog_blur_en`)**: Koschmieder atmospheric scattering veil ($t=0.48, A=0.87$) combined with an 11 px directional motion-blur kernel.
6. **S6 — Structured Occlusion & Heavy Compression/Noise (`occlusion_noise_en`)**: 3 rectangular foreground occluders (~12–18% area) + Gaussian sensor noise ($\sigma=18$) + JPEG quality=22 artifacts.

## 5. Ethical & Legal Considerations
- **Dataset Privacy & Consent**: MS COCO 2017 consists of publicly licensed Flickr images under CC BY 4.0; no personally identifiable private data was scraped or collected.
- **Bias & Fairness**: Evaluating cross-lingual English vs. Chinese performance directly surfaces geographic/linguistic accessibility bias in open-vocabulary vision-language models, and `CL-Adapter` mitigates this inequity without degrading native Chinese accuracy.
- **Academic Integrity**: All splits enforce strict train/test and seen/unseen separation; no test labels or test images are used during training, and all results are generated reproducibly via `pycocotools.COCOeval`.
