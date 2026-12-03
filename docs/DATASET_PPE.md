# Factory Safety Monitoring (PPE & Hazard Detection) Dataset Documentation

## 1. Data Sources & Licensing
1. **Primary PPE Benchmark — Roboflow 100 (`RF100`) Construction Safety (`Francesco/construction-safety-gsnvb`)**:
   - **Source**: Hugging Face Hub (`https://huggingface.co/datasets/Francesco/construction-safety-gsnvb`), part of the Roboflow 100 multi-domain benchmark referenced in RF-DETR (ICLR 2026).
   - **License**: Creative Commons Attribution 4.0 (CC BY 4.0).
   - **Size & Format**: 1,206 images exported to COCO JSON format:
     - `train`: **997 images**, **6,385 boxes** (`helmet`: 2,116; `no-helmet`: 94; `no-vest`: 741; `person`: 2,361; `vest`: 1,073).
     - `eval` (combined official `validation` + `test`): **209 images**, **1,337 boxes** (`helmet`: 427; `no-helmet`: 35; `no-vest`: 150; `person`: 455; `vest`: 270).
     - `eval_small` (filtered subset of `eval`): **100 images**, **986 boxes** containing higher density of small objects (`area < 32x32 px`) or `>= 8` annotations per image.
   - **Class Imbalance Caveat**: `no-helmet` is severely underrepresented (**94 training boxes**, **35 evaluation boxes**), which limits statistical precision for that category. In addition, the official RF100 eval split includes a small number of non-industrial indoor images annotated with `no-helmet`/`no-vest` as negative PPE examples.

2. **Cross-Domain Zero-Shot Heavy Machinery Set (`keremberke/construction-safety-object-detection`)**:
   - **Source**: Hugging Face Hub (`https://huggingface.co/datasets/keremberke/construction-safety-object-detection`, `data/valid.zip` + `data/test.zip`, CC BY 4.0).
   - **27-vs-91 Image Filtering Explanation**: The raw `valid.zip` (57 images) and `test.zip` (34 images) splits contain 91 images in total across 17 construction classes. As implemented in `src/data/ppe_dataset.py` (`prepare_zero_shot_machinery_benchmark`), images without any labeled heavy-machinery annotations (`excavator`, `dump truck`, `truck`, `wheel loader`) are skipped (`if not anns: continue`), yielding **27 machinery-containing images** with **43 annotations**: `dump truck` (20), `wheel loader` (20), `excavator` (3), and `truck` (**0 ground-truth boxes**).
   - **Evaluation Caveat**: Because `truck` has zero ground-truth instances in this 27-image subset, its reported `0.0` AP in `results/ppe_ablation_results.json` is a no-ground-truth artifact and is excluded by `pycocotools` when computing the 3-class mean mAP. With only 27 images (and 3 excavator boxes), this set serves as a small sanity check on zero-shot open-vocabulary retention rather than a large-scale machinery benchmark.

## 2. Preprocessing & Augmentation
- **Baseline Preprocessing**: Aspect-ratio-preserving `letterbox` resize to `640x640` with gray padding `(114, 114, 114)` and RGB scaling to `[0, 1]`.
- **Training Augmentation (M2/M3 `PPE-Adapter`)**: Random horizontal flip (50% with bounding-box reflection) plus 40% probability of online synthetic corruptions (low-light, haze+blur, or occlusion+noise) passed through the 3-branch photometric pre-processor.
- **Inference Pre-Processing (M2/M3)**: Rule-based 3-branch pre-processor triggering only on low mean luminance (`< 55`), high dark-channel / low contrast (`dark_p10 > 78` and `std < 48`), or elevated Laplacian noise (`sigma > 9.0`). Clean images pass unchanged.

## 3. Evaluation Regimes
Synthetic stress transformations are deterministic (`seed = image_id + 2000`) via `src/data/corruptions.py`:
1. **Clean (`clean`)**: 209 unmodified held-out RF100 evaluation images.
2. **Small / Dense Site (`small_site`)**: 100-image subset of `eval` enriched for small PPE boxes and higher instance counts.
3. **Synthetic Low-Light (`low_light`)**: Gamma darkening (`gamma=2.7`, `gain=0.50`), cool tint, and Poisson-Gaussian sensor noise. Empirically, this regime caused only a minor relative drop for the baseline (`95.1%` retention).
4. **Synthetic Fog + Motion Blur (`fog_blur`)**: Koschmieder haze veil (`t=0.48`, `A=0.87`) plus an 11 px directional blur kernel. Empirically, this regime also caused only a minor relative drop for the baseline (`94.4%` retention).
5. **Synthetic Occlusion + Noise/JPEG (`occlusion_noise`)**: Three rectangular occluders covering roughly 12-18% of image area, additive Gaussian noise (`sigma=18`), and JPEG quality 22 compression. This was the only meaningfully stressful synthetic regime (`79.0%` baseline retention).

## 4. Ethical & Privacy Considerations
- Both RF100 Construction Safety and `keremberke` are publicly released under CC BY 4.0 and cited accordingly. Train and evaluation splits are strictly disjoint.
- Workplace safety CCTV deployments raise worker privacy concerns. The qualitative `Safe-HOI` HUD assigns only ephemeral, frame-local anonymous indices (`W1`, `W2`) and performs no facial recognition or identity tracking.
