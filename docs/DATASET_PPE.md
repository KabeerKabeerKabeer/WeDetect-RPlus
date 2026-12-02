# Factory Safety Monitoring (PPE & Hazard Detection) Dataset Documentation

## 1. Data Sources & Licensing
1. **Primary PPE Compliance Benchmark — Roboflow 100 (`RF100`) Construction Safety (`Francesco/construction-safety-gsnvb`)**:
   - **Source**: Hugging Face Hub (`https://huggingface.co/datasets/Francesco/construction-safety-gsnvb`), part of the Roboflow 100 benchmark (also highlighted in our assigned paper **RF-DETR**, ICLR 2026).
   - **License**: Creative Commons Attribution 4.0 (CC BY 4.0).
   - **Size & Format**: 1,206 industrial/construction site images exported cleanly to COCO JSON format (`997` train images; `209` strictly held-out `validation + test` evaluation images).
   - **Categories (5 PPE & Compliance Classes)**:
     - `helmet` — Worker wearing safety hardhat (compliant head PPE)
     - `no-helmet` — Unprotected worker head (critical PPE violation)
     - `vest` — Worker wearing high-visibility safety vest (compliant torso PPE)
     - `no-vest` — Worker missing safety vest (PPE violation)
     - `person` — Full/partial worker localization (anchors Safe-HOI compliance, exclusion zone & machinery proximity reasoning)
2. **Cross-Domain Zero-Shot Heavy Machinery Retention Benchmark (`keremberke/construction-safety-object-detection`)**:
   - **Source**: Hugging Face Hub (`https://huggingface.co/datasets/keremberke/construction-safety-object-detection`, `valid.zip` + `test.zip`, CC BY 4.0).
   - **Purpose**: Strictly held-out cross-domain test set (**0% used during training**) evaluating whether our PPE-adapted open-vocabulary model retains zero-shot detection of unseen heavy machinery (`excavator`, `dump truck`, `truck`, `wheel loader`) without catastrophic forgetting.

## 2. Preprocessing & Augmentation Steps
- **Standard Preprocessing**: Aspect-ratio-preserving `letterbox` resize to `640×640` with gray padding `(114, 114, 114)` and RGB normalization to `[0, 1]`.
- **Training Augmentation (PPE-Adapter)**: Random horizontal flip (50% with bounding-box horizontal reflection) + 40% online industrial stress augmentations (random low-light night shifts, dust/steam haze + motion blur, scaffolding occlusion + CCTV noise) processed through our 3-Branch Physics Restorer.
- **Inference Restoration (`WeDetect-SafePPE`)**: Zero-clean-distortion 3-Branch Physics Restorer activating ONLY when degraded conditions are detected (`mean_lum < 55` for night shift; `dark_p10 > 78` & `std < 48` for industrial haze/dust; Immerkaer `noise_sigma > 9.0` for low-bitrate CCTV noise).

## 3. Curated Industrial Failure-Case & Stress-Test Scenarios
All stress transformations are deterministic (`seed = image_id + 2000`) via `src/data/corruptions.py`:
1. **Clean Factory CCTV (`clean`)**: 209 held-out RF100 images exposing baseline zero-shot logical negation blindness (`no-helmet`, `no-vest`) and English industrial prompt shift.
2. **Small / Distant PPE & Dense Site (`small_site`)**: Hard subset filtered from `eval` for tiny overhead helmets/vests (`area < 32×32 px`) and dense multi-worker scenes.
3. **Night-Shift / Dim Warehouse (`low_light`)**: Non-linear gamma exposure compression ($\gamma=2.7$, gain $0.50$), cool night tint, and signal-dependent Poisson-Gaussian sensor noise.
4. **Industrial Dust / Steam & Motion Blur (`fog_blur`)**: Koschmieder atmospheric scattering veil ($t=0.48, A=0.87$) + 11 px directional camera/worker motion blur.
5. **Scaffolding Occlusion & CCTV Compression (`occlusion_noise`)**: 3 structured foreground occluder rectangles + additive Gaussian noise ($\sigma=18$) + JPEG quality=22 artifacts.
6. **Cross-Domain Zero-Shot Heavy Machinery (`machinery_zs`)**: Disjoint `keremberke` site frames with heavy machinery (`excavator`, `dump truck`, `truck`, `wheel loader`) verifying zero catastrophic forgetting and Worker–Machinery proximity alerts.

## 4. Ethical, Privacy & Legal Considerations
- **Workplace Privacy-by-Design**: Factory video surveillance must protect worker dignity and comply with occupational privacy standards. Our `Safe-HOI` monitoring engine assigns strictly ephemeral, frame-local anonymous identifiers (`W1`, `W2`) and performs **no facial recognition or biometric tracking**.
- **Public Licensing & Integrity**: Both RF100 Construction Safety and `keremberke` are publicly released under CC BY 4.0 and properly cited. Train and evaluation splits are strictly disjoint with zero test leakage.
