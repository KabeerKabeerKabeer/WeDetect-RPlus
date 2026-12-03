# Live Demonstration & Viva Defense Script (`WeDetect-SafePPE`)

## 1. Before/After Figures to Present (Existing Verified Images)
All five comparisons below were generated directly from the Colab T4 evaluation run (`figures/`):

1. **Clean CCTV — `figures/ppe_hud_clean.png`**:
   - *What to point out:* Baseline WeDetect (left) detects 0 workers and 0 `no-helmet`/`no-vest` violations; WeDetect-SafePPE (right) detects the missing-PPE violation classes (`no-helmet`, `no-vest`) and populates the qualitative Safe-HOI HUD.
   - *Note:* RF100's official eval split contains a few indoor non-factory scenes as negative PPE examples; mention transparently that this image is directly from RF100's eval split.
2. **Synthetic Low-Light — `figures/ppe_hud_low_light.png`**:
   - *What to point out:* Construction crew standing near a yellow vehicle in darkened conditions. Baseline detects only 3 helmets and misses all workers and `no-vest` violations; SafePPE detects 7 workers, 8 helmets, 8 `no-vest` violations, and triggers the qualitative exclusion-zone polygon overlay.
3. **Synthetic Fog + Motion Blur — `figures/ppe_hud_fog_blur.png`**:
   - *What to point out:* Baseline produces 0 detections under haze and blur; SafePPE recovers workers and missing-PPE boxes.
4. **Synthetic Occlusion + Noise/JPEG — `figures/ppe_hud_occlusion_noise.png`** *(Most stressful synthetic regime)*:
   - *What to point out:* Real construction site with occluder blocks and heavy sensor noise. Baseline misses all 6 workers and all PPE (0 detections). SafePPE marks the compliant worker on the right (`W1: OK` with `helmet 0.41` and `vest 0.71`) and flags the 5 workers without vests on the left (`NO-VEST`).
5. **Cross-Domain Zero-Shot Heavy Machinery — `figures/ppe_hud_machinery_hazard.png`**:
   - *What to point out:* Unseen `keremberke` site image (never used in training). Both Baseline and SafePPE detect the heavy machinery (`dump truck`, `wheel loader`) zero-shot, illustrating that frozen-backbone adaptation with OVD distillation preserves open-vocabulary machinery retrieval.

---

## 2. Live Gradio Demo Flow (`notebooks/02_factory_safety_ppe_colab.ipynb`)
1. Open `notebooks/02_factory_safety_ppe_colab.ipynb` in Google Colab (T4 GPU).
2. Run **Cell 1** (clone repo with saved `checkpoints/ppe_adapter.pth` and `checkpoints/cl_adapter.pth`), **Cell 2** (install packages), and uncomment/run **Cell 6** (`build_ppe_demo().launch(share=True)`).
3. Upload a construction/factory photo, test switching between `clean` and `occlusion_noise`, and show that typing arbitrary machinery prompts (`excavator, dump truck, wheel loader, forklift`) works in the same forward pass as PPE compliance.

---

## 3. Prepared Honest Answers to Tough Viva Questions

### Q1: "Isn't this just fine-tuning?"
**Honest answer:** Yes — most of the `+11.55` mean AP gain (`M2` Fast vs. `M0` Baseline EN) comes from supervised domain adaptation on the 997 labeled RF100 PPE images, specifically teaching the detector the two absence classes (`no-helmet` AP@50 `0.10 -> 51.09`, `no-vest` AP@50 `0.19 -> 74.55`) that zero-shot WeDetect cannot represent. The specific engineering contribution beyond plain fine-tuning is freezing 97.36% of WeDetect-Base (`ConvNeXt` + `CSPRepBiFPAN` + base BN stats) and adding clean-teacher 768-D embedding distillation (`L_ovd`) so the model learns PPE violations without losing open-vocabulary detection of unseen heavy machinery (`45.37 -> 45.03` mAP on the 27-image `keremberke` check).

### Q2: "Why did you not include a plain fine-tuned baseline (e.g., standard YOLOv8 or un-distilled WeDetect fine-tuning)?"
**Honest answer:** That is a real limitation of our current evaluation, and we list it explicitly in Limitations and Future Work. With our compute/time budget, we focused on comparing against the zero-shot WeDetect baseline (`M0-EN` and `M0-ZH`) and measuring open-vocabulary retention. A plain fine-tuned closed-set detector (or WeDetect fine-tuned without `L_ovd`) would isolate how much PPE AP is traded for OVD retention and whether distillation is strictly necessary to prevent forgetting.

### Q3: "`no-helmet` only has n=35 evaluation instances (and 94 in training). How reliable is that number?"
**Honest answer:** It has high variance and should be interpreted cautiously. We evaluated a single training seed (`seed=42`) without bootstrap confidence intervals. The qualitative jump from `0.10` AP@50 (`0.0` Violation F1) to `51.09-51.99` AP@50 (`68.0-70.3` Violation F1) is clearly real, but the exact point estimate on `no-helmet` (`~51-52` AP@50) could shift by several points on a larger test set. Training and evaluating on a larger PPE benchmark such as SH17 (8,099 images) is direct future work.

### Q4: "Where is Safe-HOI quantitatively evaluated?"
**Honest answer:** It is not quantitatively evaluated as a full HOI benchmark. Neither RF100 nor `keremberke` provides ground-truth exclusion-zone polygons or 3D worker-to-machinery clearance distances. In our report and slides, we explicitly label `Safe-HOI` (exclusion zone intrusion and machinery proximity) as a qualitative demonstration built on top of our detections. The only safety-level quantitative metric we report is **PPE Violation F1**, which strictly evaluates bounding-box detection of `no-helmet` and `no-vest` against RF100 ground truth.

### Q5: "Why did `M1 (CL-Bridge)` hurt PPE mAP (`27.71 -> 26.78`, `-1.07` mean AP)?"
**Honest answer:** `CL-Bridge` helped on general MS COCO nouns (`+3.41` clean AP in our extra COCO deliverable), where the bottleneck was English-vs-Chinese noun alignment. On RF100 PPE, baseline English (`27.71`) already matched native Chinese (`27.15`), so there was little cross-lingual gap to fix. Meanwhile, replacing `"vest"` with the longer phrase `"high visibility safety vest"` shifted the text embedding away from WeDetect's bare-noun pretraining distribution (`vest` AP@50 dropped `82.61 -> 71.13`), and prompt translation cannot fix missing-PPE absence classes (`no-helmet`, `no-vest`). We kept `M1` in the ablation table as an honest negative result showing why domain adaptation (`M2`) was necessary.
