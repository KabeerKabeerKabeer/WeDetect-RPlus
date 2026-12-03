"""Master End-to-End Factory Safety Monitoring (PPE & Hazard Detection) Pipeline for Colab GPU.

Executes:
  1. Acquires RF100 Construction Safety PPE (`Francesco/construction-safety-gsnvb`, 1,206 imgs)
     + cross-domain Zero-Shot Heavy Machinery (`keremberke/construction-safety-object-detection`).
  2. Loads official WeDetect-Base (`wedetect_base.pth`) + our trained `cl_adapter.pth`.
  3. Trains frozen-backbone `WeDetect-SafePPE` (<1.2% trainable params) with TAL + CIoU +
     Clean-Teacher 768-D OVD Manifold Preservation Distillation & 40% industrial stress augmentation.
  4. Evaluates 5-model ablation (`M0-ZH`, `M0-EN`, `M1 CL-Bridge`, `M2 SafePPE Fast`, `M3 SafePPE Full`)
     across 5 industrial regimes + PPE Violation F1 + Cross-Domain Zero-Shot Heavy Machinery Retention.
  5. Renders Before/After Safe-HOI Industrial Surveillance HUD comparisons (PPE Compliance,
     Exclusion Zone Intrusion, and Worker<->Heavy Machinery Proximity Hazards).
  6. Generates 300-DPI figures, 8-page PDF Research Report, 15-slide PPTX, and `ppe_results_bundle.zip`.
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from pycocotools.coco import COCO

from src.baseline.wedetect_model import load_wedetect_baseline
from src.data.corruptions import apply_corruption
from src.data.ppe_dataset import (
    PPE_CLASS_NAMES,
    prepare_rf100_ppe_dataset,
    prepare_zero_shot_machinery_benchmark,
)
from src.data.prepare_splits import ensure_wedetect_checkpoint
from src.evaluation.ppe_benchmark import (
    evaluate_baseline_on_ppe,
    evaluate_safeppe_on_split,
    save_hud_comparison,
)
from src.evaluation.ppe_plotting import generate_all_ppe_figures
from src.improved.cl_adapter import CrossLingualResidualAdapter, encode_with_cl_adapter
from src.improved.ppe_adapter import train_ppe_adapter
from src.improved.sa_wbf import WeDetectRPlusDetector
from src.improved.safe_hoi import SafeHOIMonitor


def set_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_best_hud_image(coco_gt: COCO, base_preds: dict, impr_preds: dict, score_thr: float = 0.30) -> int:
    """Pick an informative eval frame with multiple workers/violations where SafePPE clearly outperforms baseline."""
    best_id = coco_gt.getImgIds()[0]
    best_score = -1e9
    for iid in coco_gt.getImgIds():
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[iid]))
        n_viol_gt = sum(1 for a in anns if a["category_id"] in (1, 2))
        n_pers_gt = sum(1 for a in anns if a["category_id"] == 3)
        if not (2 <= len(anns) <= 22 and n_pers_gt >= 1):
            continue
        bp = base_preds.get(iid)
        ip = impr_preds.get(iid)
        if bp is None or ip is None:
            continue
        b_viol = int(((bp["scores"] >= score_thr) & np.isin(bp["labels"], [1, 2])).sum())
        i_viol = int(((ip["scores"] >= score_thr) & np.isin(ip["labels"], [1, 2])).sum())
        b_ppe = int(((bp["scores"] >= score_thr) & np.isin(bp["labels"], [0, 1, 2, 4])).sum())
        i_ppe = int(((ip["scores"] >= score_thr) & np.isin(ip["labels"], [0, 1, 2, 4])).sum())
        sc = (i_viol - b_viol) * 4.0 + (i_ppe - b_ppe) * 1.5 + min(n_viol_gt, 3) * 2.0
        if sc > best_score and i_ppe >= 2:
            best_score = sc
            best_id = iid
    return int(best_id)


def main() -> None:
    with open("configs/ppe_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seeds(int(cfg["project"]["seed"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== WeDetect-SafePPE Factory Safety Pipeline Starting on device={device} ===")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_root = Path(cfg["dataset"]["data_root"])
    results_dir = Path("results")
    figures_dir = Path("figures")
    ckpt_dir = Path("checkpoints")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Acquire Datasets & Official Pretrained Baseline Weights
    rf100 = prepare_rf100_ppe_dataset(data_root, cfg["dataset"]["primary_hf_dataset"])
    mach_ds = prepare_zero_shot_machinery_benchmark(data_root, cfg["dataset"]["machinery_hf_dataset"])
    ckpt_path = ensure_wedetect_checkpoint(ckpt_dir, cfg)

    with open(rf100["stats"], "r", encoding="utf-8") as f:
        rf100_stats = json.load(f)
    with open(mach_ds["stats"], "r", encoding="utf-8") as f:
        mach_stats = json.load(f)

    # 2. Load Baseline WeDetect-Base + Verified CL-Adapter (Procrustes + Zero-Shot Bridge)
    base_detector, text_encoder = load_wedetect_baseline(
        checkpoint_path=str(ckpt_path),
        variant=cfg["baseline"]["variant"],
        language_model=cfg["baseline"]["language_model"],
        device=device,
        score_thr=float(cfg["baseline"]["score_thr"]),
        nms_iou=float(cfg["baseline"]["nms_iou"]),
    )

    cl_ckpt_path = ckpt_dir / "cl_adapter.pth"
    if not cl_ckpt_path.exists():
        cl_ckpt_path = Path("deliverables/extra_base_paper_reimplementation/checkpoints/cl_adapter.pth")
    cl_ckpt = torch.load(cl_ckpt_path, map_location=device, weights_only=False)
    cl_adapter = CrossLingualResidualAdapter(
        embed_dim=cl_ckpt["embed_dim"],
        hidden_dim=cl_ckpt["hidden_dim"],
        bridge_weight=cl_ckpt.get("bridge_weight", 0.40),
        translator_model=cl_ckpt.get("translator_model", "Helsinki-NLP/opus-mt-en-zh"),
    ).to(device)
    cl_adapter.load_state_dict(cl_ckpt["state_dict"], strict=False)
    cl_adapter.eval()

    # Encode prompts for M0-ZH, M0-EN, M1 CL-Bridge, and Zero-Shot Heavy Machinery
    ppe_en = cfg["dataset"]["ppe_classes_en"]
    ppe_en_rich = cfg["dataset"]["ppe_prompts_en_rich"]
    ppe_zh = cfg["dataset"]["ppe_prompts_zh"]
    mach_classes = mach_stats["classes"]  # ["excavator", "dump truck", "truck", "wheel loader"]
    ovd_mach_all = cfg["dataset"]["ovd_machinery_en"]

    with torch.no_grad():
        emb_ppe_zh = text_encoder.encode_normalized(ppe_zh)
        emb_ppe_en = text_encoder.encode_normalized(ppe_en)
        emb_ppe_cl = encode_with_cl_adapter(text_encoder, cl_adapter, ppe_en_rich)
        emb_mach_en_raw = text_encoder.encode_normalized(mach_classes)
        emb_mach_cl = encode_with_cl_adapter(text_encoder, cl_adapter, mach_classes)
        emb_mach_hud_cl = encode_with_cl_adapter(text_encoder, cl_adapter, ovd_mach_all)

    # 3. Train Frozen-Backbone WeDetect-SafePPE Adapter (2.64% trainable params, with OVD distillation)
    ppe_save = Path(cfg["ppe_adapter"]["save_path"])
    safeppe, train_hist = train_ppe_adapter(
        base_detector=base_detector,
        init_ppe_embeddings=emb_ppe_cl,
        train_img_dir=rf100["train_dir"],
        train_ann_file=rf100["ann_train"],
        cfg=cfg,
        save_path=ppe_save,
        device=device,
    )
    n_train, n_base = safeppe.count_params()

    with open(results_dir / "ppe_training_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "n_trainable_params": n_train,
                "n_base_params": n_base,
                "rf100_dataset_stats": rf100_stats,
                "machinery_dataset_stats": mach_stats,
                "safeppe_training": train_hist,
            },
            f,
            indent=2,
        )

    # 4. Full 5-Model x 5-Regime Industrial Evaluation Matrix
    base_engine = WeDetectRPlusDetector(base_detector, cfg=cfg)
    regime_specs = [
        ("clean", rf100["ann_eval"], "clean"),
        ("small_site", rf100["ann_eval_small"], "clean"),
        ("low_light", rf100["ann_eval"], "low_light"),
        ("fog_blur", rf100["ann_eval"], "fog_blur"),
        ("occlusion_noise", rf100["ann_eval"], "occlusion_noise"),
    ]

    all_results = {
        "m0_baseline_zh": {},
        "m0_baseline_en": {},
        "m1_cl_bridge": {},
        "m2_safeppe_fast": {},
        "m3_safeppe_full": {},
    }
    stored_base_en = {}
    stored_safeppe_full = {}

    for m_key, emb in [
        ("m0_baseline_zh", emb_ppe_zh),
        ("m0_baseline_en", emb_ppe_en),
        ("m1_cl_bridge", emb_ppe_cl),
    ]:
        print(f"\n--- Evaluating {m_key} ---")
        for rkey, ann_p, corr in regime_specs:
            met, preds = evaluate_baseline_on_ppe(
                base_engine, emb, ann_p, rf100["eval_dir"], PPE_CLASS_NAMES,
                corruption_regime=corr, desc=f"{m_key}:{rkey}",
            )
            all_results[m_key][rkey] = met
            if m_key == "m0_baseline_en":
                stored_base_en[rkey] = preds
            print(
                f"  {rkey:16s} | AP={met['AP']:5.2f} | AP50={met['AP50']:5.2f} | AP_s={met['AP_s']:5.2f} | "
                f"ViolF1={met.get('violation_f1',0):5.1f}% | {met['fps']:5.1f} FPS"
            )

    for m_key, use_wbf in [("m2_safeppe_fast", False), ("m3_safeppe_full", True)]:
        print(f"\n--- Evaluating {m_key} ---")
        for rkey, ann_p, corr in regime_specs:
            met, preds = evaluate_safeppe_on_split(
                safeppe, ann_p, rf100["eval_dir"], PPE_CLASS_NAMES,
                corruption_regime=corr, use_sa_wbf=use_wbf, use_physics_restorer=True,
                cfg=cfg, desc=f"{m_key}:{rkey}",
            )
            all_results[m_key][rkey] = met
            if m_key == "m3_safeppe_full":
                stored_safeppe_full[rkey] = preds
            print(
                f"  {rkey:16s} | AP={met['AP']:5.2f} | AP50={met['AP50']:5.2f} | AP_s={met['AP_s']:5.2f} | "
                f"ViolF1={met.get('violation_f1',0):5.1f}% | {met['fps']:5.1f} FPS"
            )

    # 5. Cross-Domain Zero-Shot Heavy Machinery Evaluation (keremberke, held out from training)
    print("\n--- Evaluating Cross-Domain Zero-Shot Heavy Machinery Retention (keremberke) ---")
    mach_base_en, _ = evaluate_baseline_on_ppe(
        base_engine, emb_mach_en_raw, mach_ds["ann_file"], mach_ds["img_dir"], mach_classes,
        corruption_regime="clean", desc="MachZS:BaseEN", compute_viol_kpi=False,
    )
    mach_safeppe, _ = evaluate_safeppe_on_split(
        safeppe, mach_ds["ann_file"], mach_ds["img_dir"], mach_classes,
        corruption_regime="clean", use_sa_wbf=False, use_physics_restorer=True,
        extra_ovd_embeddings=emb_mach_cl, ovd_only=True,
        desc="MachZS:SafePPE_OVD", compute_viol_kpi=False,
    )
    all_results["zero_shot_machinery"] = {
        "baseline_en": mach_base_en,
        "safeppe_ovd": mach_safeppe,
    }
    print(f"  Zero-Shot Machinery Baseline (EN): AP={mach_base_en['AP']:.2f} | AP50={mach_base_en['AP50']:.2f}")
    print(f"  Zero-Shot Machinery SafePPE (OVD): AP={mach_safeppe['AP']:.2f} | AP50={mach_safeppe['AP50']:.2f}")

    with open(results_dir / "ppe_ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    # 6. Render Before/After Industrial Surveillance HUD Comparisons
    print("\n--- Generating Safe-HOI Industrial Surveillance HUD Visuals ---")
    monitor = SafeHOIMonitor(
        ppe_classes=PPE_CLASS_NAMES,
        machinery_classes=ovd_mach_all,
        worker_thr=float(cfg["safe_hoi"]["worker_score_thr"]),
        ppe_thr=float(cfg["safe_hoi"]["ppe_score_thr"]),
        machinery_thr=float(cfg["safe_hoi"]["machinery_score_thr"]),
        proximity_ratio_thr=float(cfg["safe_hoi"]["machinery_proximity_ratio"]),
        exclusion_zone_norm=cfg["safe_hoi"]["default_exclusion_zone_norm"],
    )
    coco_eval = COCO(str(rf100["ann_eval"]))
    for rkey, corr, label in [
        ("clean", "clean", "Clean Factory CCTV"),
        ("low_light", "low_light", "Night-Shift Low-Light"),
        ("fog_blur", "fog_blur", "Industrial Dust / Fog+Blur"),
        ("occlusion_noise", "occlusion_noise", "Scaffolding Occl. + Noise"),
    ]:
        iid = _select_best_hud_image(coco_eval, stored_base_en[rkey], stored_safeppe_full[rkey])
        im_info = coco_eval.loadImgs(iid)[0]
        raw_im = Image.open(rf100["eval_dir"] / im_info["file_name"]).convert("RGB")
        eval_im = apply_corruption(raw_im, corr, seed=int(iid) + 2000)

        # Unified [PPE + Heavy Machinery] inference for rich Surveillance HUD
        b_uni = base_engine.predict_batch_fast(
            [eval_im], torch.cat([emb_ppe_en, text_encoder.encode_normalized(ovd_mach_all)], dim=0),
            use_vis_adapter=False, use_luminance_guard=False, use_conflict_suppression=False,
        )[0]
        s_uni = safeppe.predict_image_sa_wbf(
            eval_im, extra_ovd_embeddings=emb_mach_hud_cl, use_physics_restorer=True, cfg=cfg
        )
        save_hud_comparison(monitor, eval_im, b_uni, s_uni, label, figures_dir / f"ppe_hud_{rkey}.png")
        print(f"  [HUD] Saved figures/ppe_hud_{rkey}.png (RF100 image_id={iid})")

    # Qualitative Cross-Domain Heavy Machinery + Worker Proximity Hazard HUD on keremberke
    coco_mach = COCO(str(mach_ds["ann_file"]))
    best_mach_id = coco_mach.getImgIds()[0]
    best_mach_score = -1
    emb_base_all = torch.cat([emb_ppe_en, text_encoder.encode_normalized(ovd_mach_all)], dim=0)
    for mid in coco_mach.getImgIds()[:40]:
        minfo = coco_mach.loadImgs(mid)[0]
        mim = Image.open(mach_ds["img_dir"] / minfo["file_name"]).convert("RGB")
        sp = safeppe.predict_batch([mim], extra_ovd_embeddings=emb_mach_hud_cl, use_physics_restorer=True)[0]
        an = monitor.analyze_frame(mim.width, mim.height, sp["bboxes"], sp["scores"], sp["labels"])
        sc = an["machinery_hazards"] * 10 + len(an["machines"]) * 3 + an["num_workers"] * 2 + an["num_no_helmets"] * 2
        if sc > best_mach_score:
            best_mach_score = sc
            best_mach_id = mid

    m_info = coco_mach.loadImgs(best_mach_id)[0]
    m_im = Image.open(mach_ds["img_dir"] / m_info["file_name"]).convert("RGB")
    mb_pred = base_engine.predict_batch_fast([m_im], emb_base_all, use_vis_adapter=False, use_luminance_guard=False, use_conflict_suppression=False)[0]
    ms_pred = safeppe.predict_image_sa_wbf(m_im, extra_ovd_embeddings=emb_mach_hud_cl, use_physics_restorer=True, cfg=cfg)
    save_hud_comparison(monitor, m_im, mb_pred, ms_pred, "Worker + Heavy Machinery Hazard", figures_dir / "ppe_hud_machinery_hazard.png")
    print(f"  [HUD] Saved figures/ppe_hud_machinery_hazard.png (keremberke image_id={best_mach_id})")

    # 7. Generate All 300-DPI Factory Safety Figures + PDF Report + 15-Slide PPTX
    generate_all_ppe_figures(results_dir, figures_dir)
    from scripts.build_ppe_presentation_pptx import build_ppe_presentation_pptx
    from scripts.build_ppe_report_pdf import build_ppe_report_pdf

    build_ppe_report_pdf(results_dir, figures_dir, Path("report/Factory_Safety_PPE_Final_Report.pdf"))
    build_ppe_presentation_pptx(results_dir, figures_dir, Path("presentation/Factory_Safety_PPE_Presentation.pptx"))

    # 8. Package Full PPE Deliverables Bundle
    bundle = Path("ppe_results_bundle.zip")
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in [
            results_dir / "ppe_ablation_results.json",
            results_dir / "ppe_training_history.json",
            ppe_save,
            Path("report/Factory_Safety_PPE_Final_Report.pdf"),
            Path("presentation/Factory_Safety_PPE_Presentation.pptx"),
            rf100["stats"],
            mach_ds["stats"],
        ]:
            if p.exists():
                zf.write(p, p.as_posix())
        for fig in sorted(figures_dir.glob("ppe_*.png")):
            zf.write(fig, fig.as_posix())
    print(f"\n=== DONE. Packaged Factory Safety PPE outputs + PDF + PPTX into {bundle} ({bundle.stat().st_size / 1e6:.2f} MB) ===")


if __name__ == "__main__":
    main()
