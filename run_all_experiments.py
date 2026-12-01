"""Master End-to-End Pipeline for WeDetect-R+ (designed for Google Colab GPU execution).

Executes:
  1. COCO val2017 & WeDetect-Base checkpoint acquisition + strictly disjoint split curation.
  2. Leak-free bilingual training of CL-Adapter (LVIS + 60 seen COCO; 20 unseen classes held out).
  3. Class-agnostic self-distilled training of Vis-Adapter on 800 disjoint images.
  4. Full quantitative evaluation & ablation across 6 real-world failure regimes + native ZH ref.
  5. Qualitative Before/After visualization across every failure regime + 300-DPI figures.
  6. Exports all metrics, figures, and compact adapter checkpoints into `colab_results_bundle.zip`.
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from pycocotools.coco import COCO

from src.baseline.wedetect_model import COCO_CLASSES_EN, COCO_CLASSES_ZH, load_wedetect_baseline
from src.data.corruptions import apply_corruption
from src.data.prepare_splits import (
    build_disjoint_splits,
    build_leakfree_bilingual_pairs,
    ensure_coco_val2017,
    ensure_wedetect_checkpoint,
)
from src.evaluation.benchmark import (
    evaluate_cached_preds_coco,
    evaluate_detector_on_split,
    save_before_after_comparison,
    select_informative_visual_id,
)
from src.evaluation.plotting import generate_all_figures
from src.improved.cl_adapter import encode_with_cl_adapter, train_cl_adapter
from src.improved.sa_wbf import WeDetectRPlusDetector
from src.improved.vis_adapter import train_vis_adapter


def set_all_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    with open("configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_all_seeds(int(cfg["project"]["seed"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== WeDetect-R+ Pipeline Starting on device={device} ===")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    data_root = Path(cfg["dataset"]["data_root"])
    splits_dir = Path("data/splits")
    results_dir = Path("results")
    figures_dir = Path("figures")
    ckpt_dir = Path("checkpoints")
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data & Pretrained Baseline Acquisition
    img_dir, ann_file = ensure_coco_val2017(data_root, cfg)
    ckpt_path = ensure_wedetect_checkpoint(ckpt_dir, cfg)
    manifest = build_disjoint_splits(ann_file, splits_dir, cfg)
    bilingual_pairs, bilingual_meta = build_leakfree_bilingual_pairs(
        Path("data/texts"), manifest["unseen_coco_indices"]
    )
    print("[Bilingual Hygiene]", json.dumps(bilingual_meta, indent=2))

    # Load Baseline WeDetect-Base
    base_detector, text_encoder = load_wedetect_baseline(
        checkpoint_path=str(ckpt_path),
        variant=cfg["baseline"]["variant"],
        language_model=cfg["baseline"]["language_model"],
        device=device,
        score_thr=float(cfg["baseline"]["score_thr"]),
        nms_iou=float(cfg["baseline"]["nms_iou"]),
    )

    # 2. Train Module 1: CL-Adapter (Cross-Lingual Residual Alignment)
    cl_save = Path(cfg["cl_adapter"]["save_path"])
    cl_adapter, cl_history = train_cl_adapter(text_encoder, bilingual_pairs, cfg, cl_save, device=device)

    # Verify zero-shot cosine improvement on the 20 strictly held-out unseen COCO classes!
    unseen_idx = manifest["unseen_coco_indices"]
    with torch.no_grad():
        raw_en_80 = text_encoder.encode_normalized(COCO_CLASSES_EN)
        raw_zh_80 = text_encoder.encode_normalized(COCO_CLASSES_ZH)
        rplus_en_80 = encode_with_cl_adapter(text_encoder, cl_adapter, COCO_CLASSES_EN, use_prompt_ensemble=False)

        cos_all_before = F.cosine_similarity(raw_en_80, raw_zh_80, dim=-1).mean().item()
        cos_all_after = F.cosine_similarity(rplus_en_80, raw_zh_80, dim=-1).mean().item()
        cos_unseen_before = F.cosine_similarity(raw_en_80[unseen_idx], raw_zh_80[unseen_idx], dim=-1).mean().item()
        cos_unseen_after = F.cosine_similarity(rplus_en_80[unseen_idx], raw_zh_80[unseen_idx], dim=-1).mean().item()
    print(
        f"[Zero-Shot Alignment Check] All-80 EN<->ZH cos: {cos_all_before:.4f} -> {cos_all_after:.4f} | "
        f"Unseen-20 EN<->ZH cos: {cos_unseen_before:.4f} -> {cos_unseen_after:.4f}"
    )

    # 3. Train Module 2: Vis-Adapter (Class-Agnostic Self-Distilled Corruption Robustness)
    coco_full = COCO(str(ann_file))
    train_paths = [img_dir / coco_full.loadImgs(iid)[0]["file_name"] for iid in manifest["train_adapt_ids"]]
    vis_save = Path(cfg["vis_adapter"]["save_path"])
    vis_wrapper, vis_history = train_vis_adapter(base_detector, train_paths, cfg, vis_save, device=device)

    with open(results_dir / "training_histories.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "bilingual_hygiene": bilingual_meta,
                "embedding_alignment_diagnostics": {
                    "all80_en_zh_cos_before": round(cos_all_before, 4),
                    "all80_en_zh_cos_after": round(cos_all_after, 4),
                    "unseen20_en_zh_cos_before": round(cos_unseen_before, 4),
                    "unseen20_en_zh_cos_after": round(cos_unseen_after, 4),
                },
                "cl_adapter": cl_history,
                "vis_adapter": vis_history,
            },
            f,
            indent=2,
        )

    # 4. Full Comparative Evaluation & Systematic Ablation Matrix
    engine = WeDetectRPlusDetector(base_detector, vis_wrapper=vis_wrapper, cfg=cfg)
    ann_clean = splits_dir / "coco_eval_clean.json"
    ann_small = splits_dir / "coco_eval_small_crowd.json"
    ann_unseen = splits_dir / "coco_eval_unseen20.json"

    eval_specs = [
        ("clean_en", ann_clean, "clean"),
        ("small_crowd_en", ann_small, "clean"),
        ("low_light_en", ann_clean, "low_light"),
        ("fog_blur_en", ann_clean, "fog_blur"),
        ("occlusion_noise_en", ann_clean, "occlusion_noise"),
    ]

    model_configs = [
        ("baseline_zh", raw_zh_80, dict(use_vis_adapter=False, use_luminance_guard=False, use_sa_wbf=False, use_conflict_suppression=False)),
        ("baseline_en", raw_en_80, dict(use_vis_adapter=False, use_luminance_guard=False, use_sa_wbf=False, use_conflict_suppression=False)),
        ("ablation_cl", rplus_en_80, dict(use_vis_adapter=False, use_luminance_guard=False, use_sa_wbf=False, use_conflict_suppression=False)),
        ("wedetect_rplus_fast", rplus_en_80, dict(use_vis_adapter=True, use_luminance_guard=True, use_sa_wbf=False, use_conflict_suppression=True)),
        ("wedetect_rplus_full", rplus_en_80, dict(use_vis_adapter=True, use_luminance_guard=True, use_sa_wbf=True, use_conflict_suppression=True)),
    ]

    all_metrics = {}
    stored_preds = {"baseline_en": {}, "wedetect_rplus_full": {}}

    for model_name, emb, flags in model_configs:
        print(f"\n--- Evaluating {model_name} ---")
        all_metrics[model_name] = {}
        for split_key, split_ann, regime in eval_specs:
            out_key = split_key.replace("_en", "_zh") if model_name == "baseline_zh" else split_key
            metrics, preds = evaluate_detector_on_split(
                engine=engine,
                text_embeddings=emb,
                ann_file=split_ann,
                img_dir=img_dir,
                corruption_regime=regime,
                desc=f"{model_name}:{out_key}",
                **flags,
            )
            all_metrics[model_name][out_key] = metrics
            print(
                f"  {out_key:20s} | AP={metrics['AP']:5.2f} | AP50={metrics['AP50']:5.2f} | "
                f"AP_s={metrics['AP_s']:5.2f} | AP_m={metrics['AP_m']:5.2f} | AP_l={metrics['AP_l']:5.2f} | "
                f"{metrics['fps']:5.1f} FPS ({metrics['ms_per_img']:5.1f} ms)"
            )
            if model_name in stored_preds:
                stored_preds[model_name][split_key] = preds

            # Compute strict Zero-Shot Unseen-20 metric directly from clean split predictions
            if split_key == "clean_en":
                u_key = "unseen20_zh" if model_name == "baseline_zh" else "unseen20_en"
                u_metrics = evaluate_cached_preds_coco(
                    preds,
                    ann_unseen,
                    allowed_contiguous_indices=unseen_idx,
                    fps_ref=metrics["fps"],
                    ms_ref=metrics["ms_per_img"],
                )
                all_metrics[model_name][u_key] = u_metrics
                print(
                    f"  {u_key:20s} | AP={u_metrics['AP']:5.2f} | AP50={u_metrics['AP50']:5.2f} | "
                    f"AP_s={u_metrics['AP_s']:5.2f} (Strict Zero-Shot 20 Held-Out Classes)"
                )

    with open(results_dir / "ablation_and_comparison.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n[saved] {results_dir / 'ablation_and_comparison.json'}")

    # 5. Generate Qualitative Side-by-Side Before vs. After Images across ALL Regimes
    print("\n--- Generating Qualitative Before/After Failure-Case Comparisons ---")
    coco_clean = COCO(str(ann_clean))
    coco_small = COCO(str(ann_small))
    qual_specs = [
        ("clean_en", coco_clean, "clean", "Clean EN Prompt Shift"),
        ("small_crowd_en", coco_small, "clean", "Small & Dense Crowd"),
        ("low_light_en", coco_clean, "low_light", "Low-Light / Night"),
        ("fog_blur_en", coco_clean, "fog_blur", "Fog + Motion Blur"),
        ("occlusion_noise_en", coco_clean, "occlusion_noise", "Occlusion + Noise/JPEG"),
    ]
    qual_manifest = {}
    for split_key, coco_obj, regime, label in qual_specs:
        img_id = select_informative_visual_id(
            coco_obj,
            stored_preds["baseline_en"][split_key],
            stored_preds["wedetect_rplus_full"][split_key],
            score_thr=0.25,
        )
        if img_id is None:
            img_id = coco_obj.getImgIds()[0]
        img_info = coco_obj.loadImgs(img_id)[0]
        raw_img = Image.open(img_dir / img_info["file_name"]).convert("RGB")
        eval_img = apply_corruption(raw_img, regime, seed=int(img_id) + 1000)
        out_png = figures_dir / f"qual_{split_key}.png"
        save_before_after_comparison(
            eval_img=eval_img,
            base_pred=stored_preds["baseline_en"][split_key][img_id],
            impr_pred=stored_preds["wedetect_rplus_full"][split_key][img_id],
            class_names=COCO_CLASSES_EN,
            regime_label=label,
            out_path=out_png,
            score_thr=0.25,
        )
        qual_manifest[split_key] = {"image_id": int(img_id), "file_name": img_info["file_name"], "output_png": str(out_png)}
        print(f"  [visual] Saved {out_png} (COCO image_id={img_id})")

    with open(results_dir / "qualitative_manifest.json", "w", encoding="utf-8") as f:
        json.dump(qual_manifest, f, indent=2)

    # 6. Generate All 300-DPI Publication Plots + Final PDF Report + PowerPoint Slides
    generate_all_figures(results_dir, figures_dir)
    from scripts.build_report_pdf import build_report_pdf
    from scripts.build_presentation_pptx import build_presentation_pptx

    report_pdf = build_report_pdf(results_dir, figures_dir, Path("report/WeDetect_RPlus_Final_Report.pdf"))
    slides_pptx = build_presentation_pptx(results_dir, figures_dir, Path("presentation/WeDetect_RPlus_Presentation.pptx"))

    # 7. Bundle results, figures, splits manifest, compact trained adapters, report PDF, and PPTX into one zip
    bundle_path = Path("colab_results_bundle.zip")
    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in (results_dir, figures_dir, Path("report"), Path("presentation")):
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    zf.write(p, p.as_posix())
        for extra in (
            splits_dir / "splits_manifest.json",
            cl_save,
            vis_save,
        ):
            if extra.exists():
                zf.write(extra, extra.as_posix())
    print(f"\n=== DONE! Packaged full outputs + PDF + PPTX into {bundle_path} ({bundle_path.stat().st_size / 1e6:.2f} MB) ===")


if __name__ == "__main__":
    main()
