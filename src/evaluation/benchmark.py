"""Reproducible COCOeval benchmarking, ablation runner, and qualitative comparison generator."""

from __future__ import annotations

import contextlib
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import Tensor
from tqdm import tqdm

from src.baseline.wedetect_model import COCO_CLASSES_EN, COCO_CLASSES_ZH, COCO_ID_MAP
from src.data.corruptions import apply_corruption
from src.improved.sa_wbf import WeDetectRPlusDetector


def _extract_coco_metrics(coco_eval: COCOeval) -> Dict[str, float]:
    stats = coco_eval.stats
    return {
        "AP": round(float(stats[0]) * 100.0, 2),
        "AP50": round(float(stats[1]) * 100.0, 2),
        "AP75": round(float(stats[2]) * 100.0, 2),
        "AP_s": round(float(stats[3]) * 100.0, 2),
        "AP_m": round(float(stats[4]) * 100.0, 2),
        "AP_l": round(float(stats[5]) * 100.0, 2),
        "AR100": round(float(stats[8]) * 100.0, 2),
    }


def evaluate_detector_on_split(
    engine: WeDetectRPlusDetector,
    text_embeddings: Tensor,
    ann_file: Path,
    img_dir: Path,
    corruption_regime: str = "clean",
    use_vis_adapter: bool = False,
    use_luminance_guard: bool = False,
    use_sa_wbf: bool = False,
    use_conflict_suppression: bool = False,
    allowed_contiguous_indices: Optional[List[int]] = None,
    desc: str = "Eval",
) -> Tuple[Dict[str, float], Dict[int, Dict[str, np.ndarray]]]:
    """Evaluate a detector configuration on a COCO-formatted split with optional corruption."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_file))
    img_ids = coco_gt.getImgIds()

    norm_e = F.normalize(text_embeddings.float(), dim=-1)
    class_sim_matrix = (norm_e @ norm_e.T).cpu().numpy()

    allowed_set = set(allowed_contiguous_indices) if allowed_contiguous_indices is not None else None
    results_coco = []
    cached_preds: Dict[int, Dict[str, np.ndarray]] = {}

    # Warmup GPU on first image for accurate latency measurement
    if img_ids:
        first_info = coco_gt.loadImgs(img_ids[0])[0]
        warm_img = Image.open(img_dir / first_info["file_name"]).convert("RGB")
        _ = engine.predict_image(
            warm_img,
            text_embeddings,
            use_vis_adapter=use_vis_adapter,
            use_luminance_guard=use_luminance_guard,
            use_sa_wbf=use_sa_wbf,
            use_conflict_suppression=use_conflict_suppression,
            class_sim_matrix=class_sim_matrix,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    t0 = time.perf_counter()
    if not use_sa_wbf:
        batch_size = 8
        for start in tqdm(range(0, len(img_ids), batch_size), desc=desc, leave=False):
            chunk_ids = img_ids[start : start + batch_size]
            eval_imgs = []
            for img_id in chunk_ids:
                img_info = coco_gt.loadImgs(img_id)[0]
                raw_img = Image.open(img_dir / img_info["file_name"]).convert("RGB")
                eval_imgs.append(apply_corruption(raw_img, corruption_regime, seed=int(img_id) + 1000))

            outs = engine.predict_batch_fast(
                eval_imgs,
                text_embeddings,
                use_vis_adapter=use_vis_adapter,
                use_luminance_guard=use_luminance_guard,
                use_conflict_suppression=use_conflict_suppression,
                class_sim_matrix=class_sim_matrix,
            )
            for img_id, out in zip(chunk_ids, outs):
                cached_preds[img_id] = out
                for box, score, label in zip(out["bboxes"], out["scores"], out["labels"]):
                    lbl = int(label)
                    if allowed_set is not None and lbl not in allowed_set:
                        continue
                    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    results_coco.append(
                        {
                            "image_id": int(img_id),
                            "category_id": COCO_ID_MAP[lbl],
                            "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                            "score": float(score),
                        }
                    )
    else:
        for img_id in tqdm(img_ids, desc=desc, leave=False):
            img_info = coco_gt.loadImgs(img_id)[0]
            raw_img = Image.open(img_dir / img_info["file_name"]).convert("RGB")
            eval_img = apply_corruption(raw_img, corruption_regime, seed=int(img_id) + 1000)

            out = engine.predict_image(
                eval_img,
                text_embeddings,
                use_vis_adapter=use_vis_adapter,
                use_luminance_guard=use_luminance_guard,
                use_sa_wbf=True,
                use_conflict_suppression=use_conflict_suppression,
                class_sim_matrix=class_sim_matrix,
            )
            cached_preds[img_id] = out

            for box, score, label in zip(out["bboxes"], out["scores"], out["labels"]):
                lbl = int(label)
                if allowed_set is not None and lbl not in allowed_set:
                    continue
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                results_coco.append(
                    {
                        "image_id": int(img_id),
                        "category_id": COCO_ID_MAP[lbl],
                        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        "score": float(score),
                    }
                )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / max(1, len(img_ids))) * 1000.0
    fps = len(img_ids) / max(elapsed, 1e-6)

    if not results_coco:
        metrics = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0, "AR100": 0.0}
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(results_coco)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        metrics = _extract_coco_metrics(coco_eval)

    metrics["ms_per_img"] = round(ms_per_img, 2)
    metrics["fps"] = round(fps, 2)
    metrics["num_images"] = len(img_ids)
    metrics["num_dets"] = len(results_coco)
    return metrics, cached_preds


def evaluate_cached_preds_coco(
    cached_preds: Dict[int, Dict[str, np.ndarray]],
    ann_file: Path,
    allowed_contiguous_indices: Optional[List[int]] = None,
    fps_ref: float = 0.0,
    ms_ref: float = 0.0,
) -> Dict[str, float]:
    """Run exact COCOeval on already-computed predictions (e.g., strict Unseen-20 subset)."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_file))
    allowed_set = set(allowed_contiguous_indices) if allowed_contiguous_indices is not None else None
    results_coco = []
    for img_id, out in cached_preds.items():
        for box, score, label in zip(out["bboxes"], out["scores"], out["labels"]):
            lbl = int(label)
            if allowed_set is not None and lbl not in allowed_set:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            results_coco.append(
                {
                    "image_id": int(img_id),
                    "category_id": COCO_ID_MAP[lbl],
                    "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    "score": float(score),
                }
            )
    if not results_coco:
        metrics = {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0, "AR100": 0.0}
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(results_coco)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        metrics = _extract_coco_metrics(coco_eval)
    metrics["ms_per_img"] = ms_ref
    metrics["fps"] = fps_ref
    metrics["num_images"] = len(coco_gt.getImgIds())
    metrics["num_dets"] = len(results_coco)
    return metrics


# --------------------------------------------------------------------------- #
#  Qualitative Visualization Helpers (Side-by-Side Before vs. After)          #
# --------------------------------------------------------------------------- #
_PALETTE = [
    (230, 57, 70), (29, 53, 87), (42, 157, 143), (233, 196, 106),
    (244, 162, 97), (106, 76, 147), (25, 130, 196), (138, 201, 38),
    (255, 89, 94), (67, 170, 139), (249, 132, 74), (87, 117, 144),
]


def draw_detections_pil(
    img: Image.Image,
    bboxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    score_thr: float = 0.25,
    title: Optional[str] = None,
) -> Image.Image:
    """Render clean bounding boxes and confidence labels onto a PIL image."""
    canvas = img.convert("RGB").copy()
    arr = np.array(canvas)

    keep = scores >= score_thr
    for box, sc, lbl in zip(bboxes[keep], scores[keep], labels[keep]):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cls_idx = int(lbl)
        color = _PALETTE[cls_idx % len(_PALETTE)]
        cv2.rectangle(arr, (x1, y1), (x2, y2), color, 2)
        name = class_names[cls_idx] if cls_idx < len(class_names) else str(cls_idx)
        text = f"{name} {sc:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        ty1 = max(0, y1 - th - 6)
        cv2.rectangle(arr, (x1, ty1), (x1 + tw + 6, ty1 + th + 6), color, -1)
        cv2.putText(arr, text, (x1 + 3, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    if title:
        header_h = 34
        banner = np.full((header_h, arr.shape[1], 3), (22, 27, 34), dtype=np.uint8)
        cv2.putText(banner, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 247, 250), 2, cv2.LINE_AA)
        arr = np.vstack([banner, arr])

    return Image.fromarray(arr)


def save_before_after_comparison(
    eval_img: Image.Image,
    base_pred: Dict[str, np.ndarray],
    impr_pred: Dict[str, np.ndarray],
    class_names: List[str],
    regime_label: str,
    out_path: Path,
    score_thr: float = 0.25,
) -> None:
    """Save a crisp side-by-side comparison PNG (Baseline WeDetect vs. WeDetect-R+)."""
    n_base = int((base_pred["scores"] >= score_thr).sum())
    n_impr = int((impr_pred["scores"] >= score_thr).sum())

    left = draw_detections_pil(
        eval_img,
        base_pred["bboxes"],
        base_pred["scores"],
        base_pred["labels"],
        class_names,
        score_thr=score_thr,
        title=f"Baseline WeDetect ({regime_label}) | {n_base} dets",
    )
    right = draw_detections_pil(
        eval_img,
        impr_pred["bboxes"],
        impr_pred["scores"],
        impr_pred["labels"],
        class_names,
        score_thr=score_thr,
        title=f"WeDetect-R+ ({regime_label}) | {n_impr} dets",
    )

    gap = 8
    w = left.width + right.width + gap
    h = max(left.height, right.height)
    combined = Image.new("RGB", (w, h), (255, 255, 255))
    combined.paste(left, (0, 0))
    combined.paste(right, (left.width + gap, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.save(out_path)


def select_informative_visual_id(
    coco_gt: COCO,
    base_preds: Dict[int, Dict[str, np.ndarray]],
    impr_preds: Dict[int, Dict[str, np.ndarray]],
    score_thr: float = 0.25,
    min_gt: int = 3,
    max_gt: int = 18,
) -> Optional[int]:
    """Select an image with clear GT coverage and strong genuine recall gain for visual inspection."""
    best_id = None
    best_gain = -1e9
    for img_id, bp in base_preds.items():
        if img_id not in impr_preds:
            continue
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id], iscrowd=False))
        if not (min_gt <= len(anns) <= max_gt):
            continue
        gt_cats = {a["category_id"] for a in anns}
        b_keep = bp["scores"] >= score_thr
        i_keep = impr_preds[img_id]["scores"] >= score_thr
        b_hits = len({COCO_ID_MAP[int(l)] for l in bp["labels"][b_keep]}.intersection(gt_cats))
        i_hits = len({COCO_ID_MAP[int(l)] for l in impr_preds[img_id]["labels"][i_keep]}.intersection(gt_cats))
        b_cnt = int(b_keep.sum())
        i_cnt = int(i_keep.sum())
        # Favor scenes where Baseline misses true categories and WeDetect-R+ recovers them cleanly
        gain = (i_hits - b_hits) * 3.0 + min(i_cnt - b_cnt, len(anns)) * 0.4
        if gain > best_gain and i_hits >= 2:
            best_gain = gain
            best_id = img_id
    return best_id
