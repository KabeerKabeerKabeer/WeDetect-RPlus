"""Reproducible PPE & Zero-Shot Heavy Machinery Benchmarking + Worker Violation F1 Audit."""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch import Tensor
from tqdm import tqdm

from src.data.corruptions import apply_corruption
from src.improved.ppe_adapter import WeDetectSafePPEModel
from src.improved.sa_wbf import WeDetectRPlusDetector
from src.improved.safe_hoi import SafeHOIMonitor


def _extract_coco_with_per_class(coco_eval: COCOeval, class_names: Sequence[str]) -> Dict:
    stats = coco_eval.stats
    out = {
        "AP": round(float(stats[0]) * 100.0, 2),
        "AP50": round(float(stats[1]) * 100.0, 2),
        "AP75": round(float(stats[2]) * 100.0, 2),
        "AP_s": round(float(stats[3]) * 100.0, 2),
        "AP_m": round(float(stats[4]) * 100.0, 2),
        "AP_l": round(float(stats[5]) * 100.0, 2),
        "AR100": round(float(stats[8]) * 100.0, 2),
        "per_class_AP": {},
        "per_class_AP50": {},
    }
    precisions = coco_eval.eval.get("precision", None)  # (T, R, K, A, M)
    if precisions is not None:
        for k_idx, cname in enumerate(class_names):
            if k_idx >= precisions.shape[2]:
                continue
            p_all = precisions[:, :, k_idx, 0, -1]
            p_50 = precisions[0, :, k_idx, 0, -1]
            valid_all = p_all[p_all > -1]
            valid_50 = p_50[p_50 > -1]
            out["per_class_AP"][cname] = round(float(valid_all.mean()) * 100.0, 2) if valid_all.size else 0.0
            out["per_class_AP50"][cname] = round(float(valid_50.mean()) * 100.0, 2) if valid_50.size else 0.0
    return out


def compute_violation_f1(
    coco_gt: COCO,
    preds_by_img: Dict[int, Dict[str, np.ndarray]],
    violation_class_ids: Sequence[int] = (1, 2),  # no-helmet, no-vest
    score_thr: float = 0.30,
    iou_thr: float = 0.45,
) -> Dict[str, float]:
    """Compute industrial safety KPI: Precision/Recall/F1 for catching PPE Violations (no-helmet, no-vest)."""
    tp = fp = fn = 0
    for img_id in coco_gt.getImgIds():
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=[img_id]))
        gt_by_cls: Dict[int, List[np.ndarray]] = {c: [] for c in violation_class_ids}
        for a in anns:
            cid = int(a["category_id"])
            if cid in gt_by_cls:
                x, y, w, h = a["bbox"]
                gt_by_cls[cid].append(np.array([x, y, x + w, y + h], dtype=np.float32))

        pred = preds_by_img.get(img_id, None)
        for cid in violation_class_ids:
            gts = gt_by_cls[cid]
            matched = [False] * len(gts)
            if pred is not None and len(pred["scores"]) > 0:
                mask = (pred["labels"] == cid) & (pred["scores"] >= score_thr)
                pboxes = pred["bboxes"][mask]
                pscores = pred["scores"][mask]
                order = np.argsort(-pscores)
                for pbox in pboxes[order]:
                    best_iou = 0.0
                    best_j = -1
                    for j, gbox in enumerate(gts):
                        if matched[j]:
                            continue
                        ix1, iy1 = max(pbox[0], gbox[0]), max(pbox[1], gbox[1])
                        ix2, iy2 = min(pbox[2], gbox[2]), min(pbox[3], gbox[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        a1 = max(0.0, (pbox[2] - pbox[0]) * (pbox[3] - pbox[1]))
                        a2 = max(0.0, (gbox[2] - gbox[0]) * (gbox[3] - gbox[1]))
                        iou = inter / (a1 + a2 - inter + 1e-6)
                        if iou > best_iou:
                            best_iou = iou
                            best_j = j
                    if best_iou >= iou_thr and best_j >= 0:
                        matched[best_j] = True
                        tp += 1
                    else:
                        fp += 1
            fn += sum(1 for m in matched if not m)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    return {
        "violation_precision": round(prec * 100.0, 2),
        "violation_recall": round(rec * 100.0, 2),
        "violation_f1": round(f1 * 100.0, 2),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def evaluate_baseline_on_ppe(
    engine: WeDetectRPlusDetector,
    text_embeddings: Tensor,
    ann_file: Path,
    img_dir: Path,
    class_names: Sequence[str],
    corruption_regime: str = "clean",
    desc: str = "BasePPE",
    compute_viol_kpi: bool = True,
) -> Tuple[Dict, Dict[int, Dict[str, np.ndarray]]]:
    """Evaluate zero-shot WeDetect baseline (or +CL-Bridge) on a PPE or Machinery COCO split."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_file))
    img_ids = coco_gt.getImgIds()

    # Warmup
    if img_ids:
        im0 = Image.open(img_dir / coco_gt.loadImgs(img_ids[0])[0]["file_name"]).convert("RGB")
        _ = engine.predict_batch_fast([im0], text_embeddings, use_vis_adapter=False, use_luminance_guard=False, use_conflict_suppression=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    results_coco = []
    cached_preds: Dict[int, Dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()

    batch_size = 8
    for start in tqdm(range(0, len(img_ids), batch_size), desc=desc, leave=False):
        chunk_ids = img_ids[start : start + batch_size]
        imgs = [
            apply_corruption(
                Image.open(img_dir / coco_gt.loadImgs(iid)[0]["file_name"]).convert("RGB"),
                corruption_regime,
                seed=int(iid) + 2000,
            )
            for iid in chunk_ids
        ]
        outs = engine.predict_batch_fast(
            imgs, text_embeddings,
            use_vis_adapter=False, use_luminance_guard=False, use_conflict_suppression=False,
        )
        for iid, out in zip(chunk_ids, outs):
            cached_preds[iid] = out
            for box, score, label in zip(out["bboxes"], out["scores"], out["labels"]):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                results_coco.append(
                    {
                        "image_id": int(iid),
                        "category_id": int(label),
                        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        "score": float(score),
                    }
                )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    metrics = _finalize_coco_eval(coco_gt, results_coco, class_names, elapsed, len(img_ids))
    if compute_viol_kpi and "no-helmet" in class_names:
        metrics.update(compute_violation_f1(coco_gt, cached_preds))
    return metrics, cached_preds


def evaluate_safeppe_on_split(
    safeppe: WeDetectSafePPEModel,
    ann_file: Path,
    img_dir: Path,
    class_names: Sequence[str],
    corruption_regime: str = "clean",
    use_sa_wbf: bool = False,
    use_physics_restorer: bool = True,
    extra_ovd_embeddings: Optional[Tensor] = None,
    ovd_only: bool = False,
    cfg: Optional[dict] = None,
    desc: str = "SafePPE",
    compute_viol_kpi: bool = True,
) -> Tuple[Dict, Dict[int, Dict[str, np.ndarray]]]:
    """Evaluate WeDetect-SafePPE (Fast CCTV Mode or Full SA-WBF Audit Mode) on PPE or Zero-Shot Machinery."""
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_file))
    img_ids = coco_gt.getImgIds()

    if img_ids:
        im0 = Image.open(img_dir / coco_gt.loadImgs(img_ids[0])[0]["file_name"]).convert("RGB")
        _ = safeppe.predict_batch([im0], extra_ovd_embeddings=extra_ovd_embeddings, ovd_only=ovd_only, use_physics_restorer=use_physics_restorer)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    results_coco = []
    cached_preds: Dict[int, Dict[str, np.ndarray]] = {}
    t0 = time.perf_counter()

    if not use_sa_wbf:
        batch_size = 8
        for start in tqdm(range(0, len(img_ids), batch_size), desc=desc, leave=False):
            chunk_ids = img_ids[start : start + batch_size]
            imgs = [
                apply_corruption(
                    Image.open(img_dir / coco_gt.loadImgs(iid)[0]["file_name"]).convert("RGB"),
                    corruption_regime,
                    seed=int(iid) + 2000,
                )
                for iid in chunk_ids
            ]
            outs = safeppe.predict_batch(
                imgs,
                extra_ovd_embeddings=extra_ovd_embeddings,
                ovd_only=ovd_only,
                use_physics_restorer=use_physics_restorer,
            )
            for iid, out in zip(chunk_ids, outs):
                cached_preds[iid] = out
                for box, score, label in zip(out["bboxes"], out["scores"], out["labels"]):
                    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    results_coco.append(
                        {
                            "image_id": int(iid),
                            "category_id": int(label),
                            "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                            "score": float(score),
                        }
                    )
    else:
        for iid in tqdm(img_ids, desc=desc, leave=False):
            eval_img = apply_corruption(
                Image.open(img_dir / coco_gt.loadImgs(iid)[0]["file_name"]).convert("RGB"),
                corruption_regime,
                seed=int(iid) + 2000,
            )
            out = safeppe.predict_image_sa_wbf(
                eval_img,
                extra_ovd_embeddings=extra_ovd_embeddings,
                ovd_only=ovd_only,
                use_physics_restorer=use_physics_restorer,
                cfg=cfg,
            )
            cached_preds[iid] = out
            for box, score, label in zip(out["bboxes"], out["scores"], out["labels"]):
                x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                results_coco.append(
                    {
                        "image_id": int(iid),
                        "category_id": int(label),
                        "bbox": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                        "score": float(score),
                    }
                )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    metrics = _finalize_coco_eval(coco_gt, results_coco, class_names, elapsed, len(img_ids))
    if compute_viol_kpi and "no-helmet" in class_names:
        metrics.update(compute_violation_f1(coco_gt, cached_preds))
    return metrics, cached_preds


def _finalize_coco_eval(coco_gt: COCO, results_coco: List[dict], class_names: Sequence[str], elapsed: float, n_imgs: int) -> Dict:
    if not results_coco:
        metrics = {
            "AP": 0.0, "AP50": 0.0, "AP75": 0.0, "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0, "AR100": 0.0,
            "per_class_AP": {c: 0.0 for c in class_names},
            "per_class_AP50": {c: 0.0 for c in class_names},
        }
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(results_coco)
            coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        metrics = _extract_coco_with_per_class(coco_eval, class_names)
    metrics["ms_per_img"] = round((elapsed / max(1, n_imgs)) * 1000.0, 2)
    metrics["fps"] = round(n_imgs / max(elapsed, 1e-6), 2)
    metrics["num_images"] = n_imgs
    metrics["num_dets"] = len(results_coco)
    return metrics


def save_hud_comparison(
    monitor: SafeHOIMonitor,
    eval_img: Image.Image,
    base_pred: Dict[str, np.ndarray],
    impr_pred: Dict[str, np.ndarray],
    regime_title: str,
    out_path: Path,
    enable_exclusion_zone: bool = True,
) -> Tuple[Dict, Dict]:
    """Save crisp side-by-side Baseline WeDetect vs. WeDetect-SafePPE Surveillance HUD PNG."""
    left_img, base_info = monitor.render_surveillance_hud(
        eval_img, base_pred["bboxes"], base_pred["scores"], base_pred["labels"],
        title=f"Baseline WeDetect ({regime_title})",
        enable_exclusion_zone=enable_exclusion_zone,
    )
    right_img, impr_info = monitor.render_surveillance_hud(
        eval_img, impr_pred["bboxes"], impr_pred["scores"], impr_pred["labels"],
        title=f"WeDetect-SafePPE ({regime_title})",
        enable_exclusion_zone=enable_exclusion_zone,
    )
    gap = 8
    comb = Image.new("RGB", (left_img.width + right_img.width + gap, max(left_img.height, right_img.height)), (255, 255, 255))
    comb.paste(left_img, (0, 0))
    comb.paste(right_img, (left_img.width + gap, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comb.save(out_path)
    return base_info, impr_info
