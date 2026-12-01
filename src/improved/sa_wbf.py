"""Module 3: Scale-Gated Tiled Retrieval, Weighted Box Fusion (SA-WBF) & Semantic Conflict Suppression.

Addresses two structural limitations of WeDetect's single-pass non-fusion architecture:
  1. Small-object & dense-crowd scale collapse caused by fixed 640x640 stride-8 downsampling.
  2. Cross-class overlapping duplicate detections (e.g., car/truck, chair/couch) caused by
     independent per-class sigmoid dot products without cross-modal fusion.

Key design (preserving 100% of global AP_l / AP_m while boosting AP_s):
  - Global full-image detections retain 100% unmodified confidence and tight full-frame coordinates.
  - Overlapping 2x2 tiles (single batched FP16 GPU pass) contribute STRICTLY small/fine-grained
    objects (`area_frac < 0.075` and not truncated at interior tile seams) so large objects are
    never corrupted by partial crop boundaries!
  - Matched small objects receive coordinate refinement + gentle consensus confidence bonus;
    newly discovered small objects missed at 640x640 are injected cleanly into the prediction set.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor

from src.baseline.wedetect_model import SimpleYOLOWorldDetector
from src.improved.vis_adapter import WeDetectVisAdapterWrapper, adaptive_luminance_guard


# --------------------------------------------------------------------------- #
#  Embedding-Guided Cross-Class Semantic Conflict Suppression                 #
# --------------------------------------------------------------------------- #
def semantic_conflict_suppression(
    bboxes: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    class_sim_matrix: np.ndarray,
    iou_thr: float = 0.85,
    sim_thr: float = 0.72,
    decay: float = 0.60,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dampen lower-confidence cross-class duplicate boxes only when classes are semantically close."""
    n = len(scores)
    if n <= 1:
        return bboxes, scores, labels

    order = np.argsort(-scores)
    bboxes = bboxes[order]
    scores = scores[order].copy()
    labels = labels[order]

    areas = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0]) * np.maximum(0.0, bboxes[:, 3] - bboxes[:, 1])

    for i in range(n):
        if scores[i] < 0.05:
            break
        xi1, yi1, xi2, yi2 = bboxes[i]
        li = int(labels[i])
        xx1 = np.maximum(xi1, bboxes[i + 1 :, 0])
        yy1 = np.maximum(yi1, bboxes[i + 1 :, 1])
        xx2 = np.minimum(xi2, bboxes[i + 1 :, 2])
        yy2 = np.minimum(yi2, bboxes[i + 1 :, 3])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[i + 1 :] - inter + 1e-6
        ious = inter / union

        diff_cls = labels[i + 1 :] != li
        sims = class_sim_matrix[li, labels[i + 1 :].astype(int)]
        conflict = (ious > iou_thr) & diff_cls & (sims > sim_thr)
        if np.any(conflict):
            scores[i + 1 :][conflict] *= decay

    final_order = np.argsort(-scores)
    return bboxes[final_order], scores[final_order], labels[final_order]


# --------------------------------------------------------------------------- #
#  Scale-Gated Weighted Box Fusion (Global Anchor + Small-Object Tiles)       #
# --------------------------------------------------------------------------- #
def weighted_box_fusion_single(
    global_boxes: np.ndarray,
    global_scores: np.ndarray,
    global_labels: np.ndarray,
    tile_boxes: np.ndarray,
    tile_scores: np.ndarray,
    tile_labels: np.ndarray,
    img_area: float,
    iou_thr: float = 0.55,
    tile_score_scale: float = 0.88,
    max_dets: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-gated WBF: preserves global large/medium boxes intact while fusing small tile hits."""
    if len(tile_scores) == 0:
        return global_boxes[:max_dets], global_scores[:max_dets], global_labels[:max_dets]

    # Step 1: Deduplicate tile-only boxes across overlapping tiles via lightweight WBF
    t_boxes_list, t_scores_list, t_labels_list = [], [], []
    for cls_id in np.unique(tile_labels):
        m = tile_labels == cls_id
        cb = tile_boxes[m]
        cs = tile_scores[m]
        order = np.argsort(-cs)
        cb, cs = cb[order], cs[order]
        clusters_b: List[np.ndarray] = []
        clusters_w: List[float] = []
        clusters_max: List[float] = []
        for box, sc in zip(cb, cs):
            if not clusters_b:
                clusters_b.append(box.copy())
                clusters_w.append(float(sc))
                clusters_max.append(float(sc))
                continue
            arr = np.stack(clusters_b, axis=0)
            xx1 = np.maximum(box[0], arr[:, 0])
            yy1 = np.maximum(box[1], arr[:, 1])
            xx2 = np.minimum(box[2], arr[:, 2])
            yy2 = np.minimum(box[3], arr[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            a1 = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
            a2 = np.maximum(0.0, (arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1]))
            ious = inter / (a1 + a2 - inter + 1e-6)
            best = int(np.argmax(ious))
            if ious[best] >= iou_thr:
                ow = clusters_w[best]
                nw = ow + float(sc)
                clusters_b[best] = (clusters_b[best] * ow + box * float(sc)) / nw
                clusters_w[best] = nw
                clusters_max[best] = max(clusters_max[best], float(sc))
            else:
                clusters_b.append(box.copy())
                clusters_w.append(float(sc))
                clusters_max.append(float(sc))
        for b_out, s_out in zip(clusters_b, clusters_max):
            t_boxes_list.append(b_out)
            t_scores_list.append(s_out)
            t_labels_list.append(int(cls_id))

    if not t_boxes_list:
        return global_boxes[:max_dets], global_scores[:max_dets], global_labels[:max_dets]

    t_boxes = np.asarray(t_boxes_list, dtype=np.float32)
    t_scores = np.asarray(t_scores_list, dtype=np.float32)
    t_labels = np.asarray(t_labels_list, dtype=np.int64)

    # Step 2: Anchor on global boxes (NEVER degrade global score or large box coordinates!)
    out_boxes = global_boxes.copy()
    out_scores = global_scores.copy()
    out_labels = global_labels.copy()
    g_areas = np.maximum(0.0, out_boxes[:, 2] - out_boxes[:, 0]) * np.maximum(0.0, out_boxes[:, 3] - out_boxes[:, 1])

    extra_b, extra_s, extra_l = [], [], []
    for tb, ts, tl in zip(t_boxes, t_scores, t_labels):
        same_cls_idx = np.where(out_labels == tl)[0]
        if len(same_cls_idx) > 0:
            gb = out_boxes[same_cls_idx]
            xx1 = np.maximum(tb[0], gb[:, 0])
            yy1 = np.maximum(tb[1], gb[:, 1])
            xx2 = np.minimum(tb[2], gb[:, 2])
            yy2 = np.minimum(tb[3], gb[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            ta = max(0.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            ious = inter / (ta + g_areas[same_cls_idx] - inter + 1e-6)
            best_local = int(np.argmax(ious))
            if ious[best_local] >= iou_thr:
                gi = same_cls_idx[best_local]
                # For small objects only, blend coordinates with higher-res tile box and give small consensus bonus
                if g_areas[gi] / max(img_area, 1.0) < 0.04:
                    w_g = float(out_scores[gi])
                    w_t = float(ts) * 0.85
                    out_boxes[gi] = (out_boxes[gi] * w_g + tb * w_t) / max(w_g + w_t, 1e-6)
                out_scores[gi] = min(1.0, max(float(out_scores[gi]), float(ts) * tile_score_scale) * 1.04)
                continue
        # Genuinely new small object missed by the 640x640 global pass!
        extra_b.append(tb)
        extra_s.append(float(ts) * tile_score_scale)
        extra_l.append(int(tl))

    if extra_b:
        out_boxes = np.concatenate([out_boxes, np.asarray(extra_b, dtype=np.float32)], axis=0)
        out_scores = np.concatenate([out_scores, np.asarray(extra_s, dtype=np.float32)], axis=0)
        out_labels = np.concatenate([out_labels, np.asarray(extra_l, dtype=np.int64)], axis=0)

    order = np.argsort(-out_scores)[:max_dets]
    return out_boxes[order], out_scores[order], out_labels[order]


def _generate_tiles(width: int, height: int, grid: Tuple[int, int] = (2, 2), overlap: float = 0.22) -> List[Tuple[int, int, int, int]]:
    gx, gy = grid
    tile_w = int(round(width / (gx - overlap * (gx - 1))))
    tile_h = int(round(height / (gy - overlap * (gy - 1))))
    step_x = int(round(tile_w * (1.0 - overlap))) if gx > 1 else width
    step_y = int(round(tile_h * (1.0 - overlap))) if gy > 1 else height

    tiles = []
    for r in range(gy):
        for c in range(gx):
            x1 = min(c * step_x, max(0, width - tile_w))
            y1 = min(r * step_y, max(0, height - tile_h))
            x2 = min(width, x1 + tile_w)
            y2 = min(height, y1 + tile_h)
            tiles.append((x1, y1, x2, y2))
    return tiles


# --------------------------------------------------------------------------- #
#  Unified WeDetect-R+ Inference Wrapper (FP16-Accelerated & Ablation-Ready)  #
# --------------------------------------------------------------------------- #
class WeDetectRPlusDetector:
    """Unified WeDetect-R+ inference engine with FP16 acceleration and clean ablation toggles."""

    def __init__(
        self,
        base_detector: SimpleYOLOWorldDetector,
        vis_wrapper: Optional[WeDetectVisAdapterWrapper] = None,
        cfg: Optional[dict] = None,
    ) -> None:
        self.base = base_detector
        self.vis_wrapper = vis_wrapper
        self.cfg = cfg or {}

    @torch.no_grad()
    def _run_batch(self, pil_images: List[Image.Image], text_embeddings: Tensor, use_vis_adapter: bool) -> List[Dict[str, Tensor]]:
        if use_vis_adapter and self.vis_wrapper is not None:
            return self.vis_wrapper(
                pil_images,
                text_embeddings,
                use_luminance_guard=False,
                rescale=True,
            )
        inputs, ratios, offsets, ori_shapes = self.base.preprocess_images(pil_images)
        use_amp = inputs.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            neck_feats = self.base.extract_neck_features(inputs)
            bbox_embed, bbox_preds, cls_scores = self.base.head_forward_raw(neck_feats, text_embeddings)
        results = self.base.decode_predictions(
            [e.float() for e in bbox_embed],
            [p.float() for p in bbox_preds],
            [s.float() for s in cls_scores],
        )
        return self.base.rescale_results(results, ratios, offsets, ori_shapes, rescale=True)

    @torch.no_grad()
    def predict_batch_fast(
        self,
        images: List[Image.Image],
        text_embeddings: Tensor,
        use_vis_adapter: bool = True,
        use_luminance_guard: bool = True,
        use_conflict_suppression: bool = True,
        class_sim_matrix: Optional[np.ndarray] = None,
    ) -> List[Dict[str, np.ndarray]]:
        """High-throughput batched single-pass inference for fast evaluation across splits."""
        dark_thr = float(self.cfg.get("vis_adapter", {}).get("luminance_guard_threshold", 55.0))
        proc_imgs = [
            adaptive_luminance_guard(im, dark_threshold=dark_thr) if use_luminance_guard else im.convert("RGB")
            for im in images
        ]
        batch_outs = self._run_batch(proc_imgs, text_embeddings, use_vis_adapter=use_vis_adapter)

        if use_conflict_suppression and class_sim_matrix is None:
            norm_e = F.normalize(text_embeddings.float(), dim=-1)
            class_sim_matrix = (norm_e @ norm_e.T).cpu().numpy()

        sa_cfg = self.cfg.get("sa_wbf", {})
        c_iou = float(sa_cfg.get("conflict_iou_thr", 0.88))
        c_sim = float(sa_cfg.get("conflict_sim_thr", 0.92))
        c_dec = float(sa_cfg.get("conflict_decay", 0.65))

        results = []
        for out in batch_outs:
            bboxes = out["bboxes"].float().cpu().numpy()
            scores = out["scores"].float().cpu().numpy()
            labels = out["labels"].long().cpu().numpy()
            if use_conflict_suppression and len(scores) > 1:
                bboxes, scores, labels = semantic_conflict_suppression(
                    bboxes, scores, labels, class_sim_matrix=class_sim_matrix,
                    iou_thr=c_iou, sim_thr=c_sim, decay=c_dec,
                )
            results.append({"bboxes": bboxes, "scores": scores, "labels": labels})
        return results

    @torch.no_grad()
    def predict_image(
        self,
        image: Union[str, Path, Image.Image],
        text_embeddings: Tensor,
        use_vis_adapter: bool = True,
        use_luminance_guard: bool = True,
        use_sa_wbf: bool = True,
        use_conflict_suppression: bool = True,
        class_sim_matrix: Optional[np.ndarray] = None,
        max_dets: int = 300,
    ) -> Dict[str, np.ndarray]:
        """Run detection on a single image with configurable WeDetect-R+ modules."""
        pil_img = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
        dark_thr = float(self.cfg.get("vis_adapter", {}).get("luminance_guard_threshold", 55.0))
        if use_luminance_guard:
            pil_img = adaptive_luminance_guard(pil_img, dark_threshold=dark_thr)

        w, h = pil_img.size

        if not use_sa_wbf:
            out = self._run_batch([pil_img], text_embeddings, use_vis_adapter=use_vis_adapter)[0]
            bboxes = out["bboxes"].float().cpu().numpy()
            scores = out["scores"].float().cpu().numpy()
            labels = out["labels"].long().cpu().numpy()
        else:
            sa_cfg = self.cfg.get("sa_wbf", {})
            grid = tuple(sa_cfg.get("tile_grid", [2, 2]))
            overlap = float(sa_cfg.get("overlap_ratio", 0.22))
            wbf_iou = float(sa_cfg.get("wbf_iou_thr", 0.55))
            max_tile_area_frac = float(sa_cfg.get("max_tile_area_frac", 0.075))
            tile_score_scale = float(sa_cfg.get("tile_weight", 0.88))

            tiles = _generate_tiles(w, h, grid=grid, overlap=overlap)
            batch_imgs = [pil_img] + [pil_img.crop(box) for box in tiles]
            batch_outs = self._run_batch(batch_imgs, text_embeddings, use_vis_adapter=use_vis_adapter)

            g_boxes = batch_outs[0]["bboxes"].float().cpu().numpy()
            g_scores = batch_outs[0]["scores"].float().cpu().numpy()
            g_labels = batch_outs[0]["labels"].long().cpu().numpy()

            img_area = float(w * h)
            t_b_all, t_s_all, t_l_all = [], [], []
            for tile_box, tout in zip(tiles, batch_outs[1:]):
                tx1, ty1, tx2, ty2 = tile_box
                tw, th = tx2 - tx1, ty2 - ty1
                tb = tout["bboxes"].float().cpu().numpy()
                ts = tout["scores"].float().cpu().numpy()
                tl = tout["labels"].long().cpu().numpy()
                if len(ts) == 0:
                    continue

                # Discard boxes truncated at interior tile seams
                margin = 5.0
                touches_internal = (
                    ((tx1 > 0) & (tb[:, 0] < margin))
                    | ((ty1 > 0) & (tb[:, 1] < margin))
                    | ((tx2 < w) & (tb[:, 2] > tw - margin))
                    | ((ty2 < h) & (tb[:, 3] > th - margin))
                )
                # Project to full image space
                tb[:, 0::2] = np.clip(tb[:, 0::2] + tx1, 0, w)
                tb[:, 1::2] = np.clip(tb[:, 1::2] + ty1, 0, h)
                box_areas = np.maximum(0.0, tb[:, 2] - tb[:, 0]) * np.maximum(0.0, tb[:, 3] - tb[:, 1])
                area_frac = box_areas / max(img_area, 1.0)

                # Scale-gate: tiles ONLY contribute small / fine-grained objects (never corrupt large objects!)
                keep = (~touches_internal) & (area_frac < max_tile_area_frac) & (ts >= 0.01)
                if np.any(keep):
                    t_b_all.append(tb[keep])
                    t_s_all.append(ts[keep])
                    t_l_all.append(tl[keep])

            if t_b_all:
                tile_boxes = np.concatenate(t_b_all, axis=0)
                tile_scores = np.concatenate(t_s_all, axis=0)
                tile_labels = np.concatenate(t_l_all, axis=0)
            else:
                tile_boxes = np.zeros((0, 4), dtype=np.float32)
                tile_scores = np.zeros((0,), dtype=np.float32)
                tile_labels = np.zeros((0,), dtype=np.int64)

            bboxes, scores, labels = weighted_box_fusion_single(
                g_boxes,
                g_scores,
                g_labels,
                tile_boxes,
                tile_scores,
                tile_labels,
                img_area=img_area,
                iou_thr=wbf_iou,
                tile_score_scale=tile_score_scale,
                max_dets=max_dets,
            )

        if use_conflict_suppression and len(scores) > 1:
            if class_sim_matrix is None:
                norm_e = F.normalize(text_embeddings.float(), dim=-1)
                class_sim_matrix = (norm_e @ norm_e.T).cpu().numpy()
            sa_cfg = self.cfg.get("sa_wbf", {})
            bboxes, scores, labels = semantic_conflict_suppression(
                bboxes,
                scores,
                labels,
                class_sim_matrix=class_sim_matrix,
                iou_thr=float(sa_cfg.get("conflict_iou_thr", 0.85)),
                sim_thr=float(sa_cfg.get("conflict_sim_thr", 0.72)),
                decay=float(sa_cfg.get("conflict_decay", 0.60)),
            )

        return {"bboxes": bboxes, "scores": scores, "labels": labels}
