"""Module 3: Scale-Aware Tiled Retrieval, Weighted Box Fusion (SA-WBF) & Semantic Conflict Suppression.

Addresses two structural limitations of WeDetect's single-pass non-fusion architecture:
  1. Small-object & dense-crowd scale collapse caused by fixed 640x640 stride-8 downsampling.
  2. Cross-class overlapping duplicate detections (e.g., car/truck, chair/couch) caused by
     independent per-class sigmoid dot products without cross-modal fusion.

Exposes `WeDetectRPlusDetector`, a unified inference engine supporting clean ablation toggles
and both Real-Time Fast Mode and High-Recall Full Mode (Pareto operating points).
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
    iou_thr: float = 0.82,
    sim_thr: float = 0.62,
    decay: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dampen lower-confidence cross-class duplicate boxes when text classes are semantically close.

    Preserves legitimate nested objects (e.g., tie on person, person on bicycle) because
    their text embedding cosine similarity is below `sim_thr`, while suppressing non-fusion
    hallucinations between confusable classes (e.g., car vs. truck, couch vs. chair).
    """
    n = len(scores)
    if n <= 1:
        return bboxes, scores, labels

    order = np.argsort(-scores)
    bboxes = bboxes[order]
    scores = scores[order].copy()
    labels = labels[order]

    areas = np.maximum(0.0, bboxes[:, 2] - bboxes[:, 0]) * np.maximum(0.0, bboxes[:, 3] - bboxes[:, 1])

    for i in range(n):
        if scores[i] < 1e-4:
            continue
        xi1, yi1, xi2, yi2 = bboxes[i]
        li = int(labels[i])
        # Vectorized IoU against all lower-scoring boxes j > i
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
#  Weighted Box Fusion (WBF) across Global + Tiled Scales                     #
# --------------------------------------------------------------------------- #
def weighted_box_fusion_single(
    boxes_list: List[np.ndarray],
    scores_list: List[np.ndarray],
    labels_list: List[np.ndarray],
    weights: List[float],
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.005,
    max_dets: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse multi-scale detection predictions via confidence-weighted coordinate averaging."""
    all_boxes = []
    all_scores = []
    all_labels = []
    all_weights = []

    for b, s, l, w in zip(boxes_list, scores_list, labels_list, weights):
        if len(s) == 0:
            continue
        keep = s >= skip_box_thr
        if not np.any(keep):
            continue
        all_boxes.append(b[keep])
        all_scores.append(s[keep] * w)
        all_labels.append(l[keep])
        all_weights.append(np.full(int(keep.sum()), w, dtype=np.float32))

    if not all_boxes:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    # Normalizer: global pass + best overlapping tile (max ~2 contributors per location)
    weight_norm = max(weights[0], sum(weights[:2]) * 0.62) if len(weights) > 1 else weights[0]

    fused_boxes = []
    fused_scores = []
    fused_labels = []

    unique_labels = np.unique(labels)
    for cls_id in unique_labels:
        mask = labels == cls_id
        c_boxes = boxes[mask]
        c_scores = scores[mask]
        order = np.argsort(-c_scores)
        c_boxes = c_boxes[order]
        c_scores = c_scores[order]

        clusters_box: List[np.ndarray] = []
        clusters_sum_w: List[float] = []
        clusters_scores: List[List[float]] = []

        for box, sc in zip(c_boxes, c_scores):
            if not clusters_box:
                clusters_box.append(box.copy())
                clusters_sum_w.append(float(sc))
                clusters_scores.append([float(sc)])
                continue

            # Vectorized IoU against existing cluster centroids
            cb = np.stack(clusters_box, axis=0)
            xx1 = np.maximum(box[0], cb[:, 0])
            yy1 = np.maximum(box[1], cb[:, 1])
            xx2 = np.minimum(box[2], cb[:, 2])
            yy2 = np.minimum(box[3], cb[:, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            a1 = max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
            a2 = np.maximum(0.0, (cb[:, 2] - cb[:, 0]) * (cb[:, 3] - cb[:, 1]))
            ious = inter / (a1 + a2 - inter + 1e-6)

            best_idx = int(np.argmax(ious))
            if ious[best_idx] >= iou_thr:
                old_w = clusters_sum_w[best_idx]
                new_w = old_w + float(sc)
                clusters_box[best_idx] = (clusters_box[best_idx] * old_w + box * float(sc)) / new_w
                clusters_sum_w[best_idx] = new_w
                clusters_scores[best_idx].append(float(sc))
            else:
                clusters_box.append(box.copy())
                clusters_sum_w.append(float(sc))
                clusters_scores.append([float(sc)])

        for cb_box, sc_list in zip(clusters_box, clusters_scores):
            # Consensus boost capped cleanly to [0, 1] without distorting single-scale recall
            top_sc = max(sc_list)
            consensus = min(1.0, (sum(sc_list) / weight_norm))
            final_sc = 0.65 * top_sc + 0.35 * consensus
            fused_boxes.append(cb_box)
            fused_scores.append(min(1.0, final_sc))
            fused_labels.append(int(cls_id))

    fused_boxes_arr = np.asarray(fused_boxes, dtype=np.float32)
    fused_scores_arr = np.asarray(fused_scores, dtype=np.float32)
    fused_labels_arr = np.asarray(fused_labels, dtype=np.int64)

    order = np.argsort(-fused_scores_arr)[:max_dets]
    return fused_boxes_arr[order], fused_scores_arr[order], fused_labels_arr[order]


def _generate_tiles(width: int, height: int, grid: Tuple[int, int] = (2, 2), overlap: float = 0.22) -> List[Tuple[int, int, int, int]]:
    """Generate overlapping (x1, y1, x2, y2) crop windows."""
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
#  Unified WeDetect-R+ Inference Wrapper (Ablation-Ready)                     #
# --------------------------------------------------------------------------- #
class WeDetectRPlusDetector:
    """Unified WeDetect-R+ inference engine with toggleable modules for exact ablation studies."""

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
            # Luminance guard is already handled at the top-level image before tiling
            return self.vis_wrapper(
                pil_images,
                text_embeddings,
                use_luminance_guard=False,
                rescale=True,
            )
        return self.base(pil_images, text_embeddings, rescale=True)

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
        dark_thr = float(self.cfg.get("vis_adapter", {}).get("luminance_guard_threshold", 65.0))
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
            border_pen = float(sa_cfg.get("border_penalty", 0.70))
            w_global = float(sa_cfg.get("global_weight", 1.0))
            w_tile = float(sa_cfg.get("tile_weight", 0.90))
            wbf_iou = float(sa_cfg.get("wbf_iou_thr", 0.55))

            tiles = _generate_tiles(w, h, grid=grid, overlap=overlap)
            batch_imgs = [pil_img] + [pil_img.crop(box) for box in tiles]
            # Single batched GPU forward pass for global + 4 tiles -> high throughput!
            batch_outs = self._run_batch(batch_imgs, text_embeddings, use_vis_adapter=use_vis_adapter)

            boxes_list = [batch_outs[0]["bboxes"].float().cpu().numpy()]
            scores_list = [batch_outs[0]["scores"].float().cpu().numpy()]
            labels_list = [batch_outs[0]["labels"].long().cpu().numpy()]
            weights = [w_global]

            img_area = float(w * h)
            for tile_box, tout in zip(tiles, batch_outs[1:]):
                tx1, ty1, tx2, ty2 = tile_box
                tw, th = tx2 - tx1, ty2 - ty1
                tb = tout["bboxes"].float().cpu().numpy()
                ts = tout["scores"].float().cpu().numpy()
                tl = tout["labels"].long().cpu().numpy()
                if len(ts) == 0:
                    continue

                # Penalize detections truncated at interior tile seams + very large partial crops
                margin = 4.0
                touches_internal_border = (
                    ((tx1 > 0) & (tb[:, 0] < margin))
                    | ((ty1 > 0) & (tb[:, 1] < margin))
                    | ((tx2 < w) & (tb[:, 2] > tw - margin))
                    | ((ty2 < h) & (tb[:, 3] > th - margin))
                )
                ts = np.where(touches_internal_border, ts * border_pen, ts)

                # Project tile boxes back to full-image coordinates
                tb[:, 0::2] += tx1
                tb[:, 1::2] += ty1
                tb[:, 0::2] = np.clip(tb[:, 0::2], 0, w)
                tb[:, 1::2] = np.clip(tb[:, 1::2], 0, h)

                # Down-weight very large objects from tiles (global view handles large objects best)
                box_areas = np.maximum(0.0, tb[:, 2] - tb[:, 0]) * np.maximum(0.0, tb[:, 3] - tb[:, 1])
                large_in_tile = (box_areas / max(img_area, 1.0)) > 0.22
                ts = np.where(large_in_tile, ts * 0.65, ts)

                boxes_list.append(tb)
                scores_list.append(ts)
                labels_list.append(tl)
                weights.append(w_tile)

            bboxes, scores, labels = weighted_box_fusion_single(
                boxes_list,
                scores_list,
                labels_list,
                weights=weights,
                iou_thr=wbf_iou,
                skip_box_thr=0.005,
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
                iou_thr=float(sa_cfg.get("conflict_iou_thr", 0.82)),
                sim_thr=float(sa_cfg.get("conflict_sim_thr", 0.62)),
                decay=float(sa_cfg.get("conflict_decay", 0.45)),
            )

        return {"bboxes": bboxes, "scores": scores, "labels": labels}
