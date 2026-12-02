"""Module 5: WeDetect-SafePPE — Parameter-Efficient Industrial PPE Adaptation with OVD Preservation.

Integrates principles from all three assigned 2026 papers:
  - WeDetect (CVPR 2026): Dual-tower retrieval architecture + Task-Aligned Assigner (TAL) + CIoU
  - SL-HOI (CVPR 2026): Frozen foundation backbone with lightweight task-specific adapters
  - RF-DETR (ICLR 2026): Dual real-time Fast CCTV vs. High-Recall SA-WBF Pareto operating modes

Key innovation:
  - Keeps 100% of ConvNeXt-Base backbone, CSPRepBiFPAN neck, and base head weights FROZEN.
  - Trains <1.2% lightweight parameters: GroupNorm-SE FPN Vis-Adapters, bottleneck 768-D
    semantic embedding adapters, learnable PPE compliance prototypes (resolving negation
    blindness for `no-helmet` and `no-vest`), and zero-initialized DFL regression residuals.
  - Regularized with Clean-Teacher OVD Embedding Distillation so arbitrary unseen open-vocabulary
    heavy machinery prompts (`excavator`, `dump truck`, `wheel loader`, `forklift`, `crane`)
    concatenate seamlessly alongside adapted PPE prototypes in ONE unified forward pass!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from src.baseline.wedetect_model import SimpleYOLOWorldDetector, distance2bbox, letterbox
from src.data.corruptions import apply_random_training_corruption
from src.improved.sa_wbf import _generate_tiles, semantic_conflict_suppression, weighted_box_fusion_single
from src.improved.vis_adapter import ChannelSpatialResAdapter, adaptive_luminance_guard


# --------------------------------------------------------------------------- #
#  Zero-Initialized Residual Modules (Identity at Epoch 0!)                   #
# --------------------------------------------------------------------------- #
class ZeroInitEmbeddingAdapter(nn.Module):
    """Lightweight bottleneck 1x1 GroupNorm residual adapter on 768-D contrastive region embeddings."""

    def __init__(self, embed_dim: int = 768, hidden_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(embed_dim, hidden_dim, kernel_size=1, bias=False),
            nn.GroupNorm(16, hidden_dim),
            nn.SiLU(),
            nn.Conv2d(hidden_dim, embed_dim, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gamma = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.gamma * self.net(x)


class ZeroInitRegDelta(nn.Module):
    """Zero-initialized 1x1 residual calibration for DFL box regression (tight tiny-PPE localization)."""

    def __init__(self, in_channels: int, reg_channels: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, in_channels // 2),
            nn.SiLU(),
            nn.Conv2d(in_channels // 2, reg_channels, kernel_size=1, bias=True),
        )
        nn.init.zeros_(self.conv[-1].weight)
        nn.init.zeros_(self.conv[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x)


# --------------------------------------------------------------------------- #
#  WeDetect-SafePPE Unified Model                                             #
# --------------------------------------------------------------------------- #
class WeDetectSafePPEModel(nn.Module):
    """Frozen WeDetect-Base + Parameter-Efficient Industrial PPE Adapters + Unified OVD Inference."""

    def __init__(
        self,
        base_detector: SimpleYOLOWorldDetector,
        init_ppe_embeddings: Tensor,
        bottleneck_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.base = base_detector
        self.num_ppe_classes = int(init_ppe_embeddings.shape[0])
        embed_dim = int(init_ppe_embeddings.shape[1])

        # Freeze 100% of base WeDetect foundation weights & BN statistics
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)

        # Lightweight trainable industrial adapters (<1.2% of base parameters)
        self.vis_adapters = nn.ModuleList(
            [ChannelSpatialResAdapter(ch, bottleneck_ratio=bottleneck_ratio) for ch in base_detector.in_channels]
        )
        self.emb_adapters = nn.ModuleList([ZeroInitEmbeddingAdapter(embed_dim, hidden_dim=192) for _ in range(3)])
        self.reg_deltas = nn.ModuleList(
            [ZeroInitRegDelta(ch, 4 * base_detector.bbox_head.reg_max) for ch in base_detector.in_channels]
        )
        self.ppe_prototypes = nn.Parameter(F.normalize(init_ppe_embeddings.float().clone(), dim=-1))
        self.ppe_scale_delta = nn.Parameter(torch.zeros(3))
        self.ppe_bias_delta = nn.Parameter(torch.zeros(3))

    def trainable_parameters(self):
        for mod in (self.vis_adapters, self.emb_adapters, self.reg_deltas):
            yield from mod.parameters()
        yield self.ppe_prototypes
        yield self.ppe_scale_delta
        yield self.ppe_bias_delta

    def count_params(self) -> Tuple[int, int]:
        n_train = sum(p.numel() for p in self.trainable_parameters())
        n_base = sum(p.numel() for p in self.base.parameters())
        return n_train, n_base

    def forward_head_adapted(
        self,
        raw_neck_feats: List[Tensor],
        extra_ovd_embeddings: Optional[Tensor] = None,
        ovd_only: bool = False,
    ) -> Tuple[List[Tensor], List[Tensor], List[Tensor]]:
        """Run adapted FPN -> unified [PPE Prototypes || Zero-Shot OVD Prompts] retrieval head."""
        module = self.base.bbox_head
        ppe_w = F.normalize(self.ppe_prototypes.to(raw_neck_feats[0].dtype), dim=-1)

        cls_embeds, bbox_preds, cls_logits = [], [], []
        for i, raw_f in enumerate(raw_neck_feats):
            f_adapt = self.vis_adapters[i](raw_f)
            b, _, h, w = f_adapt.shape

            # Semantic embedding branch (anchored to pretrained WeDetect space via distillation!)
            base_ce = module.cls_contrasts[i].norm(module.cls_preds[i](f_adapt))
            ce = self.emb_adapters[i](base_ce)

            scale_base = module.cls_contrasts[i].logit_scale
            bias_base = module.cls_contrasts[i].bias

            logits_parts = []
            if not ovd_only:
                ppe_log = torch.einsum("bchw,kc->bkhw", ce, ppe_w)
                ppe_log = ppe_log * (scale_base + self.ppe_scale_delta[i]).exp() + (bias_base + self.ppe_bias_delta[i])
                logits_parts.append(ppe_log)

            if extra_ovd_embeddings is not None and extra_ovd_embeddings.numel() > 0:
                ovd_w = F.normalize(extra_ovd_embeddings.to(ce.dtype), dim=-1)
                ovd_log = torch.einsum("bchw,kc->bkhw", ce, ovd_w)
                ovd_log = ovd_log * scale_base.exp() + bias_base
                logits_parts.append(ovd_log)

            logits = torch.cat(logits_parts, dim=1) if len(logits_parts) > 1 else logits_parts[0]

            # DFL box regression with tiny-object residual calibration
            dist_logits = module.reg_preds[i](f_adapt) + self.reg_deltas[i](f_adapt)
            dist_logits = dist_logits.reshape([-1, 4, module.reg_max, h * w]).permute(0, 3, 1, 2)
            bp = dist_logits.softmax(3).matmul(module.proj.to(dist_logits.dtype).view([-1, 1])).squeeze(-1)
            bp = bp.transpose(1, 2).reshape(b, -1, h, w)

            cls_embeds.append(ce)
            bbox_preds.append(bp)
            cls_logits.append(logits)
        return cls_embeds, bbox_preds, cls_logits

    @torch.no_grad()
    def predict_batch(
        self,
        images: List[Image.Image],
        extra_ovd_embeddings: Optional[Tensor] = None,
        ovd_only: bool = False,
        use_physics_restorer: bool = True,
        dark_threshold: float = 55.0,
    ) -> List[Dict[str, np.ndarray]]:
        """Fast FP16 batched single-pass inference (Real-Time CCTV Mode)."""
        proc = [
            adaptive_luminance_guard(im, dark_threshold=dark_threshold) if use_physics_restorer else im.convert("RGB")
            for im in images
        ]
        inputs, ratios, offsets, ori_shapes = self.base.preprocess_images(proc)
        use_amp = inputs.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            raw_neck = self.base.extract_neck_features(inputs)
            ce, bp, cl = self.forward_head_adapted(raw_neck, extra_ovd_embeddings=extra_ovd_embeddings, ovd_only=ovd_only)
        res = self.base.decode_predictions([e.float() for e in ce], [p.float() for p in bp], [s.float() for s in cl])
        res = self.base.rescale_results(res, ratios, offsets, ori_shapes, rescale=True)
        return [
            {
                "bboxes": r["bboxes"].float().cpu().numpy(),
                "scores": r["scores"].float().cpu().numpy(),
                "labels": r["labels"].long().cpu().numpy(),
            }
            for r in res
        ]

    @torch.no_grad()
    def predict_image_sa_wbf(
        self,
        image: Image.Image,
        extra_ovd_embeddings: Optional[Tensor] = None,
        ovd_only: bool = False,
        use_physics_restorer: bool = True,
        cfg: Optional[dict] = None,
    ) -> Dict[str, np.ndarray]:
        """High-Recall Audit Mode: 3-Branch Physics Restorer + Batched 2x2 Scale-Gated SA-WBF."""
        cfg = cfg or {}
        dark_thr = float(cfg.get("ppe_adapter", {}).get("luminance_guard_threshold", 55.0))
        pil_img = adaptive_luminance_guard(image, dark_threshold=dark_thr) if use_physics_restorer else image.convert("RGB")
        w, h = pil_img.size

        sa_cfg = cfg.get("sa_wbf", {})
        grid = tuple(sa_cfg.get("tile_grid", [2, 2]))
        overlap = float(sa_cfg.get("overlap_ratio", 0.22))
        wbf_iou = float(sa_cfg.get("wbf_iou_thr", 0.55))
        max_tile_area = float(sa_cfg.get("max_tile_area_frac", 0.065))
        tile_weight = float(sa_cfg.get("tile_weight", 0.88))

        tiles = _generate_tiles(w, h, grid=grid, overlap=overlap)
        batch_imgs = [pil_img] + [pil_img.crop(box) for box in tiles]
        batch_outs = self.predict_batch(
            batch_imgs,
            extra_ovd_embeddings=extra_ovd_embeddings,
            ovd_only=ovd_only,
            use_physics_restorer=False,
        )

        g_boxes = batch_outs[0]["bboxes"]
        g_scores = batch_outs[0]["scores"]
        g_labels = batch_outs[0]["labels"]

        img_area = float(w * h)
        t_b_all, t_s_all, t_l_all = [], [], []
        for tile_box, tout in zip(tiles, batch_outs[1:]):
            tx1, ty1, tx2, ty2 = tile_box
            tw, th = tx2 - tx1, ty2 - ty1
            tb, ts, tl = tout["bboxes"].copy(), tout["scores"], tout["labels"]
            if len(ts) == 0:
                continue
            margin = 5.0
            touches_internal = (
                ((tx1 > 0) & (tb[:, 0] < margin))
                | ((ty1 > 0) & (tb[:, 1] < margin))
                | ((tx2 < w) & (tb[:, 2] > tw - margin))
                | ((ty2 < h) & (tb[:, 3] > th - margin))
            )
            tb[:, 0::2] = np.clip(tb[:, 0::2] + tx1, 0, w)
            tb[:, 1::2] = np.clip(tb[:, 1::2] + ty1, 0, h)
            box_areas = np.maximum(0.0, tb[:, 2] - tb[:, 0]) * np.maximum(0.0, tb[:, 3] - tb[:, 1])
            keep = (~touches_internal) & ((box_areas / max(img_area, 1.0)) < max_tile_area) & (ts >= 0.01)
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
            g_boxes, g_scores, g_labels, tile_boxes, tile_scores, tile_labels,
            img_area=img_area, iou_thr=wbf_iou, tile_score_scale=tile_weight, max_dets=300,
        )
        return {"bboxes": bboxes, "scores": scores, "labels": labels}


# --------------------------------------------------------------------------- #
#  Exact Task-Aligned Assigner (TAL) + CIoU Box Loss                          #
# --------------------------------------------------------------------------- #
def _pairwise_iou(b1: Tensor, b2: Tensor) -> Tensor:
    """Pairwise IoU between b1 (M, 4) and b2 (N, 4) in xyxy format."""
    area1 = (b1[:, 2] - b1[:, 0]).clamp(min=0) * (b1[:, 3] - b1[:, 1]).clamp(min=0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp(min=0) * (b2[:, 3] - b2[:, 1]).clamp(min=0)
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + 1e-6
    return inter / union


def _ciou_loss_aligned(pred: Tensor, target: Tensor) -> Tensor:
    """Element-wise CIoU loss for matched (N, 4) xyxy boxes."""
    px1, py1, px2, py2 = pred.unbind(dim=-1)
    gx1, gy1, gx2, gy2 = target.unbind(dim=-1)

    pw = (px2 - px1).clamp(min=1e-4)
    ph = (py2 - py1).clamp(min=1e-4)
    gw = (gx2 - gx1).clamp(min=1e-4)
    gh = (gy2 - gy1).clamp(min=1e-4)

    ix1, iy1 = torch.maximum(px1, gx1), torch.maximum(py1, gy1)
    ix2, iy2 = torch.minimum(px2, gx2), torch.minimum(py2, gy2)
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    union = pw * ph + gw * gh - inter + 1e-6
    iou = inter / union

    cx1, cy1 = torch.minimum(px1, gx1), torch.minimum(py1, gy1)
    cx2, cy2 = torch.maximum(px2, gx2), torch.maximum(py2, gy2)
    c2 = (cx2 - cx1).pow(2) + (cy2 - cy1).pow(2) + 1e-6

    rho2 = ((px1 + px2 - gx1 - gx2).pow(2) + (py1 + py2 - gy1 - gy2).pow(2)) * 0.25
    v = (4.0 / (math.pi ** 2)) * (torch.atan(gw / gh) - torch.atan(pw / ph)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + 1e-6)
    ciou = iou - (rho2 / c2 + alpha * v)
    return 1.0 - ciou.clamp(min=-1.0, max=1.0)


def _compute_tal_loss(
    cls_logits_list: List[Tensor],
    bbox_preds_list: List[Tensor],
    gt_boxes_batch: List[Tensor],
    gt_labels_batch: List[Tensor],
    prior_generator,
    strides: Sequence[int] = (8, 16, 32),
    topk: int = 10,
    alpha: float = 0.5,
    beta: float = 6.0,
) -> Tuple[Tensor, Tensor]:
    """Compute exact WeDetect-style Task-Aligned Assigner BCE + CIoU detection loss."""
    device = cls_logits_list[0].device
    b_size = cls_logits_list[0].shape[0]
    num_classes = cls_logits_list[0].shape[1]

    feat_sizes = [x.shape[2:] for x in bbox_preds_list]
    mlvl_priors = prior_generator.grid_priors(feat_sizes, dtype=torch.float32, device=device)
    priors = torch.cat(mlvl_priors, dim=0)  # (N_priors, 2)
    flat_strides = torch.cat(
        [priors.new_full((sz.numel(),), s) for sz, s in zip(feat_sizes, strides)], dim=0
    )

    flat_logits = torch.cat(
        [x.float().permute(0, 2, 3, 1).reshape(b_size, -1, num_classes) for x in cls_logits_list], dim=1
    )
    flat_dists = torch.cat(
        [x.float().permute(0, 2, 3, 1).reshape(b_size, -1, 4) for x in bbox_preds_list], dim=1
    ) * flat_strides[None, :, None]
    decoded_boxes = distance2bbox(priors[None], flat_dists)  # (B, N, 4)

    n_priors = priors.shape[0]
    target_scores = torch.zeros((b_size, n_priors, num_classes), device=device, dtype=torch.float32)

    pos_pred_boxes = []
    pos_gt_boxes = []
    pos_weights = []

    with torch.no_grad():
        probs = flat_logits.sigmoid()
        for b in range(b_size):
            gt_b = gt_boxes_batch[b].to(device)
            gt_l = gt_labels_batch[b].to(device)
            m = gt_b.shape[0]
            if m == 0:
                continue

            # Candidate priors strictly inside each GT box
            in_box = (
                (priors[None, :, 0] >= gt_b[:, None, 0])
                & (priors[None, :, 0] <= gt_b[:, None, 2])
                & (priors[None, :, 1] >= gt_b[:, None, 1])
                & (priors[None, :, 1] <= gt_b[:, None, 3])
            )
            # Ensure ultra-tiny helmets always have at least 1 nearest candidate prior
            empty_gt = in_box.sum(dim=1) == 0
            if empty_gt.any():
                gt_cx = 0.5 * (gt_b[:, 0] + gt_b[:, 2])
                gt_cy = 0.5 * (gt_b[:, 1] + gt_b[:, 3])
                dist2 = (priors[None, :, 0] - gt_cx[:, None]).pow(2) + (priors[None, :, 1] - gt_cy[:, None]).pow(2)
                nearest = dist2.argmin(dim=1)
                for mi in torch.nonzero(empty_gt, as_tuple=False).squeeze(-1).tolist():
                    in_box[mi, nearest[mi]] = True

            ious = _pairwise_iou(gt_b, decoded_boxes[b]).clamp(min=0.0)  # (M, N)
            cls_probs_gt = probs[b, :, gt_l].T  # (M, N)
            align = (cls_probs_gt.clamp(min=1e-4).pow(alpha)) * (ious.clamp(min=1e-4).pow(beta))
            align = align * in_box.float()

            k = min(topk, n_priors)
            _, topk_idx = torch.topk(align, k=k, dim=1)
            pos_mask = torch.zeros((m, n_priors), device=device, dtype=torch.bool)
            pos_mask.scatter_(1, topk_idx, True)
            pos_mask = pos_mask & in_box

            # Resolve multi-GT collisions by highest IoU
            masked_iou = ious * pos_mask.float()
            best_gt_for_prior = masked_iou.argmax(dim=0)  # (N,)
            is_pos = pos_mask.any(dim=0)  # (N,)
            if not is_pos.any():
                continue

            # Soft TAL target normalized per GT box
            align_pos = align * pos_mask.float()
            max_align = align_pos.amax(dim=1, keepdim=True).clamp(min=1e-6)
            max_iou = masked_iou.amax(dim=1, keepdim=True).clamp(min=0.1)
            norm_align = (align_pos / max_align) * max_iou  # (M, N)

            pos_indices = torch.nonzero(is_pos, as_tuple=False).squeeze(-1)
            assigned_gt = best_gt_for_prior[pos_indices]
            assigned_lbl = gt_l[assigned_gt]
            assigned_soft = norm_align[assigned_gt, pos_indices].clamp(min=0.05, max=1.0)

            target_scores[b, pos_indices, assigned_lbl] = assigned_soft
            pos_pred_boxes.append(decoded_boxes[b, pos_indices])
            pos_gt_boxes.append(gt_b[assigned_gt])
            pos_weights.append(assigned_soft)

    target_norm = target_scores.sum().clamp(min=1.0)
    loss_cls = F.binary_cross_entropy_with_logits(flat_logits, target_scores, reduction="sum") / target_norm

    if pos_pred_boxes:
        p_box = torch.cat(pos_pred_boxes, dim=0)
        g_box = torch.cat(pos_gt_boxes, dim=0)
        p_w = torch.cat(pos_weights, dim=0)
        loss_box = (_ciou_loss_aligned(p_box, g_box) * p_w).sum() / target_norm
    else:
        loss_box = flat_logits.sum() * 0.0

    return loss_cls, loss_box


# --------------------------------------------------------------------------- #
#  PPE Training Dataset with Industrial Stress Augmentations                  #
# --------------------------------------------------------------------------- #
class _PPETrainDataset(Dataset):
    def __init__(
        self,
        img_dir: Path,
        ann_file: Path,
        img_size: Tuple[int, int] = (640, 640),
        corrupt_prob: float = 0.40,
        dark_threshold: float = 55.0,
    ) -> None:
        self.img_dir = img_dir
        self.img_size = img_size
        self.corrupt_prob = corrupt_prob
        self.dark_threshold = dark_threshold

        with open(ann_file, "r", encoding="utf-8") as f:
            coco = json.load(f)
        self.images = coco["images"]
        self.anns_by_img: Dict[int, List[dict]] = {im["id"]: [] for im in self.images}
        for a in coco["annotations"]:
            self.anns_by_img[a["image_id"]].append(a)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        info = self.images[idx]
        raw_img = Image.open(self.img_dir / info["file_name"]).convert("RGB")
        w, h = raw_img.size
        anns = self.anns_by_img[info["id"]]

        boxes = []
        labels = []
        for a in anns:
            x, y, bw, bh = a["bbox"]
            if bw >= 2.0 and bh >= 2.0:
                boxes.append([x, y, x + bw, y + bh])
                labels.append(int(a["category_id"]))

        rng = np.random.default_rng()
        # Horizontal flip augmentation (50%)
        if rng.random() < 0.5:
            raw_img = raw_img.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]

        # Clean copy for OVD teacher distillation; stochastically corrupted copy for student robustness
        clean_lb, ratio, (dw, dh) = letterbox(raw_img, self.img_size)
        if rng.random() < self.corrupt_prob:
            aug_img = apply_random_training_corruption(raw_img, rng=rng, clean_prob=0.0)
            aug_img = adaptive_luminance_guard(aug_img, dark_threshold=self.dark_threshold)
        else:
            aug_img = raw_img
        aug_lb, _, _ = letterbox(aug_img, self.img_size)

        t_clean = torch.from_numpy(np.array(clean_lb)).permute(2, 0, 1).float() / 255.0
        t_aug = torch.from_numpy(np.array(aug_lb)).permute(2, 0, 1).float() / 255.0

        if boxes:
            b_arr = np.asarray(boxes, dtype=np.float32)
            b_arr[:, 0::2] = np.clip(b_arr[:, 0::2] * ratio + dw, 0, self.img_size[1])
            b_arr[:, 1::2] = np.clip(b_arr[:, 1::2] * ratio + dh, 0, self.img_size[0])
            gt_boxes = torch.from_numpy(b_arr)
            gt_labels = torch.tensor(labels, dtype=torch.long)
        else:
            gt_boxes = torch.zeros((0, 4), dtype=torch.float32)
            gt_labels = torch.zeros((0,), dtype=torch.long)

        return t_clean, t_aug, gt_boxes, gt_labels


def _ppe_collate(batch):
    cleans = torch.stack([b[0] for b in batch], dim=0)
    augs = torch.stack([b[1] for b in batch], dim=0)
    gt_boxes = [b[2] for b in batch]
    gt_labels = [b[3] for b in batch]
    return cleans, augs, gt_boxes, gt_labels


def train_ppe_adapter(
    base_detector: SimpleYOLOWorldDetector,
    init_ppe_embeddings: Tensor,
    train_img_dir: Path,
    train_ann_file: Path,
    cfg: dict,
    save_path: Path,
    device: str = "cuda",
) -> Tuple[WeDetectSafePPEModel, Dict[str, List[float]]]:
    """Train WeDetect-SafePPE parameter-efficient adapters on RF100 PPE with OVD distillation."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    base_detector = base_detector.to(dev).eval()

    model = WeDetectSafePPEModel(
        base_detector,
        init_ppe_embeddings=init_ppe_embeddings.to(dev),
        bottleneck_ratio=int(cfg["ppe_adapter"]["bottleneck_ratio"]),
    ).to(dev)

    n_train, n_base = model.count_params()
    print(f"[SafePPE] Trainable params: {n_train:,} ({100.0 * n_train / n_base:.2f}% of WeDetect-Base {n_base:,})")

    ds = _PPETrainDataset(
        train_img_dir,
        train_ann_file,
        img_size=base_detector.img_size,
        corrupt_prob=float(cfg["ppe_adapter"]["corrupt_aug_prob"]),
        dark_threshold=float(cfg["ppe_adapter"]["luminance_guard_threshold"]),
    )
    loader = DataLoader(
        ds,
        batch_size=int(cfg["ppe_adapter"]["batch_size"]),
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=_ppe_collate,
        drop_last=True,
    )

    epochs = int(cfg["ppe_adapter"]["epochs"])
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(),
        lr=float(cfg["ppe_adapter"]["lr"]),
        weight_decay=float(cfg["ppe_adapter"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    lam_cls = float(cfg["ppe_adapter"]["lambda_cls"])
    lam_box = float(cfg["ppe_adapter"]["lambda_box"])
    lam_ovd = float(cfg["ppe_adapter"]["lambda_ovd_distill"])
    tal_k = int(cfg["ppe_adapter"]["tal_topk"])
    tal_a = float(cfg["ppe_adapter"]["tal_alpha"])
    tal_b = float(cfg["ppe_adapter"]["tal_beta"])

    dummy_emb = F.normalize(torch.ones((1, 768), device=dev), dim=-1)
    history = {"epoch": [], "loss_total": [], "loss_cls": [], "loss_box": [], "loss_ovd": []}

    for epoch in range(1, epochs + 1):
        model.train()
        model.base.eval()  # Keep frozen BN statistics strictly locked!
        tot_l = tot_c = tot_b = tot_o = 0.0
        n_steps = 0

        for clean_imgs, aug_imgs, gt_boxes, gt_labels in loader:
            clean_imgs = clean_imgs.to(dev, non_blocking=True)
            aug_imgs = aug_imgs.to(dev, non_blocking=True)

            # Frozen teacher clean embeddings + frozen backbone/neck features for student
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                t_neck = base_detector.extract_neck_features(clean_imgs)
                t_embeds, _, _ = base_detector.head_forward_raw(t_neck, dummy_emb)
                s_raw_neck = base_detector.extract_neck_features(aug_imgs)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                s_embeds, s_boxes, s_logits = model.forward_head_adapted(s_raw_neck)

                l_cls, l_box = _compute_tal_loss(
                    s_logits, s_boxes, gt_boxes, gt_labels,
                    prior_generator=base_detector.prior_generator,
                    topk=tal_k, alpha=tal_a, beta=tal_b,
                )

                # OVD Manifold Preservation Distillation: keeps 768-D embeddings aligned for unseen machinery!
                l_ovd = 0.0
                for lvl in range(len(t_embeds)):
                    se = F.normalize(s_embeds[lvl].float(), dim=1, eps=1e-6)
                    te = F.normalize(t_embeds[lvl].float(), dim=1, eps=1e-6)
                    l_ovd = l_ovd + (1.0 - (se * te).sum(dim=1)).mean()
                l_ovd = l_ovd / len(t_embeds)

                loss = lam_cls * l_cls + lam_box * l_box + lam_ovd * l_ovd

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tot_l += float(loss.item())
            tot_c += float(l_cls.item())
            tot_b += float(l_box.item())
            tot_o += float(l_ovd.item())
            n_steps += 1

        history["epoch"].append(epoch)
        history["loss_total"].append(tot_l / max(1, n_steps))
        history["loss_cls"].append(tot_c / max(1, n_steps))
        history["loss_box"].append(tot_b / max(1, n_steps))
        history["loss_ovd"].append(tot_o / max(1, n_steps))
        print(
            f"[SafePPE] Epoch {epoch:02d}/{epochs} | total={history['loss_total'][-1]:.4f} "
            f"(cls={history['loss_cls'][-1]:.4f}, box={history['loss_box'][-1]:.4f}, ovd_distill={history['loss_ovd'][-1]:.4f})"
        )

    model.eval()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "vis_adapters": model.vis_adapters.state_dict(),
            "emb_adapters": model.emb_adapters.state_dict(),
            "reg_deltas": model.reg_deltas.state_dict(),
            "ppe_prototypes": model.ppe_prototypes.detach().cpu(),
            "ppe_scale_delta": model.ppe_scale_delta.detach().cpu(),
            "ppe_bias_delta": model.ppe_bias_delta.detach().cpu(),
            "n_trainable_params": n_train,
            "n_base_params": n_base,
            "bottleneck_ratio": int(cfg["ppe_adapter"]["bottleneck_ratio"]),
            "history": history,
        },
        save_path,
    )
    print(f"[SafePPE] Saved compact adapter checkpoint to {save_path} ({save_path.stat().st_size / 1e6:.2f} MB)")
    return model, history
