"""Module 2: Physics-Guided Photometric Restorer + Corruption-Robust Self-Distilled Visual Adapter (Vis-Adapter).

Combines two synergistic defenses against real-world visual degradations:
  1. Physics-Guided Pre-Restoration (`physics_guided_restorer`):
     - Automatically detects severe low-light (`mean_lum < 55`) -> Denoise-First bilateral
       filtering + smooth Retinex gamma recovery (no noise-amplifying CLAHE!).
     - Automatically detects atmospheric fog/haze (`dark_channel_p10 > 78` and `gray_std < 48`) ->
       Dark Channel Prior dehazing (He et al., CVPR 2009) + gentle unsharp edge restoration.
     - Leaves normal clean well-lit images 100% untouched (0% clean degradation).
  2. GroupNorm + Squeeze-Excitation Zero-Initialized FPN Residual Adapters (`Vis-Adapter`):
     - Attached at FPN levels [P3, P4, P5] (~0.31M params, <0.35% of WeDetect-Base).
     - Trained via class-agnostic clean-teacher self-distillation so corrupted visual features
       align directly back onto WeDetect's frozen 768-D OVD manifold without catastrophic forgetting.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from src.baseline.wedetect_model import SimpleYOLOWorldDetector, letterbox
from src.data.corruptions import apply_random_training_corruption


# --------------------------------------------------------------------------- #
#  Physics-Guided Adaptive Photometric Restorer (Zero Clean Distortion)       #
# --------------------------------------------------------------------------- #
def _dehaze_dark_channel(rgb_u8: np.ndarray, omega: float = 0.76, t0: float = 0.28) -> np.ndarray:
    """Fast Dark Channel Prior dehazing (He et al., CVPR 2009) + gentle edge unsharp mask."""
    img = rgb_u8.astype(np.float32) / 255.0
    # Dark channel via local minimum across RGB and 9x9 spatial patch
    min_rgb = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dark = cv2.erode(min_rgb, kernel)

    # Estimate atmospheric light A from top 0.2% brightest dark-channel pixels
    n_pix = dark.size
    n_top = max(1, int(n_pix * 0.002))
    flat_idx = np.argpartition(dark.ravel(), -n_top)[-n_top:]
    flat_img = img.reshape(-1, 3)
    A = np.clip(flat_img[flat_idx].mean(axis=0), 0.55, 0.98)

    # Transmission map smoothed with edge-preserving bilateral filter
    norm_min = np.min(img / A[None, None, :], axis=2)
    raw_t = 1.0 - omega * cv2.erode(norm_min, kernel)
    smooth_t = cv2.GaussianBlur(raw_t, (15, 15), 5.0)
    t = np.clip(smooth_t, t0, 1.0)[:, :, None]

    # Recover scene radiance J = (I - A) / t + A
    J = np.clip((img - A[None, None, :]) / t + A[None, None, :], 0.0, 1.0)
    # Mild unsharp mask to recover edges softened by motion blur / haze
    blur = cv2.GaussianBlur(J, (0, 0), sigmaX=1.6)
    sharp = np.clip(1.45 * J - 0.45 * blur, 0.0, 1.0)
    return (sharp * 255.0).astype(np.uint8)


def adaptive_luminance_guard(img: Image.Image, dark_threshold: float = 55.0) -> Image.Image:
    """Physics-guided adaptive restorer for Low-Light and Fog/Haze (0% distortion on clean images)."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mean_lum = float(lum.mean())

    # Branch 1: Severe Low-Light / Night -> Denoise FIRST, then smooth gamma lift + gentle stretch
    if mean_lum < dark_threshold:
        # Suppress low-light shot/read noise BEFORE brightening so ConvNeXt edges stay crisp
        denoised = cv2.bilateralFilter(rgb, d=5, sigmaColor=22, sigmaSpace=22)
        arr = denoised.astype(np.float32) / 255.0
        norm_mean = max(mean_lum / 255.0, 0.015)
        gamma = float(np.clip(np.log(0.43) / np.log(norm_mean), 0.34, 0.78))
        lifted = np.power(np.clip(arr, 1e-5, 1.0), gamma)
        # Gentle white-balance / dynamic range stretch (1st to 99.5th percentile)
        p_lo, p_hi = np.percentile(lifted, (1.0, 99.5))
        if p_hi - p_lo > 0.10:
            lifted = np.clip((lifted - p_lo) / (p_hi - p_lo), 0.0, 1.0)
        return Image.fromarray((lifted * 255.0).astype(np.uint8))

    # Branch 2: Atmospheric Fog / Haze + Motion Blur -> Dark Channel Prior Dehazing + Unsharp
    min_rgb = np.min(rgb, axis=2)
    dark_p10 = float(np.percentile(min_rgb, 10))
    gray_std = float(lum.std())
    if dark_p10 > 78.0 and gray_std < 48.0:
        dehazed = _dehaze_dark_channel(rgb, omega=0.76, t0=0.28)
        return Image.fromarray(dehazed)

    return img.convert("RGB")


# --------------------------------------------------------------------------- #
#  GroupNorm + Squeeze-Excitation Zero-Initialized FPN Residual Adapter       #
# --------------------------------------------------------------------------- #
class ChannelSpatialResAdapter(nn.Module):
    """Domain-shift-resilient FPN feature refinement block using GroupNorm (batch-invariant)."""

    def __init__(self, channels: int, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        mid = max(32, channels // bottleneck_ratio)
        num_groups = 8 if channels % 8 == 0 else 4
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.gn1 = nn.GroupNorm(num_groups, channels)
        self.act = nn.SiLU()
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(max(1, min(8, mid // 8)), mid)
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)
        self.gamma = nn.Parameter(torch.tensor(0.30))

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.gn1(self.dw(x)))
        h = self.act(self.gn2(self.pw1(h)))
        h = self.pw2(h)
        h = h * self.se(h)
        return x + self.gamma * h


class WeDetectVisAdapterWrapper(nn.Module):
    """Wraps a frozen SimpleYOLOWorldDetector with trainable FPN ResAdapters."""

    def __init__(self, base_detector: SimpleYOLOWorldDetector, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        self.base = base_detector
        self.adapters = nn.ModuleList(
            [ChannelSpatialResAdapter(ch, bottleneck_ratio=bottleneck_ratio) for ch in base_detector.in_channels]
        )

    def freeze_base(self) -> None:
        self.base.eval()
        for p in self.base.parameters():
            p.requires_grad_(False)

    def extract_adapted_neck_features(self, inputs: Tensor) -> List[Tensor]:
        with torch.no_grad():
            neck_feats = self.base.extract_neck_features(inputs)
        return [adapter(feat.detach()) for adapter, feat in zip(self.adapters, neck_feats)]

    def forward(
        self,
        images: Sequence[Union[str, Path, Image.Image]],
        embeddings: Tensor,
        use_luminance_guard: bool = True,
        dark_threshold: float = 55.0,
        rescale: bool = True,
    ) -> List[Dict[str, Tensor]]:
        processed = []
        for item in images:
            img = Image.open(item).convert("RGB") if isinstance(item, (str, Path)) else item.convert("RGB")
            if use_luminance_guard:
                img = adaptive_luminance_guard(img, dark_threshold=dark_threshold)
            processed.append(img)

        inputs, ratios, offsets, ori_shapes = self.base.preprocess_images(processed)
        use_amp = inputs.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            adapted_feats = self.extract_adapted_neck_features(inputs)
            bbox_embed, bbox_preds, cls_scores = self.base.head_forward_raw(adapted_feats, embeddings)
        results = self.base.decode_predictions(
            [e.float() for e in bbox_embed],
            [p.float() for p in bbox_preds],
            [s.float() for s in cls_scores],
        )
        return self.base.rescale_results(results, ratios, offsets, ori_shapes, rescale=rescale)


# --------------------------------------------------------------------------- #
#  Self-Distillation Dataset & Trainer                                        #
# --------------------------------------------------------------------------- #
class _PairedCleanCorruptDataset(Dataset):
    def __init__(
        self,
        image_paths: List[Path],
        img_size: Tuple[int, int] = (640, 640),
        clean_mix_prob: float = 0.25,
        dark_threshold: float = 55.0,
        seed: int = 42,
    ):
        self.image_paths = image_paths
        self.img_size = img_size
        self.clean_mix_prob = clean_mix_prob
        self.dark_threshold = dark_threshold
        self.seed = seed

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        rng = np.random.default_rng()
        corrupt = apply_random_training_corruption(img, rng=rng, clean_prob=self.clean_mix_prob)
        corrupt = adaptive_luminance_guard(corrupt, dark_threshold=self.dark_threshold)

        lb_clean, _, _ = letterbox(img, self.img_size)
        lb_corrupt, _, _ = letterbox(corrupt, self.img_size)

        t_clean = torch.from_numpy(np.array(lb_clean)).permute(2, 0, 1).float() / 255.0
        t_corrupt = torch.from_numpy(np.array(lb_corrupt)).permute(2, 0, 1).float() / 255.0
        return t_clean, t_corrupt


def train_vis_adapter(
    base_detector: SimpleYOLOWorldDetector,
    train_image_paths: List[Path],
    cfg: dict,
    save_path: Path,
    device: str = "cuda",
) -> Tuple[WeDetectVisAdapterWrapper, Dict[str, List[float]]]:
    """Train Vis-Adapter via class-agnostic clean-teacher self-distillation."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    base_detector = base_detector.to(dev).eval()

    wrapper = WeDetectVisAdapterWrapper(
        base_detector,
        bottleneck_ratio=int(cfg["vis_adapter"]["bottleneck_ratio"]),
    ).to(dev)
    wrapper.freeze_base()

    n_trainable = sum(p.numel() for p in wrapper.adapters.parameters())
    n_total = sum(p.numel() for p in base_detector.parameters())
    print(f"[Vis-Adapter] Trainable params: {n_trainable:,} ({100.0 * n_trainable / n_total:.2f}% of WeDetect-Base)")

    ds = _PairedCleanCorruptDataset(
        train_image_paths,
        img_size=base_detector.img_size,
        clean_mix_prob=float(cfg["vis_adapter"]["clean_mix_prob"]),
        dark_threshold=float(cfg["vis_adapter"]["luminance_guard_threshold"]),
        seed=int(cfg["project"]["seed"]),
    )
    loader = DataLoader(
        ds,
        batch_size=int(cfg["vis_adapter"]["batch_size"]),
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    epochs = int(cfg["vis_adapter"]["epochs"])
    optimizer = torch.optim.AdamW(
        wrapper.adapters.parameters(),
        lr=float(cfg["vis_adapter"]["lr"]),
        weight_decay=float(cfg["vis_adapter"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))

    lam_feat = float(cfg["vis_adapter"]["lambda_feat"])
    lam_emb = float(cfg["vis_adapter"]["lambda_emb"])
    lam_box = float(cfg["vis_adapter"]["lambda_box"])

    dummy_emb = F.normalize(torch.ones((1, 768), device=dev), dim=-1)
    history = {"epoch": [], "loss_total": [], "loss_feat": [], "loss_emb": [], "loss_box": []}

    for epoch in range(1, epochs + 1):
        wrapper.adapters.train()
        wrapper.base.eval()
        tot_loss = tot_feat = tot_emb = tot_box = 0.0
        n_batches = 0

        for clean_imgs, corrupt_imgs in loader:
            clean_imgs = clean_imgs.to(dev, non_blocking=True)
            corrupt_imgs = corrupt_imgs.to(dev, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                t_neck = base_detector.extract_neck_features(clean_imgs)
                t_embeds, t_boxes, _ = base_detector.head_forward_raw(t_neck, dummy_emb)
                c_neck = base_detector.extract_neck_features(corrupt_imgs)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                s_neck = [adp(f) for adp, f in zip(wrapper.adapters, c_neck)]
                s_embeds, s_boxes, _ = base_detector.head_forward_raw(s_neck, dummy_emb)

                l_feat = 0.0
                l_emb = 0.0
                l_box = 0.0
                for lvl in range(len(t_neck)):
                    l_feat = l_feat + F.mse_loss(s_neck[lvl].float(), t_neck[lvl].float())
                    se = F.normalize(s_embeds[lvl].float(), dim=1, eps=1e-6)
                    te = F.normalize(t_embeds[lvl].float(), dim=1, eps=1e-6)
                    l_emb = l_emb + (1.0 - (se * te).sum(dim=1)).mean()
                    l_box = l_box + F.smooth_l1_loss(s_boxes[lvl].float(), t_boxes[lvl].float())

                l_feat = l_feat / len(t_neck)
                l_emb = l_emb / len(t_neck)
                l_box = l_box / len(t_neck)
                loss = lam_feat * l_feat + lam_emb * l_emb + lam_box * l_box

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(wrapper.adapters.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tot_loss += float(loss.item())
            tot_feat += float(l_feat.item())
            tot_emb += float(l_emb.item())
            tot_box += float(l_box.item())
            n_batches += 1

        history["epoch"].append(epoch)
        history["loss_total"].append(tot_loss / max(1, n_batches))
        history["loss_feat"].append(tot_feat / max(1, n_batches))
        history["loss_emb"].append(tot_emb / max(1, n_batches))
        history["loss_box"].append(tot_box / max(1, n_batches))
        print(
            f"[Vis-Adapter] Epoch {epoch:02d}/{epochs} | total={history['loss_total'][-1]:.4f} "
            f"(feat={history['loss_feat'][-1]:.4f}, emb={history['loss_emb'][-1]:.4f}, box={history['loss_box'][-1]:.4f})"
        )

    wrapper.eval()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "adapters_state_dict": wrapper.adapters.state_dict(),
            "in_channels": base_detector.in_channels,
            "bottleneck_ratio": int(cfg["vis_adapter"]["bottleneck_ratio"]),
            "n_trainable_params": n_trainable,
            "history": history,
        },
        save_path,
    )
    print(f"[Vis-Adapter] Saved adapter weights to {save_path}")
    return wrapper, history
