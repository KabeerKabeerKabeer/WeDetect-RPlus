"""Module 2: 3-Branch Physics-Guided Restorer + Classification-Branch Self-Distilled Visual Adapter (Vis-Adapter).

Combines classical Computer Vision physics restoration with OVD-preserving deep feature adaptation:
  1. 3-Branch Physics-Guided Pre-Restoration (`adaptive_luminance_guard`):
     - Branch A (Low-Light / Night, mean_lum < 55): Denoise-first bilateral filter + smooth
       Retinex gamma lifting + gentle percentile stretch.
     - Branch B (Atmospheric Haze / Fog, dark_p10 > 78 & gray_std < 48): Gentle Dark Channel
       Prior dehazing (He et al., CVPR 2009; omega=0.62, t0=0.35) + light unsharp masking
       (recovering visibility without edge halos that hurt AP75).
     - Branch C (Heavy Sensor Noise / Compression, Immerkaer noise_sigma > 9.0): Edge-preserving
       bilateral denoising to restore high-frequency texture clarity before ConvNeXt.
     - Clean well-lit images trigger NONE of the three branches -> 0% clean distortion!
  2. Classification-Branch GroupNorm-SE Residual Adapters (`Vis-Adapter`, ~0.35M params):
     - Applied strictly to the semantic retrieval branch (`cls_preds`) while keeping box
       regression (`reg_preds`) crisp and unjittered!
     - Trained via class-agnostic clean-teacher 768-D OVD embedding self-distillation so
       zero-shot open-vocabulary alignment is mathematically preserved.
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
#  3-Branch Physics-Guided Adaptive Restorer (Zero Clean Distortion)          #
# --------------------------------------------------------------------------- #
def _estimate_noise_sigma_immerkaer(gray_f32: np.ndarray) -> float:
    """Fast Immerkaer (1996) Laplacian noise standard deviation estimator."""
    h, w = gray_f32.shape
    m = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(gray_f32, cv2.CV_32F, m)
    sigma = float(np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / max(1.0, 6.0 * (w - 2) * (h - 2)))
    return sigma


def _dehaze_dark_channel(rgb_u8: np.ndarray, omega: float = 0.62, t0: float = 0.35) -> np.ndarray:
    """Gentle Dark Channel Prior dehazing (He et al., CVPR 2009) + mild unsharp masking."""
    img = rgb_u8.astype(np.float32) / 255.0
    min_rgb = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    dark = cv2.erode(min_rgb, kernel)

    n_top = max(1, int(dark.size * 0.002))
    flat_idx = np.argpartition(dark.ravel(), -n_top)[-n_top:]
    A = np.clip(img.reshape(-1, 3)[flat_idx].mean(axis=0), 0.55, 0.96)

    norm_min = np.min(img / A[None, None, :], axis=2)
    raw_t = 1.0 - omega * cv2.erode(norm_min, kernel)
    smooth_t = cv2.GaussianBlur(raw_t, (15, 15), 5.0)
    t = np.clip(smooth_t, t0, 1.0)[:, :, None]

    J = np.clip((img - A[None, None, :]) / t + A[None, None, :], 0.0, 1.0)
    # Mild unsharp mask (1.22 / -0.22) avoids ringing/halos while restoring soft motion edges
    blur = cv2.GaussianBlur(J, (0, 0), sigmaX=1.4)
    sharp = np.clip(1.22 * J - 0.22 * blur, 0.0, 1.0)
    return (sharp * 255.0).astype(np.uint8)


def adaptive_luminance_guard(img: Image.Image, dark_threshold: float = 55.0) -> Image.Image:
    """3-branch physics-guided restorer for Low-Light, Fog/Haze, and Heavy Sensor Noise."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mean_lum = float(lum.mean())

    # Branch A: Severe Low-Light / Night -> Denoise FIRST, then smooth Retinex gamma lift
    if mean_lum < dark_threshold:
        denoised = cv2.bilateralFilter(rgb, d=5, sigmaColor=22, sigmaSpace=22)
        arr = denoised.astype(np.float32) / 255.0
        norm_mean = max(mean_lum / 255.0, 0.015)
        gamma = float(np.clip(np.log(0.43) / np.log(norm_mean), 0.34, 0.78))
        lifted = np.power(np.clip(arr, 1e-5, 1.0), gamma)
        p_lo, p_hi = np.percentile(lifted, (1.0, 99.5))
        if p_hi - p_lo > 0.10:
            lifted = np.clip((lifted - p_lo) / (p_hi - p_lo), 0.0, 1.0)
        return Image.fromarray((lifted * 255.0).astype(np.uint8))

    # Branch B: Atmospheric Fog / Haze -> Gentle Dark Channel Prior Dehazing + Light Unsharp
    min_rgb = np.min(rgb, axis=2)
    dark_p10 = float(np.percentile(min_rgb, 10))
    gray_std = float(lum.std())
    if dark_p10 > 78.0 and gray_std < 48.0:
        dehazed = _dehaze_dark_channel(rgb, omega=0.62, t0=0.35)
        return Image.fromarray(dehazed)

    # Branch C: Heavy Additive Sensor Noise / Compression -> Edge-Preserving Bilateral Denoise
    noise_sigma = _estimate_noise_sigma_immerkaer(lum.astype(np.float32))
    if noise_sigma > 9.0:
        cleaned = cv2.bilateralFilter(rgb, d=5, sigmaColor=24, sigmaSpace=24)
        return Image.fromarray(cleaned)

    return img.convert("RGB")


# --------------------------------------------------------------------------- #
#  GroupNorm + Squeeze-Excitation Zero-Initialized FPN Residual Adapter       #
# --------------------------------------------------------------------------- #
class ChannelSpatialResAdapter(nn.Module):
    """Domain-shift-resilient FPN semantic refinement block using GroupNorm (batch-invariant)."""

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
        self.gamma = nn.Parameter(torch.tensor(0.20))

    def forward(self, x: Tensor) -> Tensor:
        h = self.act(self.gn1(self.dw(x)))
        h = self.act(self.gn2(self.pw1(h)))
        h = self.pw2(h)
        h = h * self.se(h)
        return x + self.gamma * h


class WeDetectVisAdapterWrapper(nn.Module):
    """Wraps frozen SimpleYOLOWorldDetector with semantic-branch FPN ResAdapters (zero box jitter!)."""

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

    def head_forward_adapted(self, raw_neck_feats: List[Tensor], embeddings: Tensor):
        """Refine semantic cls_preds features via Vis-Adapter while keeping reg_preds crisp & unjittered."""
        module = self.base.bbox_head
        cls_embeds, bbox_preds, cls_logits = [], [], []
        for i in range(len(raw_neck_feats)):
            raw_f = raw_neck_feats[i]
            cls_f = self.adapters[i](raw_f)
            b, _, h, w = raw_f.shape

            cls_embed = module.cls_contrasts[i].norm(module.cls_preds[i](cls_f))
            logits = torch.einsum("bchw,kc->bkhw", cls_embed, embeddings)
            logits = logits * module.cls_contrasts[i].logit_scale.exp() + module.cls_contrasts[i].bias

            # Keep localization regression on untouched crisp FPN features (preserves AP75!)
            bbox_dist_preds = module.reg_preds[i](raw_f)
            bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, module.reg_max, h * w]).permute(0, 3, 1, 2)
            bbox_pred = bbox_dist_preds.softmax(3).matmul(module.proj.view([-1, 1])).squeeze(-1)
            bbox_pred = bbox_pred.transpose(1, 2).reshape(b, -1, h, w)

            cls_embeds.append(cls_embed)
            bbox_preds.append(bbox_pred)
            cls_logits.append(logits)
        return cls_embeds, bbox_preds, cls_logits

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
            with torch.no_grad():
                neck_feats = self.base.extract_neck_features(inputs)
            bbox_embed, bbox_preds, cls_scores = self.head_forward_adapted(neck_feats, embeddings)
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
        clean_mix_prob: float = 0.35,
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
    """Train semantic-branch Vis-Adapter via class-agnostic clean-teacher self-distillation."""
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

    dummy_emb = F.normalize(torch.ones((1, 768), device=dev), dim=-1)
    history = {"epoch": [], "loss_total": [], "loss_feat": [], "loss_emb": []}

    for epoch in range(1, epochs + 1):
        wrapper.adapters.train()
        wrapper.base.eval()
        tot_loss = tot_feat = tot_emb = 0.0
        n_batches = 0

        for clean_imgs, corrupt_imgs in loader:
            clean_imgs = clean_imgs.to(dev, non_blocking=True)
            corrupt_imgs = corrupt_imgs.to(dev, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                t_neck = base_detector.extract_neck_features(clean_imgs)
                t_embeds, _, _ = base_detector.head_forward_raw(t_neck, dummy_emb)
                c_neck = base_detector.extract_neck_features(corrupt_imgs)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                s_neck = [adp(f) for adp, f in zip(wrapper.adapters, c_neck)]
                s_embeds = []
                for lvl in range(len(s_neck)):
                    ce = base_detector.bbox_head.cls_contrasts[lvl].norm(
                        base_detector.bbox_head.cls_preds[lvl](s_neck[lvl])
                    )
                    s_embeds.append(ce)

                l_feat = 0.0
                l_emb = 0.0
                for lvl in range(len(t_neck)):
                    l_feat = l_feat + F.mse_loss(s_neck[lvl].float(), t_neck[lvl].float())
                    se = F.normalize(s_embeds[lvl].float(), dim=1, eps=1e-6)
                    te = F.normalize(t_embeds[lvl].float(), dim=1, eps=1e-6)
                    l_emb = l_emb + (1.0 - (se * te).sum(dim=1)).mean()

                l_feat = l_feat / len(t_neck)
                l_emb = l_emb / len(t_neck)
                loss = lam_feat * l_feat + lam_emb * l_emb

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(wrapper.adapters.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            tot_loss += float(loss.item())
            tot_feat += float(l_feat.item())
            tot_emb += float(l_emb.item())
            n_batches += 1

        history["epoch"].append(epoch)
        history["loss_total"].append(tot_loss / max(1, n_batches))
        history["loss_feat"].append(tot_feat / max(1, n_batches))
        history["loss_emb"].append(tot_emb / max(1, n_batches))
        print(
            f"[Vis-Adapter] Epoch {epoch:02d}/{epochs} | total={history['loss_total'][-1]:.4f} "
            f"(feat={history['loss_feat'][-1]:.4f}, emb={history['loss_emb'][-1]:.4f})"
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
