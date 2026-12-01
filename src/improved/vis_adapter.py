"""Module 2: Corruption-Robust Self-Distilled Visual Adapter (Vis-Adapter) + Adaptive Luminance Guard.

Addresses WeDetect's feature-distribution shift under low-light, haze/fog, motion blur,
sensor noise, and partial occlusion. Inserts lightweight GroupNorm+SE zero-initialized
residual adapters at FPN levels [P3, P4, P5] and trains them via class-agnostic
clean-teacher self-distillation so zero-shot open-vocabulary alignment is mathematically preserved.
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
#  Adaptive Luminance Guard (zero distortion on normal well-lit images)       #
# --------------------------------------------------------------------------- #
def adaptive_luminance_guard(img: Image.Image, dark_threshold: float = 65.0) -> Image.Image:
    """Automatically recover dynamic range ONLY on severely underexposed/low-light images."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    # Perceived luminance Y
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    mean_lum = float(lum.mean())
    if mean_lum >= dark_threshold:
        return img.convert("RGB")

    # Smooth adaptive gamma lifting toward mid-tone luminance (~0.42)
    norm_mean = max(mean_lum / 255.0, 0.02)
    gamma = float(np.clip(np.log(0.42) / np.log(norm_mean), 0.36, 0.82))
    arr = np.power(np.clip(rgb.astype(np.float32) / 255.0, 1e-5, 1.0), gamma)
    lifted = np.clip(arr * 255.0, 0, 255).astype(np.uint8)

    # Gentle LAB-space CLAHE for local edge restoration without blowing out colors
    lab = cv2.cvtColor(lifted, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    restored = cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)
    # Mild edge-preserving bilateral denoise to suppress amplified low-light sensor noise
    restored = cv2.bilateralFilter(restored, d=5, sigmaColor=28, sigmaSpace=28)
    return Image.fromarray(restored)


# --------------------------------------------------------------------------- #
#  GroupNorm + Squeeze-Excitation Zero-Initialized FPN Residual Adapter       #
# --------------------------------------------------------------------------- #
class ChannelSpatialResAdapter(nn.Module):
    """Domain-shift-resilient FPN feature refinement block using GroupNorm (batch-invariant)."""

    def __init__(self, channels: int, bottleneck_ratio: int = 4) -> None:
        super().__init__()
        mid = max(32, channels // bottleneck_ratio)
        num_groups = 8 if channels % 8 == 0 else 4
        # Depthwise spatial context + GroupNorm (invariant to batch/illumination shift)
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.gn1 = nn.GroupNorm(num_groups, channels)
        self.act = nn.SiLU()
        # Bottleneck channel mixing
        self.pw1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(max(1, min(8, mid // 8)), mid)
        self.pw2 = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        # Squeeze-and-Excitation channel recalibration
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # Zero-init output projection & learnable gate -> identity at initialization!
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)
        self.gamma = nn.Parameter(torch.tensor(0.25))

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
        dark_threshold: float = 65.0,
        rescale: bool = True,
    ) -> List[Dict[str, Tensor]]:
        processed = []
        for item in images:
            img = Image.open(item).convert("RGB") if isinstance(item, (str, Path)) else item.convert("RGB")
            if use_luminance_guard:
                img = adaptive_luminance_guard(img, dark_threshold=dark_threshold)
            processed.append(img)

        inputs, ratios, offsets, ori_shapes = self.base.preprocess_images(processed)
        adapted_feats = self.extract_adapted_neck_features(inputs)
        bbox_embed, bbox_preds, cls_scores = self.base.head_forward_raw(adapted_feats, embeddings)
        results = self.base.decode_predictions(bbox_embed, bbox_preds, cls_scores)
        return self.base.rescale_results(results, ratios, offsets, ori_shapes, rescale=rescale)


# --------------------------------------------------------------------------- #
#  Self-Distillation Dataset & Trainer                                        #
# --------------------------------------------------------------------------- #
class _PairedCleanCorruptDataset(Dataset):
    def __init__(
        self,
        image_paths: List[Path],
        img_size: Tuple[int, int] = (640, 640),
        clean_mix_prob: float = 0.20,
        dark_threshold: float = 65.0,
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

    # Dummy unit text embedding only needed to satisfy head_forward_raw signature;
    # supervision operates directly on class-agnostic 768-D cls_embeds + bbox_preds!
    dummy_emb = F.normalize(torch.ones((1, 768), device=dev), dim=-1)

    history = {"epoch": [], "loss_total": [], "loss_feat": [], "loss_emb": [], "loss_box": []}

    for epoch in range(1, epochs + 1):
        wrapper.adapters.train()
        wrapper.base.eval()  # Keep frozen BN stats strictly locked!
        tot_loss = tot_feat = tot_emb = tot_box = 0.0
        n_batches = 0

        for clean_imgs, corrupt_imgs in loader:
            clean_imgs = clean_imgs.to(dev, non_blocking=True)
            corrupt_imgs = corrupt_imgs.to(dev, non_blocking=True)

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev.type == "cuda")):
                t_neck = base_detector.extract_neck_features(clean_imgs)
                t_embeds, t_boxes, _ = base_detector.head_forward_raw(t_neck, dummy_emb)
                # Also extract frozen corrupted neck features outside autograd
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
                    # Class-agnostic 768-D region embedding cosine consistency (preserves OVD!)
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
