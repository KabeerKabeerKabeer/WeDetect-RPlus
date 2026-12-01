"""Physically grounded photometric, atmospheric, and occlusion stress-test corruptions.

Every evaluation corruption is deterministic given `(img, seed)` so Baseline WeDetect
and all WeDetect-R+ ablation variants are evaluated on the exact same pixel arrays.
"""

from __future__ import annotations

import io
from typing import Optional

import cv2
import numpy as np
from PIL import Image

STRESS_REGIMES = (
    "clean",
    "low_light",
    "fog_blur",
    "occlusion_noise",
)


def _motion_blur_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), dtype=np.float32)
    k[length // 2, :] = 1.0
    center = (length / 2.0 - 0.5, length / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    s = k.sum()
    return k / s if s > 1e-6 else np.eye(length, dtype=np.float32) / length


def apply_low_light(img: Image.Image, seed: int = 42, gamma: float = 2.7, gain: float = 0.50, noise_std: float = 0.032) -> Image.Image:
    """Simulate dark/night scenes: gamma exposure drop + low-light shot/read noise + subtle cool cast."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    # Non-linear exposure compression + slight night-time color temperature shift
    dark = gain * np.power(np.clip(arr, 1e-5, 1.0), gamma)
    tint = np.array([0.92, 0.96, 1.08], dtype=np.float32).reshape(1, 1, 3)
    dark = dark * tint
    # Signal-dependent shot noise + Gaussian sensor read noise
    shot = rng.normal(0.0, np.sqrt(np.clip(dark, 0.0, 1.0)) * noise_std * 0.8)
    read = rng.normal(0.0, noise_std * 0.65, size=dark.shape)
    out = np.clip((dark + shot + read) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_fog_motion_blur(
    img: Image.Image,
    seed: int = 42,
    transmission: float = 0.48,
    airlight: float = 0.87,
    blur_len: int = 11,
) -> Image.Image:
    """Simulate atmospheric haze (Koschmieder scattering model) + directional camera motion blur."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # Spatially varying atmospheric depth veil (stronger haze toward upper background)
    y_grad = np.linspace(0.85, 1.15, h, dtype=np.float32)[:, None, None]
    t_map = np.clip(transmission * y_grad, 0.25, 0.85)
    hazy = arr * t_map + airlight * (1.0 - t_map)

    angle = float(rng.uniform(-35.0, 35.0))
    kernel = _motion_blur_kernel(blur_len, angle)
    blurred = cv2.filter2D(hazy, -1, kernel)
    out = np.clip(blurred * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def apply_occlusion_noise(
    img: Image.Image,
    seed: int = 42,
    num_blocks: int = 3,
    noise_sigma: float = 18.0,
    jpeg_quality: int = 22,
) -> Image.Image:
    """Simulate structured foreground occlusion + sensor noise + low-bitrate JPEG compression."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape

    # Structured rectangular occluders covering ~12-18% total area
    for _ in range(num_blocks):
        bh = int(rng.uniform(0.14, 0.26) * h)
        bw = int(rng.uniform(0.14, 0.26) * w)
        y0 = int(rng.integers(0, max(1, h - bh)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        fill = rng.uniform(25.0, 95.0, size=(1, 1, 3))
        arr[y0 : y0 + bh, x0 : x0 + bw] = fill

    # Additive Gaussian sensor noise
    arr = arr + rng.normal(0.0, noise_sigma, size=arr.shape)
    noisy_img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # Heavy JPEG compression artifacts
    buf = io.BytesIO()
    noisy_img.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def apply_corruption(img: Image.Image, regime: str, seed: int = 42) -> Image.Image:
    """Dispatch deterministic stress-test corruption by regime name."""
    if regime == "clean":
        return img.convert("RGB")
    if regime == "low_light":
        return apply_low_light(img, seed=seed)
    if regime == "fog_blur":
        return apply_fog_motion_blur(img, seed=seed)
    if regime == "occlusion_noise":
        return apply_occlusion_noise(img, seed=seed)
    raise ValueError(f"Unknown corruption regime: {regime}")


def apply_random_training_corruption(
    img: Image.Image,
    rng: Optional[np.random.Generator] = None,
    clean_prob: float = 0.20,
) -> Image.Image:
    """Stochastic multi-corruption augmentation used ONLY during Vis-Adapter self-distillation."""
    if rng is None:
        rng = np.random.default_rng()
    if rng.random() < clean_prob:
        return img.convert("RGB")

    mode = int(rng.integers(0, 4))
    seed = int(rng.integers(0, 2**31 - 1))
    if mode == 0:
        return apply_low_light(
            img,
            seed=seed,
            gamma=float(rng.uniform(1.8, 3.2)),
            gain=float(rng.uniform(0.35, 0.70)),
            noise_std=float(rng.uniform(0.015, 0.045)),
        )
    if mode == 1:
        return apply_fog_motion_blur(
            img,
            seed=seed,
            transmission=float(rng.uniform(0.35, 0.68)),
            airlight=float(rng.uniform(0.78, 0.94)),
            blur_len=int(rng.choice([5, 7, 9, 11, 13])),
        )
    if mode == 2:
        return apply_occlusion_noise(
            img,
            seed=seed,
            num_blocks=int(rng.integers(2, 5)),
            noise_sigma=float(rng.uniform(10.0, 26.0)),
            jpeg_quality=int(rng.integers(15, 40)),
        )
    # Compound corruption (mild low-light + mild blur/noise)
    tmp = apply_low_light(
        img,
        seed=seed,
        gamma=float(rng.uniform(1.6, 2.4)),
        gain=float(rng.uniform(0.50, 0.78)),
        noise_std=float(rng.uniform(0.01, 0.03)),
    )
    return apply_fog_motion_blur(
        tmp,
        seed=seed + 1,
        transmission=float(rng.uniform(0.55, 0.80)),
        airlight=float(rng.uniform(0.75, 0.90)),
        blur_len=int(rng.choice([5, 7, 9])),
    )
