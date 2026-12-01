"""Baseline WeDetect (CVPR 2026) standalone PyTorch implementation."""
from .wedetect_model import (
    COCO_CLASSES_EN,
    COCO_CLASSES_ZH,
    COCO_ID_MAP,
    SimpleYOLOWorldDetector,
    XLMRobertaLanguageBackbone,
    letterbox,
    load_vision_checkpoint,
    load_wedetect_baseline,
)

__all__ = [
    "COCO_CLASSES_EN",
    "COCO_CLASSES_ZH",
    "COCO_ID_MAP",
    "SimpleYOLOWorldDetector",
    "XLMRobertaLanguageBackbone",
    "letterbox",
    "load_vision_checkpoint",
    "load_wedetect_baseline",
]
