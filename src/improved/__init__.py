"""WeDetect-R+ improved modules: CL-Adapter, Vis-Adapter, and SA-WBF."""
from .cl_adapter import CrossLingualResidualAdapter, encode_with_cl_adapter, train_cl_adapter
from .sa_wbf import WeDetectRPlusDetector, semantic_conflict_suppression, weighted_box_fusion_single
from .vis_adapter import (
    ChannelSpatialResAdapter,
    WeDetectVisAdapterWrapper,
    adaptive_luminance_guard,
    train_vis_adapter,
)

__all__ = [
    "CrossLingualResidualAdapter",
    "encode_with_cl_adapter",
    "train_cl_adapter",
    "ChannelSpatialResAdapter",
    "WeDetectVisAdapterWrapper",
    "adaptive_luminance_guard",
    "train_vis_adapter",
    "WeDetectRPlusDetector",
    "semantic_conflict_suppression",
    "weighted_box_fusion_single",
]
