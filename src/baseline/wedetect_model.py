# Adapted from WeChatCV/WeDetect (deploy/test_coco_pytorch.py), GPL-v3 License.
# Original Paper: Shenghao Fu, Yukun Su, Fengyun Rao, Jing LYU, Xiaohua Xie, Wei-Shi Zheng,
# "WeDetect: Fast Open-Vocabulary Object Detection as Retrieval", CVPR 2026 (arXiv:2512.12309).
"""Standalone pure-PyTorch baseline implementation of WeDetect (CVPR 2026).

This module preserves the exact architecture and pretrained weight mapping of
WeDetect without mmcv/mmdet dependencies:
  - Vision tower   : ConvNeXt backbone -> CSPRepBiFPAN neck -> YOLOWorldHead
  - Language tower : XLM-RoBERTa -> Linear projection -> L2 normalization
  - Retrieval head : BNContrastiveHead (BatchNorm + einsum dot product + scale/bias)

Extensions over the raw reference script (strictly non-mutating for baseline parity):
  - Accepts PIL.Image objects or file paths for zero-I/O stress testing and live demos.
  - Exposes `encode_image_tensor`, `extract_neck_features`, and `head_forward_raw`
    so improved modules (WeDetect-R+) can attach adapters and self-distillation cleanly.
"""

from __future__ import annotations

from collections import OrderedDict
import pickle
import types
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch import Tensor, nn
from torch.nn import Parameter
from torch.nn.modules.utils import _pair
from transformers import AutoConfig, AutoTokenizer, XLMRobertaModel


# --------------------------------------------------------------------------- #
#  COCO Category Vocabularies & ID Mapping                                    #
# --------------------------------------------------------------------------- #
COCO_CLASSES_EN: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

COCO_CLASSES_ZH: List[str] = [
    "人", "自行车", "汽车", "摩托车", "飞机", "公共汽车", "火车", "卡车", "船",
    "交通灯", "消防栓", "停车标志", "停车计费表", "长凳", "鸟", "猫", "狗", "马",
    "羊", "牛", "大象", "熊", "斑马", "长颈鹿", "背包", "雨伞", "手提包", "领带",
    "手提箱", "飞盘", "滑雪板", "滑雪板", "运动球", "风筝", "棒球棒", "棒球手套",
    "滑板", "冲浪板", "网球拍", "瓶子", "酒杯", "杯子", "叉子", "刀", "勺子",
    "碗", "香蕉", "苹果", "三明治", "橙子", "西兰花", "胡萝卜", "热狗", "披萨",
    "甜甜圈", "蛋糕", "椅子", "沙发", "盆栽植物", "床", "餐桌", "厕所",
    "电视显示器", "笔记本电脑", "鼠标", "遥控器", "键盘", "手机", "微波炉",
    "烤箱", "烤面包机", "水槽", "冰箱", "书", "时钟", "花瓶", "剪刀",
    "泰迪熊小熊", "吹风机", "牙刷",
]

COCO_ID_MAP: Dict[int, int] = {
    0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11,
    11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21,
    20: 22, 21: 23, 22: 24, 23: 25, 24: 27, 25: 28, 26: 31, 27: 32, 28: 33,
    29: 34, 30: 35, 31: 36, 32: 37, 33: 38, 34: 39, 35: 40, 36: 41, 37: 42,
    38: 43, 39: 44, 40: 46, 41: 47, 42: 48, 43: 49, 44: 50, 45: 51, 46: 52,
    47: 53, 48: 54, 49: 55, 50: 56, 51: 57, 52: 58, 53: 59, 54: 60, 55: 61,
    56: 62, 57: 63, 58: 64, 59: 65, 60: 67, 61: 70, 62: 72, 63: 73, 64: 74,
    65: 75, 66: 76, 67: 77, 68: 78, 69: 79, 70: 80, 71: 81, 72: 82, 73: 84,
    74: 85, 75: 86, 76: 87, 77: 88, 78: 89, 79: 90,
}

COCO_ID_TO_CONTIGUOUS: Dict[int, int] = {v: k for k, v in COCO_ID_MAP.items()}


# --------------------------------------------------------------------------- #
#  Pre-processing & Filtering Helpers                                         #
# --------------------------------------------------------------------------- #
def letterbox(
    img: Image.Image,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114),
    scale_up: bool = True,
) -> Tuple[Image.Image, float, Tuple[float, float]]:
    """Resize a PIL image while keeping aspect ratio via symmetric padding."""
    shape = img.size  # (w, h)
    target_wh = (new_shape[1], new_shape[0])

    r = min(target_wh[0] / shape[0], target_wh[1] / shape[1])
    if not scale_up:
        r = min(r, 1.0)

    new_unpad = (int(round(shape[0] * r)), int(round(shape[1] * r)))
    img_resized = img.resize(new_unpad, Image.Resampling.BILINEAR)

    dw, dh = target_wh[0] - new_unpad[0], target_wh[1] - new_unpad[1]
    left, top = dw // 2, dh // 2

    img_letterboxed = Image.new("RGB", target_wh, color)
    img_letterboxed.paste(img_resized, (left, top))
    return img_letterboxed, r, (dw / 2.0, dh / 2.0)


def filter_scores_and_topk(
    scores: Tensor,
    score_thr: float,
    topk: int,
    results: Optional[Union[dict, list, Tensor]] = None,
):
    """Filter multi-class score matrix by threshold and retain global top-k."""
    valid_mask = scores > score_thr
    scores = scores[valid_mask]
    valid_idxs = torch.nonzero(valid_mask)

    num_topk = min(topk, valid_idxs.size(0))
    scores, idxs = scores.sort(descending=True)
    scores = scores[:num_topk]
    topk_idxs = valid_idxs[idxs[:num_topk]]
    keep_idxs, labels = topk_idxs.unbind(dim=1)

    filtered_results = None
    if results is not None:
        if isinstance(results, dict):
            filtered_results = {k: v[keep_idxs] for k, v in results.items()}
        elif isinstance(results, list):
            filtered_results = [result[keep_idxs] for result in results]
        elif isinstance(results, torch.Tensor):
            filtered_results = results[keep_idxs]
        else:
            raise NotImplementedError(f"Unsupported results type: {type(results)}")
    return scores, labels, keep_idxs, filtered_results


# --------------------------------------------------------------------------- #
#  Safe Checkpoint Loader (Bypasses mmengine/mmdet pickle metadata stubs)     #
# --------------------------------------------------------------------------- #
class _SafeStubMeta(type):
    """Allow arbitrary class-level attribute/method lookups (e.g. `.min`, Enum members) during unpickling."""

    def __getattr__(cls, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return cls


class _MMEngineSafeStub(dict, metaclass=_SafeStubMeta):
    """Harmless stub absorbing mmengine/mmdet/mmcv metadata objects inside checkpoints."""

    def __init__(self, *args, **kwargs):
        super().__init__()

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)

    def __call__(self, *args, **kwargs):
        return _MMEngineSafeStub()

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _MMEngineSafeStub()

    def append(self, item):
        pass

    def extend(self, items):
        pass


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        # Always stub mmengine/mmcv/mmdet/mmpretrain metadata classes
        if module.startswith(("mmengine", "mmcv", "mmdet", "mmpretrain")):
            return _MMEngineSafeStub
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            return _MMEngineSafeStub


def _make_safe_pickle_module() -> types.ModuleType:
    mod = types.ModuleType("_safe_pickle")
    for attr in dir(pickle):
        setattr(mod, attr, getattr(pickle, attr))
    mod.Unpickler = _SafeUnpickler
    return mod


def safe_load_state_dict(ckpt_path: Union[str, Path]) -> Dict[str, Tensor]:
    """Load `state_dict` from a WeDetect/mmengine checkpoint without requiring mmengine."""
    raw = torch.load(
        str(ckpt_path),
        map_location="cpu",
        weights_only=False,
        pickle_module=_make_safe_pickle_module(),
    )
    return raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw


# --------------------------------------------------------------------------- #
#  Language Tower : XLM-RoBERTa                                               #
# --------------------------------------------------------------------------- #
class XLMRobertaLanguageBackbone(nn.Module):
    """WeDetect dual-tower language encoder built on XLM-RoBERTa."""

    def __init__(
        self,
        model_name: str,
        ckpt_path: Optional[str] = None,
        frozen_modules: Tuple[str, ...] = (),
        dropout: float = 0.0,
        preloaded_state_dict: Optional[Dict[str, Tensor]] = None,
    ) -> None:
        super().__init__()
        self.frozen_modules = frozen_modules
        cfg = AutoConfig.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = XLMRobertaModel(cfg)
        self.language_dim = cfg.hidden_size
        if "large" in model_name.lower():
            self.head = nn.Linear(1024, 768, bias=True)
        else:
            self.head = nn.Linear(768, 768, bias=True)

        # Load language-tower weights directly from the WeDetect checkpoint
        new_state_dict: OrderedDict[str, Tensor] = OrderedDict()
        state_dict = preloaded_state_dict if preloaded_state_dict is not None else safe_load_state_dict(ckpt_path)
        for k, v in state_dict.items():
            if k.startswith("backbone.text_model."):
                name = k.split("backbone.text_model.")[-1]
                new_state_dict[name] = v
        msg = self.load_state_dict(new_state_dict, strict=False)
        critical_missing = [
            k for k in msg.missing_keys if any(tok in k for tok in ("encoder.", "head.", "word_embeddings"))
        ]
        if critical_missing:
            raise RuntimeError(f"Critical missing text-encoder weights: {critical_missing}")
        print(f"[WeDetect TextTower] Loaded weights from {ckpt_path or 'preloaded'}: {msg}")

    def forward(self, text: Sequence[str], batch_size: int = 128) -> Tensor:
        """Encode a list of text prompts into 768-D embeddings (unnormalized)."""
        all_feats = []
        device = next(self.parameters()).device
        for start in range(0, len(text), batch_size):
            chunk = list(text[start : start + batch_size])
            tokens = self.tokenizer(text=chunk, return_tensors="pt", padding=True, truncation=True)
            tokens = {k: v.to(device) for k, v in tokens.items()}
            txt_feats = self.model(**tokens)["last_hidden_state"][:, 0]
            txt_feats = self.head(txt_feats)
            all_feats.append(txt_feats)
        return torch.cat(all_feats, dim=0)

    @torch.no_grad()
    def encode_normalized(self, text: Sequence[str], batch_size: int = 128) -> Tensor:
        """Encode and L2-normalize class prompts for retrieval."""
        feats = self.forward(text, batch_size=batch_size)
        return F.normalize(feats, dim=-1, p=2)


# --------------------------------------------------------------------------- #
#  Vision Tower : ConvNeXt Backbone                                           #
# --------------------------------------------------------------------------- #
class LayerNorm(nn.Module):
    """LayerNorm supporting channels_last or channels_first."""

    def __init__(self, normalized_shape: int, eps: float = 1e-6, data_format: str = "channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ("channels_last", "channels_first"):
            raise NotImplementedError(f"Unsupported data_format: {data_format}")
        self.normalized_shape = (normalized_shape,)

    def forward(self, x: Tensor) -> Tensor:
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class Block(nn.Module):
    """ConvNeXt residual block."""

    def __init__(self, dim: int, drop_path: float = 0.0, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)
        return identity + x


class ConvNeXt(nn.Module):
    """Hierarchical 4-stage ConvNeXt backbone."""

    DEPTHS = {
        "tiny": [3, 3, 9, 3],
        "base": [3, 3, 27, 3],
        "large": [3, 3, 27, 3],
    }
    DIMS = {
        "tiny": [96, 192, 384, 768],
        "base": [128, 256, 512, 1024],
        "large": [192, 384, 768, 1536],
    }

    def __init__(self, model_name: str):
        super().__init__()
        if model_name not in self.DEPTHS:
            raise ValueError(f"Unknown ConvNeXt variant: {model_name}")
        depths = self.DEPTHS[model_name]
        dims = self.DIMS[model_name]

        self.downsample_layers = nn.ModuleList()
        stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            self.downsample_layers.append(
                nn.Sequential(
                    LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                )
            )

        self.stages = nn.ModuleList()
        for i in range(4):
            stage = nn.Sequential(*[Block(dim=dims[i], layer_scale_init_value=1e-6) for _ in range(depths[i])])
            self.stages.append(stage)

    def forward(self, x: Tensor) -> Tuple[Tensor, ...]:
        outputs = []
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
            outputs.append(x)
        return tuple(outputs)


# --------------------------------------------------------------------------- #
#  Vision Tower : CSPRepBiFPAN Neck                                           #
# --------------------------------------------------------------------------- #
_ACTIVATIONS = {
    "relu": nn.ReLU(),
    "silu": nn.SiLU(),
    "hardswish": nn.Hardswish(),
}


class ConvModule_torch(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, activation_type, padding=None, groups=1, bias=False):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation_type = activation_type
        if activation_type is not None:
            self.act = _ACTIVATIONS.get(activation_type)

    def forward(self, x: Tensor) -> Tensor:
        if self.activation_type is None:
            return self.bn(self.conv(x))
        return self.act(self.bn(self.conv(x)))


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, groups=1, bias=False):
        super().__init__()
        self.block = ConvModule_torch(in_channels, out_channels, kernel_size, stride, "relu", padding, groups, bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ConvBNSiLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, groups=1, bias=False):
        super().__init__()
        self.block = ConvModule_torch(in_channels, out_channels, kernel_size, stride, "silu", padding, groups, bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class BottleRep(nn.Module):
    def __init__(self, in_channels, out_channels, basic_block, weight=False):
        super().__init__()
        self.conv1 = basic_block(in_channels, out_channels)
        self.conv2 = basic_block(out_channels, out_channels)
        self.shortcut = in_channels == out_channels
        self.alpha = Parameter(torch.ones(1)) if weight else 1.0

    def forward(self, x: Tensor) -> Tensor:
        outputs = self.conv2(self.conv1(x))
        return outputs + self.alpha * x if self.shortcut else outputs


class RepBlock(nn.Module):
    def __init__(self, in_channels, out_channels, block, basic_block, n=1):
        super().__init__()
        self.conv1 = BottleRep(in_channels, out_channels, basic_block=basic_block, weight=True)
        n = n // 2
        self.block = (
            nn.Sequential(*(BottleRep(out_channels, out_channels, basic_block=basic_block, weight=True) for _ in range(n - 1)))
            if n > 1
            else None
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        if self.block is not None:
            x = self.block(x)
        return x


class BepC3(nn.Module):
    def __init__(self, in_channels, out_channels, n=1, e=0.5):
        super().__init__()
        c_ = int(out_channels * e)
        self.cv1 = ConvBNSiLU(in_channels, c_, 1, 1)
        self.cv2 = ConvBNSiLU(in_channels, c_, 1, 1)
        self.cv3 = ConvBNSiLU(2 * c_, out_channels, 1, 1)
        self.m = RepBlock(in_channels=c_, out_channels=c_, n=n, block=BottleRep, basic_block=ConvBNSiLU)

    def forward(self, x: Tensor) -> Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class Transpose(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=2, stride=2):
        super().__init__()
        self.upsample_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.upsample_transpose(x)


class BiFusion(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.cv1 = ConvBNReLU(in_channels[0], out_channels, 1, 1)
        self.cv2 = ConvBNReLU(in_channels[1], out_channels, 1, 1)
        self.cv3 = ConvBNReLU(out_channels * 3, out_channels, 1, 1)
        self.upsample = Transpose(in_channels=out_channels, out_channels=out_channels)
        self.downsample = ConvBNReLU(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=2)

    def forward(self, x: Sequence[Tensor]) -> Tensor:
        x0 = self.upsample(x[0])
        x1 = self.cv1(x[1])
        x2 = self.downsample(self.cv2(x[2]))
        return self.cv3(torch.cat((x0, x1, x2), dim=1))


class CSPRepBiFPANNeck(nn.Module):
    def __init__(self, model_size: str, scale_factor: float = 0.75):
        super().__init__()
        channels_list = [64, 128, 256, 512, 1024, 256, 128, 128, 256, 256, 512]
        if model_size in ("small", "base", "large"):
            num_repeats = [1, 6, 12, 18, 6, 12, 12, 12, 12]
        elif model_size == "tiny":
            num_repeats = [1, 6, 12, 18, 6, 6, 6, 6, 6]
        else:
            raise ValueError(f"Unknown neck variant: {model_size}")
        csp_e = 0.5

        def c(i: int) -> int:
            return int(channels_list[i] * scale_factor)

        self.reduce_layer0 = ConvBNReLU(c(4), c(5), kernel_size=1, stride=1)
        self.Bifusion0 = BiFusion(in_channels=[c(3), c(2)], out_channels=c(5))
        self.Rep_p4 = BepC3(c(5), c(5), n=num_repeats[5], e=csp_e)

        self.reduce_layer1 = ConvBNReLU(c(5), c(6), kernel_size=1, stride=1)
        self.Bifusion1 = BiFusion(in_channels=[c(2), c(1)], out_channels=c(6))
        self.Rep_p3 = BepC3(c(6), c(6), n=num_repeats[6], e=csp_e)

        self.downsample2 = ConvBNReLU(c(6), c(7), kernel_size=3, stride=2)
        self.Rep_n3 = BepC3(c(6) + c(7), c(8), n=num_repeats[7], e=csp_e)

        self.downsample1 = ConvBNReLU(c(8), c(9), kernel_size=3, stride=2)
        self.Rep_n4 = BepC3(c(5) + c(9), c(10), n=num_repeats[8], e=csp_e)

    def forward(self, inputs: Tuple[Tensor, ...]) -> List[Tensor]:
        (x3, x2, x1, x0) = inputs
        fpn_out0 = self.reduce_layer0(x0)
        f_concat_layer0 = self.Bifusion0([fpn_out0, x1, x2])
        f_out0 = self.Rep_p4(f_concat_layer0)

        fpn_out1 = self.reduce_layer1(f_out0)
        f_concat_layer1 = self.Bifusion1([fpn_out1, x2, x3])
        pan_out2 = self.Rep_p3(f_concat_layer1)

        down_feat1 = self.downsample2(pan_out2)
        p_concat_layer1 = torch.cat([down_feat1, fpn_out1], 1)
        pan_out1 = self.Rep_n3(p_concat_layer1)

        down_feat0 = self.downsample1(pan_out1)
        p_concat_layer2 = torch.cat([down_feat0, fpn_out0], 1)
        pan_out0 = self.Rep_n4(p_concat_layer2)

        return [pan_out2, pan_out1, pan_out0]


# --------------------------------------------------------------------------- #
#  Detection Head & Retrieval Similarity                                      #
# --------------------------------------------------------------------------- #
class BNContrastiveHead(nn.Module):
    def __init__(self, embed_dims: int, use_einsum: bool = True) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims, momentum=0.03, eps=0.001)
        self.bias = nn.Parameter(torch.zeros([]))
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))
        self.use_einsum = use_einsum

    def forward(self, x: Tensor, w: Tensor) -> Tensor:
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class YOLOWorldHeadModule(nn.Module):
    def __init__(self, embed_dims: int, in_channels: List[int], use_bn_head: bool = True, use_einsum: bool = True) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.use_bn_head = use_bn_head
        self.use_einsum = use_einsum
        self.reg_max = 16
        self.in_channels = in_channels
        self.featmap_strides = [8, 16, 32]
        self.num_levels = len(in_channels)

        self.cls_preds = nn.ModuleList()
        self.reg_preds = nn.ModuleList()
        self.cls_contrasts = nn.ModuleList()
        cls_out_channels = 256
        reg_out_channels = max(16, in_channels[0] // 4, self.reg_max * 4)

        for i in range(self.num_levels):
            self.reg_preds.append(
                nn.Sequential(
                    nn.Conv2d(in_channels[i], reg_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(reg_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(reg_out_channels, reg_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(reg_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(reg_out_channels, 4 * self.reg_max, 1),
                )
            )
            self.cls_preds.append(
                nn.Sequential(
                    nn.Conv2d(in_channels[i], cls_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(cls_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(cls_out_channels, cls_out_channels, 3, 1, 1, bias=False),
                    nn.BatchNorm2d(cls_out_channels, momentum=0.03, eps=0.001),
                    nn.SiLU(),
                    nn.Conv2d(cls_out_channels, embed_dims, 1),
                )
            )
            self.cls_contrasts.append(BNContrastiveHead(embed_dims, use_einsum=use_einsum))

        self.register_buffer("proj", torch.arange(self.reg_max, dtype=torch.float), persistent=False)


class MlvlPointGenerator:
    def __init__(self, strides: Sequence[int], offset: float = 0.5) -> None:
        self.strides = [_pair(s) for s in strides]
        self.offset = offset

    @property
    def num_levels(self) -> int:
        return len(self.strides)

    def grid_priors(self, featmap_sizes: List[Tuple[int, int]], dtype=torch.float32, device="cuda") -> List[Tensor]:
        priors = []
        for i, (feat_h, feat_w) in enumerate(featmap_sizes):
            stride_w, stride_h = self.strides[i]
            shift_x = ((torch.arange(0, feat_w, device=device) + self.offset) * stride_w).to(dtype)
            shift_y = ((torch.arange(0, feat_h, device=device) + self.offset) * stride_h).to(dtype)
            yy, xx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            priors.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1))
        return priors


def distance2bbox(points: Tensor, distance: Tensor) -> Tensor:
    x1 = points[..., 0] - distance[..., 0]
    y1 = points[..., 1] - distance[..., 1]
    x2 = points[..., 0] + distance[..., 2]
    y2 = points[..., 1] + distance[..., 3]
    return torch.stack([x1, y1, x2, y2], dim=-1)


# --------------------------------------------------------------------------- #
#  Full Detector (Vision Tower + Decode + NMS)                                #
# --------------------------------------------------------------------------- #
class SimpleYOLOWorldDetector(nn.Module):
    """Pure-PyTorch implementation of WeDetect's vision tower and decoder."""

    _VARIANTS = {
        "tiny": dict(scale_factor=0.75, in_channels=[96, 192, 384], prompt_dim=768, img_size=(640, 640)),
        "base": dict(scale_factor=1.0, in_channels=[128, 256, 512], prompt_dim=768, img_size=(640, 640)),
        "large": dict(scale_factor=1.5, in_channels=[192, 384, 768], prompt_dim=768, img_size=(1280, 1280)),
    }

    def __init__(
        self,
        backbone_size: str = "base",
        score_thr: float = 0.001,
        nms_iou: float = 0.7,
        pre_nms_topk: int = 30000,
        post_nms_topk: int = 300,
    ) -> None:
        super().__init__()
        if backbone_size not in self._VARIANTS:
            raise ValueError(f"Unknown variant: {backbone_size}")
        v = self._VARIANTS[backbone_size]
        self.backbone_size = backbone_size
        self.img_size = v["img_size"]
        self.in_channels = v["in_channels"]
        self.score_thr = score_thr
        self.nms_iou = nms_iou
        self.pre_nms_topk = pre_nms_topk
        self.post_nms_topk = post_nms_topk

        self.backbone = ConvNeXt(backbone_size)
        self.neck = CSPRepBiFPANNeck(backbone_size, v["scale_factor"])
        self.bbox_head = YOLOWorldHeadModule(
            embed_dims=v["prompt_dim"], in_channels=v["in_channels"], use_bn_head=True, use_einsum=True
        )
        self.prior_generator = MlvlPointGenerator(strides=[8, 16, 32], offset=0.5)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def preprocess_images(
        self, images: Sequence[Union[str, Path, Image.Image]]
    ) -> Tuple[Tensor, List[float], List[Tuple[float, float]], List[Tuple[int, int]]]:
        """Letterbox and stack PIL images or file paths into a GPU-ready batch tensor."""
        inputs, ratios, offsets, ori_shapes = [], [], [], []
        for item in images:
            img = Image.open(item).convert("RGB") if isinstance(item, (str, Path)) else item.convert("RGB")
            width, height = img.size
            ori_shapes.append((height, width))
            lb_img, ratio, offset = letterbox(img, self.img_size)
            tensor = torch.from_numpy(np.array(lb_img)).permute(2, 0, 1).float() / 255.0
            inputs.append(tensor)
            ratios.append(ratio)
            offsets.append(offset)
        return torch.stack(inputs, dim=0).to(self.device), ratios, offsets, ori_shapes

    def extract_neck_features(self, inputs: Tensor) -> List[Tensor]:
        """Run ConvNeXt backbone + CSPRepBiFPAN neck -> [P3, P4, P5]."""
        return self.neck(self.backbone(inputs))

    def head_module_forward_single(self, img_feat, cls_pred, reg_pred, cls_contrast, embeddings):
        module = self.bbox_head
        b, _, h, w = img_feat.shape

        cls_embed = cls_contrast.norm(cls_pred(img_feat))
        cls_logits = torch.einsum("bchw,kc->bkhw", cls_embed, embeddings)
        cls_logits = cls_logits * cls_contrast.logit_scale.exp() + cls_contrast.bias

        bbox_dist_preds = reg_pred(img_feat)
        bbox_dist_preds = bbox_dist_preds.reshape([-1, 4, module.reg_max, h * w]).permute(0, 3, 1, 2)
        bbox_preds = bbox_dist_preds.softmax(3).matmul(module.proj.view([-1, 1])).squeeze(-1)
        bbox_preds = bbox_preds.transpose(1, 2).reshape(b, -1, h, w)
        return cls_embed, bbox_preds, cls_logits

    def head_forward_raw(self, img_feats: List[Tensor], embeddings: Tensor):
        """Return raw multi-level (cls_embeds, bbox_preds, cls_logits) for training/distillation."""
        cls_embeds, bbox_preds, cls_logits = [], [], []
        for i in range(len(img_feats)):
            ce, bp, cl = self.head_module_forward_single(
                img_feats[i],
                self.bbox_head.cls_preds[i],
                self.bbox_head.reg_preds[i],
                self.bbox_head.cls_contrasts[i],
                embeddings,
            )
            cls_embeds.append(ce)
            bbox_preds.append(bp)
            cls_logits.append(cl)
        return cls_embeds, bbox_preds, cls_logits

    def decode_predictions(self, bbox_embed, bbox_preds, cls_scores) -> List[Dict[str, Tensor]]:
        txt_channel = bbox_embed[0].shape[1]
        num_imgs = bbox_embed[0].shape[0]
        featmap_sizes = [x.shape[2:] for x in bbox_preds]
        mlvl_priors = self.prior_generator.grid_priors(featmap_sizes, dtype=bbox_embed[0].dtype, device=bbox_embed[0].device)
        flatten_priors = torch.cat(mlvl_priors)
        mlvl_strides = [
            flatten_priors.new_full((featmap_size.numel(),), stride)
            for featmap_size, stride in zip(featmap_sizes, self.bbox_head.featmap_strides)
        ]
        flatten_stride = torch.cat(mlvl_strides)

        flatten_bbox_embed = torch.cat([x.permute(0, 2, 3, 1).reshape(num_imgs, -1, txt_channel) for x in bbox_embed], dim=1)
        flatten_cls_scores = torch.cat(
            [s.permute(0, 2, 3, 1).reshape(num_imgs, -1, cls_scores[0].shape[1]) for s in cls_scores], dim=1
        ).sigmoid()
        flatten_bbox_preds = torch.cat([p.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4) for p in bbox_preds], dim=1)
        flatten_bbox_preds = flatten_bbox_preds * flatten_stride[None, :, None]
        flatten_decoded_bbox = distance2bbox(flatten_priors[None], flatten_bbox_preds)

        results_list = []
        for bbox, embed, scores in zip(flatten_decoded_bbox, flatten_bbox_embed, flatten_cls_scores):
            scores, labels, keep_idxs, _ = filter_scores_and_topk(scores, self.score_thr, self.pre_nms_topk)
            bbox = bbox[keep_idxs]
            embed = embed[keep_idxs]
            idx = torchvision.ops.batched_nms(bbox.float(), scores.float(), labels, self.nms_iou)[: self.post_nms_topk]
            results_list.append(
                {
                    "bboxes": bbox[idx],
                    "embeddings": embed[idx],
                    "scores": scores[idx],
                    "labels": labels[idx],
                }
            )
        return results_list

    def rescale_results(self, results, ratios, offsets, ori_shapes, rescale: bool = True):
        for i in range(len(results)):
            results[i]["bboxes"] = results[i]["bboxes"] - results[i]["bboxes"].new_tensor(
                [offsets[i][0], offsets[i][1], offsets[i][0], offsets[i][1]]
            )
            if rescale:
                results[i]["bboxes"] = results[i]["bboxes"] / ratios[i]
            results[i]["bboxes"][:, 0::2].clamp_(0, ori_shapes[i][1])
            results[i]["bboxes"][:, 1::2].clamp_(0, ori_shapes[i][0])
        return results

    def forward(
        self,
        images: Sequence[Union[str, Path, Image.Image]],
        embeddings: Tensor,
        rescale: bool = True,
    ) -> List[Dict[str, Tensor]]:
        inputs, ratios, offsets, ori_shapes = self.preprocess_images(images)
        neck_feats = self.extract_neck_features(inputs)
        bbox_embed, bbox_preds, cls_scores = self.head_forward_raw(neck_feats, embeddings)
        results = self.decode_predictions(bbox_embed, bbox_preds, cls_scores)
        return self.rescale_results(results, ratios, offsets, ori_shapes, rescale=rescale)


# --------------------------------------------------------------------------- #
#  Checkpoint Remapping & Loader                                              #
# --------------------------------------------------------------------------- #
def load_vision_checkpoint(
    model: SimpleYOLOWorldDetector,
    model_path: Optional[str] = None,
    preloaded_state_dict: Optional[Dict[str, Tensor]] = None,
) -> SimpleYOLOWorldDetector:
    """Remap an mmdet WeDetect checkpoint into SimpleYOLOWorldDetector."""
    checkpoint = dict(preloaded_state_dict if preloaded_state_dict is not None else safe_load_state_dict(model_path))

    for key in list(checkpoint.keys()):
        if "backbone" in key:
            new_key = key.replace("backbone.image_model.model.", "backbone.")
            checkpoint[new_key] = checkpoint.pop(key)
    for key in list(checkpoint.keys()):
        if key.startswith("backbone.text_model."):
            checkpoint.pop(key)
    for key in list(checkpoint.keys()):
        if "bbox_head" in key:
            new_key = key.replace("bbox_head.head_module.", "bbox_head.")
            new_key = new_key.replace("0.2.", "0.6.").replace("1.2.", "1.6.").replace("2.2.", "2.6.")
            new_key = new_key.replace("1.bn", "4").replace("1.conv", "3")
            new_key = new_key.replace("0.bn", "1").replace("0.conv", "0")
            checkpoint[new_key] = checkpoint.pop(key)

    msg = model.load_state_dict(checkpoint, strict=False)
    print(f"[WeDetect VisionTower] Loaded weights from {model_path or 'preloaded'}: {msg}")
    return model


def load_wedetect_baseline(
    checkpoint_path: str,
    variant: str = "base",
    language_model: str = "FacebookAI/xlm-roberta-base",
    device: str = "cuda",
    score_thr: float = 0.001,
    nms_iou: float = 0.7,
) -> Tuple[SimpleYOLOWorldDetector, XLMRobertaLanguageBackbone]:
    """Convenience loader returning both (vision_detector, text_encoder) in eval mode."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    shared_state = safe_load_state_dict(checkpoint_path)
    text_encoder = XLMRobertaLanguageBackbone(
        language_model, checkpoint_path, preloaded_state_dict=shared_state
    ).to(dev).eval()
    detector = SimpleYOLOWorldDetector(variant, score_thr=score_thr, nms_iou=nms_iou)
    load_vision_checkpoint(detector, checkpoint_path, preloaded_state_dict=shared_state)
    detector = detector.to(dev).eval()
    return detector, text_encoder
