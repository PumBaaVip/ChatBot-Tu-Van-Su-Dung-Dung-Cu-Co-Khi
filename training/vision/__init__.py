"""Các thành phần ML Thị giác máy tính (5 kiến trúc CNN, chuẩn hóa ảnh và nhãn tiếng Việt)."""

from training.vision.cnn_models import build_model, get_model_parameter_stats, set_backbone_trainable
from training.vision.labels_vi import VIETNAMESE_TOOL_NAMES, get_vietnamese_label
from training.vision.trainer_utils import resolve_device
from training.vision.transforms import (
    MODEL_NORMALIZATION_SPECS,
    build_eval_transforms,
    build_train_transforms,
    get_normalization_spec,
    standardize_pil_image,
)

__all__ = [
    "build_model",
    "get_model_parameter_stats",
    "set_backbone_trainable",
    "VIETNAMESE_TOOL_NAMES",
    "get_vietnamese_label",
    "resolve_device",
    "MODEL_NORMALIZATION_SPECS",
    "build_eval_transforms",
    "build_train_transforms",
    "get_normalization_spec",
    "standardize_pil_image",
]
