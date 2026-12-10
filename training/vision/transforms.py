"""Chuẩn hóa ảnh đầu vào và pipeline transform cho 5 kiến trúc CNN."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode


@dataclass(frozen=True)
class ModelNormalizationSpec:
    architecture: str
    input_size: Tuple[int, int]
    mean: Tuple[float, float, float]
    std: Tuple[float, float, float]
    interpolation: str


MODEL_NORMALIZATION_SPECS: Dict[str, ModelNormalizationSpec] = {
    "resnet50": ModelNormalizationSpec("resnet50", (224, 224), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear"),
    "mobilenet_v2": ModelNormalizationSpec("mobilenet_v2", (224, 224), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear"),
    "efficientnet_b0": ModelNormalizationSpec("efficientnet_b0", (224, 224), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bicubic"),
    "densenet121": ModelNormalizationSpec("densenet121", (224, 224), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear"),
    "vgg16": ModelNormalizationSpec("vgg16", (224, 224), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), "bilinear"),
}


def get_normalization_spec(architecture: str) -> ModelNormalizationSpec:
    key = architecture.lower().strip()
    if key not in MODEL_NORMALIZATION_SPECS:
        raise ValueError(
            f"Kiến trúc không được hỗ trợ: {architecture}. Hợp lệ: {list(MODEL_NORMALIZATION_SPECS.keys())}"
        )
    return MODEL_NORMALIZATION_SPECS[key]


def standardize_pil_image(image: Image.Image, target_size: Tuple[int, int] = (224, 224)) -> Image.Image:
    fixed = ImageOps.exif_transpose(image)
    rgb = fixed.convert("RGB")
    if rgb.size != target_size:
        rgb = rgb.resize(target_size, Image.Resampling.BICUBIC)
    return rgb


def _resolve_interpolation(name: str) -> InterpolationMode:
    return InterpolationMode.BICUBIC if name == "bicubic" else InterpolationMode.BILINEAR


def build_train_transforms(architecture: str):
    spec = get_normalization_spec(architecture)
    interp = _resolve_interpolation(spec.interpolation)
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(spec.input_size, scale=(0.82, 1.0), ratio=(0.9, 1.1), interpolation=interp),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15, interpolation=interp),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )


def build_eval_transforms(architecture: str):
    spec = get_normalization_spec(architecture)
    interp = _resolve_interpolation(spec.interpolation)
    return transforms.Compose(
        [
            transforms.Resize(spec.input_size, interpolation=interp),
            transforms.ToTensor(),
            transforms.Normalize(mean=spec.mean, std=spec.std),
        ]
    )
