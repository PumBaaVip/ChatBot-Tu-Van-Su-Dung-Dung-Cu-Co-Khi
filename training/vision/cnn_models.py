"""Khởi tạo 5 kiến trúc Deep Learning (ResNet50, MobileNetV2, EfficientNetB0, DenseNet121, VGG16)."""

from __future__ import annotations

import logging
from typing import Dict

import torch.nn as nn
from torchvision import models

LOGGER = logging.getLogger("mech_ai")


def _load_tv_model(architecture: str, pretrained: bool) -> nn.Module:
    arch = architecture.lower().strip()
    builders = {
        "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
        "mobilenet_v2": (models.mobilenet_v2, models.MobileNet_V2_Weights.IMAGENET1K_V2),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
        "densenet121": (models.densenet121, models.DenseNet121_Weights.IMAGENET1K_V1),
        "vgg16": (models.vgg16, models.VGG16_Weights.IMAGENET1K_V1),
    }
    if arch not in builders:
        raise ValueError(f"Kiến trúc không được hỗ trợ: {architecture}. Hợp lệ: {list(builders.keys())}")

    builder_fn, weights_enum = builders[arch]
    if not pretrained:
        return builder_fn(weights=None)
    try:
        return builder_fn(weights=weights_enum)
    except Exception as exc:  # noqa: BLE001
        LOGGER.warning("Không tải được pretrained weights cho %s (%s). Dùng weights ngẫu nhiên.", arch, exc)
        return builder_fn(weights=None)


def _replace_classifier(model: nn.Module, architecture: str, num_classes: int, dropout: float = 0.2) -> nn.Module:
    arch = architecture.lower().strip()
    if arch == "resnet50":
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    elif arch in {"mobilenet_v2", "efficientnet_b0"}:
        in_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    elif arch == "densenet121":
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
    elif arch == "vgg16":
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Kiến trúc không hợp lệ: {architecture}")
    return model


def set_backbone_trainable(model: nn.Module, architecture: str, trainable: bool) -> None:
    arch = architecture.lower().strip()
    for param in model.parameters():
        param.requires_grad = trainable
    head = model.fc if arch == "resnet50" else model.classifier
    for param in head.parameters():
        param.requires_grad = True


def build_model(
    architecture: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    if num_classes < 2:
        raise ValueError(f"Số lớp phải >= 2, nhận được: {num_classes}")
    model = _load_tv_model(architecture=architecture, pretrained=pretrained)
    model = _replace_classifier(model=model, architecture=architecture, num_classes=num_classes, dropout=dropout)
    set_backbone_trainable(model, architecture=architecture, trainable=not freeze_backbone)
    return model


def get_model_parameter_stats(model: nn.Module) -> Dict[str, int]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total_params, "trainable_params": trainable_params}
