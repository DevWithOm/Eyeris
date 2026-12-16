"""
Independent binary retinal IQA model architectures (MobileNetV3-Large and EfficientNet-B0).

Completely separate from the production 5-class DR classifier in `ai_models/classification/`.
Does not load or touch `artifacts/model_weights/best_model.pth`.
"""

from __future__ import annotations

from typing import Tuple

import torch.nn as nn
from torchvision import models

from research.iqa.config import IQAModelConfig


def build_iqa_model(cfg: IQAModelConfig) -> nn.Module:
    """
    Construct a 2-class (0=UNGRADABLE, 1=GRADABLE) retinal IQA backbone with
    a configurable transfer-learning classification head.
    """
    cfg.validate()

    if cfg.architecture == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if cfg.pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        # Standard classifier: [Linear(960, 1280), Hardswish(), Dropout(p=0.2), Linear(1280, 1000)]
        in_features = model.classifier[3].in_features
        model.classifier[2] = nn.Dropout(p=cfg.dropout, inplace=True)
        model.classifier[3] = nn.Linear(in_features=in_features, out_features=cfg.num_classes)
        return model

    if cfg.architecture == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if cfg.pretrained else None
        model = models.efficientnet_b0(weights=weights)
        # Standard classifier: [Dropout(p=0.2), Linear(1280, 1000)]
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=cfg.dropout, inplace=True),
            nn.Linear(in_features=in_features, out_features=cfg.num_classes),
        )
        return model

    raise ValueError(f"Unsupported IQA architecture: {cfg.architecture!r}")


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze backbone feature extractor parameters while keeping classifier head trainable."""
    for name, param in model.named_parameters():
        if name.startswith("classifier."):
            param.requires_grad = True
        else:
            param.requires_grad = trainable


def split_backbone_and_head_params(model: nn.Module) -> Tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Separate backbone feature parameters from classifier head parameters for differential LR."""
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if name.startswith("classifier."):
            head_params.append(param)
        else:
            backbone_params.append(param)
    return backbone_params, head_params


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and currently trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}
