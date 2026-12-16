"""
Retinal Image Quality Assessment (IQA) transforms.

Design principles specific to IQA:
1. Default `crop_borders=False`: Outer dark bezel borders and optic-disc/macula
   field framing carry diagnostic quality cues (e.g., Field definition, partial
   clipping, severe underexposure). Cropping can optionally be ablated cleanly.
2. Training augmentation preserves quality labels strictly:
   Only spatial symmetries (`RandomHorizontalFlip`, `RandomVerticalFlip`, mild
   reflection/black-border-safe rotation) are applied. Intensity jitter, contrast
   scaling, Gaussian blur, and RandomErasing are intentionally OMITTED because they
   corrupt sharpness, illumination, and artifact ground truth.
3. Evaluation transforms are 100% deterministic: Resize -> ToTensor -> ImageNet norm.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from torchvision import transforms

from research.iqa.config import IQATransformConfig


def crop_dark_margins(image: Image.Image, tol: int = 10, min_dim: int = 50) -> Image.Image:
    """Optional retinal margin cropper matching minimum dimension safety guards."""
    arr = np.asarray(image)
    mask = (arr > tol) if arr.ndim == 2 else (arr.max(axis=2) > tol)
    if not np.any(mask):
        return image
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if len(rows) == 0 or len(cols) == 0:
        return image
    ymin, ymax = int(rows[0]), int(rows[-1])
    xmin, xmax = int(cols[0]), int(cols[-1])
    if (ymax - ymin) < min_dim or (xmax - xmin) < min_dim:
        return image
    return image.crop((xmin, ymin, xmax, ymax))


class OptionalBorderCrop:
    """Callable PIL transform applying black-border cropping only when enabled."""

    def __init__(self, enabled: bool = False, tol: int = 10) -> None:
        self.enabled = enabled
        self.tol = tol

    def __call__(self, img: Image.Image) -> Image.Image:
        rgb = img.convert("RGB")
        if self.enabled:
            return crop_dark_margins(rgb, tol=self.tol)
        return rgb


def build_base_resize_transform(cfg: IQATransformConfig) -> transforms.Compose:
    """Deterministic border-crop + resize stage shared identically by train and eval."""
    cfg.validate()
    return transforms.Compose(
        [
            OptionalBorderCrop(enabled=cfg.crop_borders, tol=cfg.crop_tolerance),
            transforms.Resize(
                (cfg.image_size, cfg.image_size),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
        ]
    )


def build_post_resize_train_transforms(cfg: IQATransformConfig) -> transforms.Compose:
    """Label-preserving stochastic augmentations + tensor normalization applied after resize."""
    cfg.validate()
    ops: list[Any] = []
    if cfg.random_horizontal_flip_p > 0:
        ops.append(transforms.RandomHorizontalFlip(p=cfg.random_horizontal_flip_p))
    if cfg.random_vertical_flip_p > 0:
        ops.append(transforms.RandomVerticalFlip(p=cfg.random_vertical_flip_p))
    if cfg.random_rotation_degrees > 0:
        ops.append(
            transforms.RandomRotation(
                degrees=cfg.random_rotation_degrees,
                interpolation=transforms.InterpolationMode.BILINEAR,
                fill=0,
            )
        )
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(cfg.imagenet_mean), std=list(cfg.imagenet_std)),
        ]
    )
    return transforms.Compose(ops)


def build_post_resize_eval_transforms(cfg: IQATransformConfig) -> transforms.Compose:
    """Deterministic ToTensor + ImageNet normalization applied after resize."""
    cfg.validate()
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(cfg.imagenet_mean), std=list(cfg.imagenet_std)),
        ]
    )


def build_train_transforms(cfg: IQATransformConfig) -> transforms.Compose:
    """Build strictly label-preserving retinal training transforms."""
    cfg.validate()
    return transforms.Compose(
        [
            *build_base_resize_transform(cfg).transforms,
            *build_post_resize_train_transforms(cfg).transforms,
        ]
    )


def build_eval_transforms(cfg: IQATransformConfig) -> transforms.Compose:
    """Build deterministic validation, test/evaluation, and inference transforms."""
    cfg.validate()
    return transforms.Compose(
        [
            *build_base_resize_transform(cfg).transforms,
            *build_post_resize_eval_transforms(cfg).transforms,
        ]
    )


def describe_preprocessing(cfg: IQATransformConfig) -> dict[str, Any]:
    """Return structured preprocessing provenance metadata saved alongside checkpoints."""
    return {
        "image_size": [cfg.image_size, cfg.image_size],
        "color_space": "RGB",
        "crop_borders": cfg.crop_borders,
        "crop_tolerance": cfg.crop_tolerance if cfg.crop_borders else None,
        "normalization": {
            "type": "imagenet",
            "mean": list(cfg.imagenet_mean),
            "std": list(cfg.imagenet_std),
        },
        "train_augmentations": {
            "horizontal_flip_p": cfg.random_horizontal_flip_p,
            "vertical_flip_p": cfg.random_vertical_flip_p,
            "rotation_degrees": cfg.random_rotation_degrees,
            "photometric_or_blur_jitter_disabled": True,
        },
        "eval_deterministic": True,
    }
