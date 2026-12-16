"""Isolated research U-Net model, losses, seed control, and strict checkpointing."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.vision.segmentation.idrid_dataset import LESION_CLASSES


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Set reproducible random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class DoubleConv(nn.Module):
    """Two consecutive 3x3 convolutions with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    """Downscaling with MaxPool2d followed by DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_ch, out_ch, dropout=dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    """Upscaling, skip-connection concatenation, and DoubleConv."""

    def __init__(self, in_ch: int, out_ch: int, bilinear: bool = True) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class ResearchUNet(nn.Module):
    """Configurable 4-stage research U-Net for multi-label retinal lesion segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 4,
        base_channels: int = 32,
        bilinear: bool = True,
        dropout: float = 0.0,
        classes: Sequence[str] = LESION_CLASSES,
    ) -> None:
        super().__init__()
        if len(classes) != num_classes:
            raise ValueError(f"len(classes)={len(classes)} must match num_classes={num_classes}")

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.bilinear = bilinear
        self.dropout = dropout
        self.classes = tuple(classes)

        c = base_channels
        factor = 2 if bilinear else 1
        self.inc = DoubleConv(in_channels, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8, dropout=dropout)
        self.down4 = Down(c * 8, (c * 16) // factor, dropout=dropout)

        self.up1 = Up(c * 16, (c * 8) // factor, bilinear=bilinear)
        self.up2 = Up(c * 8, (c * 4) // factor, bilinear=bilinear)
        self.up3 = Up(c * 4, (c * 2) // factor, bilinear=bilinear)
        self.up4 = Up(c * 2, c, bilinear=bilinear)
        self.outc = nn.Conv2d(c, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)

    @torch.no_grad()
    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))

    def get_config(self) -> Dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "base_channels": self.base_channels,
            "bilinear": self.bilinear,
            "dropout": self.dropout,
            "classes": list(self.classes),
        }


def _reshape_pos_weight(
    pos_weight: Optional[Union[Sequence[float], torch.Tensor]],
    num_classes: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Reshape per-class pos_weight to (1, C, 1, 1) for 4D BCE broadcasting."""
    if pos_weight is None:
        return None
    w = torch.as_tensor(pos_weight, dtype=torch.float32, device=device)
    if w.ndim == 1:
        if w.numel() != num_classes:
            raise ValueError(f"Expected {num_classes} pos_weight values, got {w.numel()}")
        return w.view(1, num_classes, 1, 1)
    if w.shape == (1, num_classes, 1, 1):
        return w
    raise ValueError(f"Unsupported pos_weight shape {tuple(w.shape)}")


class MaskedSoftDiceLoss(nn.Module):
    """FP32 Soft Dice loss masking unannotated channels via ``mask_valid``."""

    def __init__(self, smooth: float = 1.0, eps: float = 1e-7) -> None:
        super().__init__()
        self.smooth = smooth
        self.eps = eps

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        targets_f = targets.float()
        b, c = probs.shape[:2]
        probs_flat = probs.view(b, c, -1)
        targets_flat = targets_f.view(b, c, -1)

        intersection = (probs_flat * targets_flat).sum(dim=-1)
        cardinality = probs_flat.sum(dim=-1) + targets_flat.sum(dim=-1)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth + self.eps)
        loss_per_sc = 1.0 - dice  # (B, C)

        if mask_valid is not None:
            valid_w = mask_valid.float()
            denom = valid_w.sum()
            if denom.item() == 0:
                return 0.0 * logits.float().sum()
            return (loss_per_sc * valid_w).sum() / denom
        return loss_per_sc.mean()


class MaskedBCELoss(nn.Module):
    """FP32 Masked BCE-with-logits loss with (1, C, 1, 1) ``pos_weight`` support."""

    def __init__(
        self,
        pos_weight: Optional[Union[Sequence[float], torch.Tensor]] = None,
        num_classes: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        if pos_weight is not None:
            reshaped = _reshape_pos_weight(pos_weight, num_classes, torch.device("cpu"))
            self.register_buffer("pos_weight", reshaped)
        else:
            self.pos_weight: Optional[torch.Tensor] = None

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        pw = (
            _reshape_pos_weight(self.pos_weight, logits_f.shape[1], logits_f.device)
            if self.pos_weight is not None
            else None
        )
        bce_raw = F.binary_cross_entropy_with_logits(
            logits_f,
            targets_f,
            pos_weight=pw,
            reduction="none",
        )
        bce_per_sc = bce_raw.mean(dim=(-2, -1))  # (B, C)

        if mask_valid is not None:
            valid_w = mask_valid.float()
            denom = valid_w.sum()
            if denom.item() == 0:
                return 0.0 * logits_f.sum()
            return (bce_per_sc * valid_w).sum() / denom
        return bce_per_sc.mean()


class MaskedFocalLoss(nn.Module):
    """Optional FP32 Masked Binary Focal Loss for sparse lesion experiments."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)
        p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
        focal = alpha_t * ((1.0 - p_t) ** self.gamma) * bce
        focal_per_sc = focal.mean(dim=(-2, -1))

        if mask_valid is not None:
            valid_w = mask_valid.float()
            denom = valid_w.sum()
            if denom.item() == 0:
                return 0.0 * logits_f.sum()
            return (focal_per_sc * valid_w).sum() / denom
        return focal_per_sc.mean()


class ResearchSegmentationLoss(nn.Module):
    """Composite FP32 multi-label loss: primary BCE+SoftDice or optional Focal+SoftDice."""

    def __init__(
        self,
        loss_type: str = "bce_dice",
        alpha: float = 1.0,
        beta: float = 2.0,
        smooth: float = 1.0,
        pos_weight: Optional[Union[Sequence[float], torch.Tensor]] = None,
        num_classes: int = 4,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        if loss_type not in {"bce_dice", "focal_dice"}:
            raise ValueError(f"Unsupported loss_type={loss_type!r}; use 'bce_dice' or 'focal_dice'")
        self.loss_type = loss_type
        self.alpha = alpha
        self.beta = beta
        self.dice_fn = MaskedSoftDiceLoss(smooth=smooth)
        if loss_type == "bce_dice":
            self.primary_fn: nn.Module = MaskedBCELoss(pos_weight=pos_weight, num_classes=num_classes)
        else:
            self.primary_fn = MaskedFocalLoss(alpha=focal_alpha, gamma=focal_gamma)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        mask_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        primary_loss = self.primary_fn(logits, targets, mask_valid)
        dice_loss = self.dice_fn(logits, targets, mask_valid)
        total = self.alpha * primary_loss + self.beta * dice_loss
        return {
            "loss": total,
            "primary_loss": primary_loss,
            "dice_loss": dice_loss,
        }


def save_research_checkpoint(
    path: Union[str, Path],
    model: ResearchUNet,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    val_metrics: Optional[Dict[str, Any]] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save a self-describing research checkpoint."""
    ckpt_path = Path(path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "epoch": epoch,
        "model_config": model.get_config(),
        "model_state_dict": model.state_dict(),
        "val_metrics": val_metrics or {},
        "extra_metadata": extra_metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, ckpt_path)
    return ckpt_path


def load_research_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    expected_config: Optional[Dict[str, Any]] = None,
) -> Tuple[ResearchUNet, Dict[str, Any]]:
    """Load a research checkpoint with ``strict=True`` and metadata verification."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if "model_config" not in ckpt or "model_state_dict" not in ckpt:
        raise ValueError(f"Checkpoint {ckpt_path} missing required 'model_config' or 'model_state_dict'")

    m_cfg = ckpt["model_config"]
    if expected_config is not None:
        for k in ("in_channels", "num_classes", "base_channels", "bilinear"):
            if k in expected_config and m_cfg.get(k) != expected_config[k]:
                raise ValueError(
                    f"Checkpoint config mismatch for {k}: checkpoint={m_cfg.get(k)}, expected={expected_config[k]}"
                )

    model = ResearchUNet(
        in_channels=m_cfg["in_channels"],
        num_classes=m_cfg["num_classes"],
        base_channels=m_cfg["base_channels"],
        bilinear=m_cfg.get("bilinear", True),
        dropout=m_cfg.get("dropout", 0.0),
        classes=m_cfg.get("classes", LESION_CLASSES),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    return model, ckpt
