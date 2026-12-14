"""Unit tests for U-Net lesion segmentation architecture, loss, metrics, and inference."""

import os
from pathlib import Path
import cv2
import numpy as np
import pytest
import torch

from src.vision.segmentation.config import SegmentationConfig
from src.vision.segmentation.losses import CombinedSegmentationLoss, MaskedBCELoss, SoftDiceLoss
from src.vision.segmentation.metrics import calculate_segmentation_metrics
from src.vision.segmentation.model import UNet
from src.vision.segmentation.predict import generate_lesion_overlay, segment_lesions
from src.vision.segmentation.train import EarlyStopping

DATASET_SAMPLE = Path("data/raw/IDRiD/A. Segmentation/1. Original Images/a. Training Set/IDRiD_01.jpg")


def test_unet_forward_pass_dimensions():
    """Verify U-Net forward pass produces correct 4-channel lesion logits."""
    model = UNet(in_channels=3, num_classes=4, base_channels=16)
    x = torch.randn(2, 3, 128, 128)
    logits = model(x)

    assert logits.shape == (2, 4, 128, 128)
    assert not torch.isnan(logits).any()


def test_unet_predict_probabilities_and_masks():
    """Verify probability and binary mask predictions."""
    model = UNet(in_channels=3, num_classes=4, base_channels=16)
    x = torch.randn(1, 3, 64, 64)

    probs = model.predict_probabilities(x)
    assert probs.shape == (1, 4, 64, 64)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()

    masks = model.predict_masks(x, threshold=0.5)
    assert masks.shape == (1, 4, 64, 64)
    unique_vals = torch.unique(masks).tolist()
    for v in unique_vals:
        assert v in (0.0, 1.0)


def test_loss_masks_unannotated_channels():
    """CRITICAL TEST: Verify unavailable annotations do not contribute to loss or gradients."""
    loss_fn = CombinedSegmentationLoss(alpha=1.0, beta=1.0)

    # 2 samples, 4 classes, 32x32
    logits = torch.randn(2, 4, 32, 32, requires_grad=True)
    targets = torch.zeros(2, 4, 32, 32)
    targets[:, :, 10:20, 10:20] = 1.0  # Simulated foreground lesion

    # Sample 0 has all 4 classes annotated
    # Sample 1 has class 3 (SE) UNAVAILABLE/MISSING
    mask_valid = torch.tensor([[True, True, True, True], [True, True, True, False]])

    losses = loss_fn(logits, targets, mask_valid)
    total_loss = losses["loss"]
    total_loss.backward()

    # The gradient for Sample 1, Class 3 must be strictly ZERO because it was unavailable
    assert logits.grad is not None
    grad_sample1_class3 = logits.grad[1, 3]
    assert torch.all(grad_sample1_class3 == 0.0), "Unavailable annotation received non-zero gradients!"


def test_metrics_calculation():
    """Verify Dice and IoU calculation ignores unavailable classes."""
    targets = torch.zeros(2, 4, 32, 32)
    targets[:, :, 5:15, 5:15] = 1.0

    # Predictions match targets exactly for class 0, inverted for class 1
    probs = targets.clone()
    probs[:, 1] = 1.0 - probs[:, 1]

    mask_valid = torch.tensor([[True, True, True, True], [True, True, True, True]])

    metrics = calculate_segmentation_metrics(probs, targets, mask_valid, threshold=0.5)

    assert "dice_MA" in metrics and "iou_MA" in metrics
    assert metrics["dice_MA"] > 0.99  # Near perfect
    assert metrics["dice_HE"] < 0.10  # Completely wrong
    assert "mean_dice" in metrics
    assert "mean_iou" in metrics


def test_early_stopping():
    """Verify early stopping triggers after patience exhausted."""
    es = EarlyStopping(patience=3)

    assert es(0.50) is False
    assert es(0.55) is False  # Improvement
    assert es(0.54) is False  # Counter = 1
    assert es(0.53) is False  # Counter = 2
    assert es(0.52) is True   # Counter = 3 -> Triggered!
    assert es.early_stop is True


def test_overlay_generation():
    """Verify visual overlay generation blending and contours."""
    orig = np.zeros((100, 100, 3), dtype=np.uint8)
    orig[:] = (100, 100, 100)

    # 4 classes, each having a small lesion
    masks = np.zeros((4, 100, 100), dtype=np.uint8)
    masks[0, 10:20, 10:20] = 1  # MA
    masks[1, 30:50, 30:50] = 1  # HE

    overlay = generate_lesion_overlay(orig, masks)
    assert overlay.shape == orig.shape
    # Overlay should have modified pixel colors in lesion regions
    assert not np.array_equal(overlay[15, 15], orig[15, 15])
    # Unaffected regions should remain identical
    assert np.array_equal(overlay[90, 90], orig[90, 90])


def test_single_image_inference_unavailable_without_checkpoint(tmp_path: Path):
    """Fail-closed: missing checkpoint must return UNAVAILABLE without masks or predictions."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 100), 80, (100, 120, 150), -1)

    output_dir = tmp_path / "missing_ckpt_out"
    res = segment_lesions(
        image_input=img,
        checkpoint_path=tmp_path / "does_not_exist.pth",
        config=SegmentationConfig(img_size=(128, 128), base_channels=16),
        output_dir=output_dir,
    )

    assert res["status"] == "UNAVAILABLE"
    assert res["lesion_detected"] is None
    assert res["lesions_detected"] is None
    assert res["lesion_counts"] is None
    assert res["lesion_area_ratio"] is None
    assert res["confidence"] is None
    assert res["per_class_areas"] is None
    assert res["mask_path"] is None
    assert res["overlay_path"] is None
    assert not output_dir.exists()


def test_single_image_inference_incompatible_or_corrupt_checkpoint(tmp_path: Path):
    """Fail-closed: incompatible or corrupt checkpoint must return UNAVAILABLE, never random weights."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 100), 80, (100, 120, 150), -1)

    # Corrupt file
    corrupt_ckpt = tmp_path / "corrupt.pth"
    corrupt_ckpt.write_bytes(b"not a valid torch checkpoint")
    res_corrupt = segment_lesions(
        image_input=img,
        checkpoint_path=corrupt_ckpt,
        config=SegmentationConfig(img_size=(128, 128), base_channels=16),
        output_dir=tmp_path / "out_corrupt",
    )
    assert res_corrupt["status"] == "UNAVAILABLE"
    assert res_corrupt["lesion_detected"] is None
    assert res_corrupt["mask_path"] is None

    # Architecture mismatch (base_channels=8 checkpoint vs base_channels=16 config)
    wrong_model = UNet(in_channels=3, num_classes=4, base_channels=8)
    mismatch_ckpt = tmp_path / "mismatch.pth"
    torch.save(wrong_model.state_dict(), mismatch_ckpt)
    res_mismatch = segment_lesions(
        image_input=img,
        checkpoint_path=mismatch_ckpt,
        config=SegmentationConfig(img_size=(128, 128), base_channels=16),
        output_dir=tmp_path / "out_mismatch",
    )
    assert res_mismatch["status"] == "UNAVAILABLE"
    assert res_mismatch["lesion_detected"] is None
    assert res_mismatch["mask_path"] is None


def test_single_image_inference_with_valid_checkpoint(tmp_path: Path):
    """Verify single-image inference succeeds and synchronizes fields when a valid checkpoint exists."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 100), 80, (100, 120, 150), -1)

    cfg = SegmentationConfig(img_size=(128, 128), base_channels=16)
    valid_model = UNet(in_channels=cfg.in_channels, num_classes=cfg.num_classes, base_channels=cfg.base_channels)
    ckpt_path = tmp_path / "valid_unet.pth"
    torch.save({"model_state_dict": valid_model.state_dict()}, ckpt_path)

    output_dir = tmp_path / "valid_outputs"
    res = segment_lesions(
        image_input=img,
        checkpoint_path=ckpt_path,
        config=cfg,
        output_dir=output_dir,
    )

    assert res["status"] == "SUCCESS"
    assert "lesion_detected" in res
    assert "lesions_detected" in res
    assert res["lesion_detected"] == res["lesions_detected"]
    assert "lesion_counts" in res and res["lesion_counts"] is not None
    assert "lesion_area_ratio" in res and res["lesion_area_ratio"] is not None
    assert "confidence" in res and res["confidence"] is not None
    assert "mask_path" in res and res["mask_path"] is not None
    assert "overlay_path" in res and res["overlay_path"] is not None
    assert os.path.exists(res["mask_path"])
    assert os.path.exists(res["overlay_path"])
    assert res["mask_shape"] == [128, 128]
    assert isinstance(res["per_class_pixel_counts"], dict)


def test_segmentation_known_synthetic_masks_pixel_counts_and_mask_shape(tmp_path: Path, monkeypatch):
    """Verify per_class_pixel_counts, normalized per_class_areas, and actual mask_shape."""
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(img, (160, 120), 90, (100, 120, 150), -1)

    cfg = SegmentationConfig(img_size=(100, 128), base_channels=16)
    valid_model = UNet(in_channels=cfg.in_channels, num_classes=cfg.num_classes, base_channels=cfg.base_channels)
    ckpt_path = tmp_path / "known_mask_unet.pth"
    torch.save({"model_state_dict": valid_model.state_dict()}, ckpt_path)

    # Construct deterministic known probabilities of shape (1, 4, 100, 128) -> total 12800 pixels
    known_probs = torch.zeros((1, 4, 100, 128), dtype=torch.float32)
    known_probs[0, 0, 0:5, 0:5] = 0.90     # MA: 25 pixels
    known_probs[0, 1, 10:15, 10:20] = 0.85  # HE: 50 pixels
    known_probs[0, 2, 20:30, 20:40] = 0.95  # EX: 200 pixels
    # SE: 0 pixels

    monkeypatch.setattr(UNet, "predict_probabilities", lambda self, x: known_probs)

    res = segment_lesions(
        image_input=img,
        checkpoint_path=ckpt_path,
        config=cfg,
        output_dir=tmp_path / "known_out",
    )

    assert res["status"] == "SUCCESS"
    assert res["mask_shape"] == [100, 128]
    assert res["per_class_pixel_counts"] == {"MA": 25, "HE": 50, "EX": 200, "SE": 0}
    assert res["per_class_areas"] == {
        "MA": round(25 / 12800, 6),
        "HE": round(50 / 12800, 6),
        "EX": round(200 / 12800, 6),
        "SE": 0.0,
    }
    assert res["lesion_counts"] == {"MA": 1, "HE": 1, "EX": 1, "SE": 0}
    assert res["lesion_detected"] is True
    assert res["lesions_detected"] is True


def test_config_serialization(tmp_path: Path):
    """Verify YAML configuration saving and loading."""
    cfg = SegmentationConfig(batch_size=8, learning_rate=1e-3, epochs=25)
    yaml_file = tmp_path / "test_config.yaml"
    cfg.save_yaml(yaml_file)

    loaded = SegmentationConfig.from_yaml(yaml_file)
    assert loaded.batch_size == 8
    assert loaded.learning_rate == 1e-3
    assert loaded.epochs == 25
    assert loaded.classes == ("MA", "HE", "EX", "SE")
