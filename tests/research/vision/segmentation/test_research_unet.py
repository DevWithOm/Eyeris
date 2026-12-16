"""Unit tests for Task 3.1.3 isolated research U-Net, loss, and safeguards."""

from pathlib import Path

import pytest
import torch

from research.vision.segmentation.evaluate import (
    compute_segmentation_metrics,
    evaluate_full_images_sliding_window,
)
from research.vision.segmentation.idrid_dataset import IDRiDFullImageDataset, build_idrid_split
from research.vision.segmentation.model import (
    ResearchSegmentationLoss,
    ResearchUNet,
    load_research_checkpoint,
    save_research_checkpoint,
    seed_everything,
)
from research.vision.segmentation.train import load_experiment_config


def test_research_unet_four_channel_shape():
    model = ResearchUNet(in_channels=3, num_classes=4, base_channels=16)
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 4, 64, 64)
    probs = model.predict_probabilities(x)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_missing_mask_loss_exclusion_and_empty_mask_behavior():
    loss_fn = ResearchSegmentationLoss(
        loss_type="bce_dice",
        alpha=1.0,
        beta=2.0,
        pos_weight=[2.0, 2.0, 2.0, 2.0],
    )
    # Sample 0: ch0 has sparse lesion, ch1 is valid empty mask
    # Sample 1: ch3 is MISSING (mask_valid=False)
    logits = torch.full((2, 4, 16, 16), 2.0, requires_grad=True)
    targets = torch.zeros((2, 4, 16, 16))
    targets[0, 0, 4:6, 4:6] = 1.0
    mask_valid = torch.tensor(
        [
            [True, True, True, True],
            [True, True, True, False],
        ]
    )

    out = loss_fn(logits, targets, mask_valid)
    assert out["loss"].dtype == torch.float32
    out["loss"].backward()

    assert logits.grad is not None
    # Missing mask channel (sample 1, class 3) must receive strictly zero gradient
    assert torch.all(logits.grad[1, 3] == 0.0)
    # Valid empty mask channel (sample 0, class 1) predicting positives must receive non-zero gradient
    assert torch.any(logits.grad[0, 1] != 0.0)

    # Metric convention: missing excluded, valid empty penalized on FP, 1.0 on TN-only
    probs = torch.zeros((2, 4, 16, 16))
    probs[0, 1, 0:2, 0:2] = 0.9  # FP on valid empty ch1
    probs[1, 3, :, :] = 0.9  # Missing ch3 -> must be ignored
    metrics = compute_segmentation_metrics(probs, targets, mask_valid, threshold=0.5)
    assert metrics["valid_count_SE"] == 1
    assert metrics["dice_HE"] == 0.0  # FP on valid empty mask
    assert metrics["dice_EX"] == 1.0  # Valid empty mask with zero FPs


def test_sparse_backprop_and_optional_focal_loss():
    loss_fn = ResearchSegmentationLoss(loss_type="focal_dice", alpha=1.0, beta=1.0)
    logits = torch.randn(1, 4, 32, 32, dtype=torch.float16 if torch.cuda.is_available() else torch.float32, requires_grad=True)
    targets = torch.zeros((1, 4, 32, 32))
    targets[0, 0, 10:12, 10:12] = 1.0
    mask_valid = torch.ones((1, 4), dtype=torch.bool)
    out = loss_fn(logits, targets, mask_valid)
    assert out["loss"].dtype == torch.float32
    out["loss"].backward()
    assert logits.grad is not None and not torch.isnan(logits.grad).any()


def test_seed_reproducibility():
    seed_everything(42)
    m1 = ResearchUNet(base_channels=16)
    seed_everything(42)
    m2 = ResearchUNet(base_channels=16)
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)


def test_checkpoint_save_load_strict_compatibility(tmp_path: Path):
    model = ResearchUNet(in_channels=3, num_classes=4, base_channels=16)
    ckpt_path = save_research_checkpoint(tmp_path / "best_model.pt", model, epoch=3)
    loaded, ckpt = load_research_checkpoint(ckpt_path, device="cpu")
    assert ckpt["epoch"] == 3
    for p1, p2 in zip(model.parameters(), loaded.parameters()):
        assert torch.equal(p1, p2)

    with pytest.raises(ValueError, match="mismatch"):
        load_research_checkpoint(ckpt_path, device="cpu", expected_config={"base_channels": 32})


def test_test_set_isolation_guard():
    idrid_root = Path("data/raw/IDRiD")
    if not (idrid_root / "A. Segmentation" / "1. Original Images").is_dir():
        pytest.skip("IDRiD dataset not present locally")
    ds_test = IDRiDFullImageDataset(root_dir=idrid_root, split="test")
    model = ResearchUNet(base_channels=16)
    with pytest.raises(ValueError, match="allow_test_eval=True"):
        evaluate_full_images_sliding_window(model, ds_test, allow_test_eval=False)


def test_frozen_split_and_config_loading():
    exp_name, cfg = load_experiment_config(Path("research/vision/segmentation/config.yaml"))
    assert exp_name == "research_unet_512"
    assert cfg["output_root"].startswith("outputs/research/segmentation/idrid/")
    idrid_root = Path("data/raw/IDRiD")
    if (idrid_root / "A. Segmentation" / "1. Original Images").is_dir():
        s1 = build_idrid_split(idrid_root, val_fraction=0.2, seed=42)
        s2 = build_idrid_split(idrid_root, val_fraction=0.2, seed=42)
        assert s1 == s2
        assert len(s1["train"]) == 43 and len(s1["val"]) == 11 and len(s1["test"]) == 27
