"""Unit tests for isolated research IDRiD dataset and patch pipeline (Task 3.1.2)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from research.vision.segmentation.idrid_dataset import (
    EXPECTED_IDRID_SIZE,
    LESION_CLASSES,
    IDRiDFullImageDataset,
    build_idrid_split,
    load_binary_mask,
)
from research.vision.segmentation.idrid_patch_dataset import (
    IDRiDPatchDataset,
    generate_tile_grid,
    reconstruct_from_tiles,
)

IDRID_ROOT = Path("data/raw/IDRiD")
HAS_IDRID = (IDRID_ROOT / "A. Segmentation" / "1. Original Images").is_dir()


def test_load_binary_mask_palette_and_rgba_synthetic(tmp_path: Path):
    """Verify P and RGBA masks (opaque-alpha + transparent-alpha) decode to {0.0, 1.0}."""
    # 1. Palette mask ('P') with values 0 and 1
    p_arr = np.zeros((16, 16), dtype=np.uint8)
    p_arr[2:6, 2:6] = 1
    p_im = Image.fromarray(p_arr, mode="P")
    p_path = tmp_path / "palette.tif"
    p_im.save(p_path)
    out_p = load_binary_mask(p_path, expected_size=(16, 16))
    assert out_p.shape == (16, 16)
    assert np.array_equal(np.unique(out_p), np.array([0.0, 1.0], dtype=np.float32))
    assert int(out_p.sum()) == 16

    # 2. RGBA mask with opaque alpha=255 everywhere and lesion in R=255 (like IDRiD_81_EX.tif)
    rgba_arr = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba_arr[..., 3] = 255
    rgba_arr[4:8, 4:8, 0] = 255
    rgba_path = tmp_path / "rgba_opaque.tif"
    Image.fromarray(rgba_arr, mode="RGBA").save(rgba_path)
    out_rgba = load_binary_mask(rgba_path, expected_size=(16, 16))
    assert int(out_rgba.sum()) == 16
    assert np.array_equal(np.unique(out_rgba), np.array([0.0, 1.0], dtype=np.float32))

    # 3. RGBA mask where transparent pixels (alpha=0) must remain background even if RGB>0
    rgba_trans = np.zeros((16, 16, 4), dtype=np.uint8)
    rgba_trans[0:4, 0:4, 0] = 255  # alpha=0 here -> should NOT count as foreground
    rgba_trans[8:10, 8:10, 0] = 255
    rgba_trans[8:10, 8:10, 3] = 255
    rgba_trans_path = tmp_path / "rgba_trans.tif"
    Image.fromarray(rgba_trans, mode="RGBA").save(rgba_trans_path)
    out_trans = load_binary_mask(rgba_trans_path, expected_size=(16, 16))
    assert int(out_trans.sum()) == 4


def test_generate_tile_grid_and_reconstruction():
    """Verify deterministic sliding-window tile coverage and overlap reconstruction."""
    w, h = 1000, 700
    coords = generate_tile_grid(width=w, height=h, patch_size=512, overlap=256)
    assert len(coords) > 0
    # Reconstruct constant 1.0 map -> must equal 1.0 everywhere (full coverage)
    tiles = [torch.ones((4, 512, 512), dtype=torch.float32) for _ in coords]
    recon = reconstruct_from_tiles(tiles, coords, image_size=(w, h))
    assert recon.shape == (4, h, w)
    assert torch.allclose(recon, torch.ones((4, h, w), dtype=torch.float32))


@pytest.mark.skipif(not HAS_IDRID, reason="IDRiD dataset not present locally")
def test_real_idrid_splits_and_leakage_prevention():
    """Verify official 54/27 split and strict isolation of test images."""
    splits = build_idrid_split(IDRID_ROOT, val_fraction=0.2, seed=42)
    assert len(splits["train"]) + len(splits["val"]) == 54
    assert len(splits["test"]) == 27
    assert set(splits["train"]).isdisjoint(splits["val"])
    assert set(splits["train"]).isdisjoint(splits["test"])
    assert set(splits["val"]).isdisjoint(splits["test"])
    assert all(int(i.split("_")[1]) >= 55 for i in splits["test"])

    with pytest.raises(ValueError, match="prevent test-set leakage"):
        IDRiDPatchDataset(root_dir=IDRID_ROOT, split="test")

    train_patches = IDRiDPatchDataset(root_dir=IDRID_ROOT, split="train", mode="lesion_aware", patch_size=256)
    val_patches = IDRiDPatchDataset(root_dir=IDRID_ROOT, split="val", mode="grid", patch_size=512, overlap=256)
    assert train_patches.parent_image_ids.isdisjoint(splits["test"])
    assert val_patches.parent_image_ids.isdisjoint(splits["test"])
    assert train_patches.parent_image_ids.isdisjoint(val_patches.parent_image_ids)


@pytest.mark.skipif(not HAS_IDRID, reason="IDRiD dataset not present locally")
def test_real_idrid_rgba_and_missing_masks():
    """Verify IDRiD_81_EX.tif (RGBA) and IDRiD_43 (missing HE/SE) load accurately."""
    # Check IDRiD_43 in train or val
    splits = build_idrid_split(IDRID_ROOT, val_fraction=0.2, seed=42)
    split_43 = "train" if "IDRiD_43" in splits["train"] else "val"
    ds_train_or_val = IDRiDFullImageDataset(root_dir=IDRID_ROOT, split=split_43)
    idx_43 = ds_train_or_val.image_ids.index("IDRiD_43")
    sample_43 = ds_train_or_val[idx_43]

    assert sample_43["image"].shape == (3, EXPECTED_IDRID_SIZE[1], EXPECTED_IDRID_SIZE[0])
    assert sample_43["masks"].shape == (4, EXPECTED_IDRID_SIZE[1], EXPECTED_IDRID_SIZE[0])
    # MA=True, HE=False, EX=True, SE=False for IDRiD_43
    assert sample_43["mask_valid"].tolist() == [True, False, True, False]
    assert float(sample_43["masks"][1].sum()) == 0.0

    # Check IDRiD_81 in test (RGBA EX mask)
    ds_test = IDRiDFullImageDataset(root_dir=IDRID_ROOT, split="test")
    idx_81 = ds_test.image_ids.index("IDRiD_81")
    sample_81 = ds_test[idx_81]
    ex_idx = LESION_CLASSES.index("EX")
    assert bool(sample_81["mask_valid"][ex_idx]) is True
    assert bool(sample_81["mask_valid"][LESION_CLASSES.index("SE")]) is False
    # Exact foreground pixel count verified from IDRiD_81_EX.tif R-channel: 312,918
    assert int(sample_81["masks"][ex_idx].sum().item()) == 312918
