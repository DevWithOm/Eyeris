"""Isolated research IDRiD Part A dataset loader.

Supports:
- Native 4288 x 2848 RGB fundus images.
- MA, HE, EX, and SE lesion masks.
- Official 54-image training and 27-image held-out test splits.
- Explicit missing-mask representation via ``mask_valid`` (never treated as negative).
- Safe conversion of Palette ('P'), grayscale ('L'/'1'), RGB, and RGBA TIFF masks
  (including ``IDRiD_81_EX.tif``) without silently discarding channel/alpha info.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

LESION_CLASSES: Tuple[str, ...] = ("MA", "HE", "EX", "SE")

LESION_FOLDER_MAP: Dict[str, str] = {
    "MA": "1. Microaneurysms",
    "HE": "2. Haemorrhages",
    "EX": "3. Hard Exudates",
    "SE": "4. Soft Exudates",
}

LESION_SUFFIX_MAP: Dict[str, str] = {
    "MA": "_MA.tif",
    "HE": "_HE.tif",
    "EX": "_EX.tif",
    "SE": "_SE.tif",
}

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
EXPECTED_IDRID_SIZE: Tuple[int, int] = (4288, 2848)  # (width, height)


def resolve_idrid_seg_root(root_dir: Union[str, Path] = "data/raw/IDRiD") -> Path:
    """Resolve the ``A. Segmentation`` directory from a base IDRiD path."""
    root = Path(root_dir)
    if (root / "A. Segmentation").is_dir():
        return root / "A. Segmentation"
    if (root / "1. Original Images").is_dir():
        return root
    raise FileNotFoundError(f"IDRiD Part A Segmentation directory not found under: {root}")


def load_binary_mask(
    mask_path: Union[str, Path],
    expected_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """Load a TIFF/image mask and convert it to a 2D float32 binary array in {0.0, 1.0}.

    Handles:
    - Palette ('P') and single-channel ('L', '1') masks directly.
    - RGB masks via ``any(rgb > 0)``.
    - RGBA masks by combining RGB foreground with the alpha channel so neither
      opaque-alpha masks with RGB lesion encoding (e.g. ``IDRiD_81_EX.tif``) nor
      alpha-encoded masks silently lose or invert foreground.
    """
    path = Path(mask_path)
    with Image.open(path) as im:
        if expected_size is not None and im.size != expected_size:
            raise ValueError(
                f"Mask {path.name} has dimensions {im.size}, expected {expected_size}"
            )
        mode = im.mode
        arr = np.array(im)

    if mode == "RGBA" or (arr.ndim == 3 and arr.shape[2] == 4):
        rgb_fg = np.any(arr[..., :3] > 0, axis=-1)
        alpha = arr[..., 3]
        alpha_fg = alpha > 0
        # If RGB has no foreground pixels at all while alpha varies, alpha encodes the mask.
        if not np.any(rgb_fg) and np.any(alpha_fg) and not np.all(alpha_fg):
            binary = alpha_fg
        else:
            binary = rgb_fg & alpha_fg
    elif mode == "RGB" or (arr.ndim == 3 and arr.shape[2] == 3):
        binary = np.any(arr > 0, axis=-1)
    elif arr.ndim == 2:
        binary = arr > 0
    else:
        raise ValueError(f"Unsupported mask mode={mode!r}, shape={arr.shape} in {path}")

    return binary.astype(np.float32)


def build_idrid_split(
    root_dir: Union[str, Path] = "data/raw/IDRiD",
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Build deterministic train/val/test image-ID lists preserving the official 54/27 split.

    The 27 official testing images (``IDRiD_55``..``IDRiD_81``) are never mixed into
    training or validation.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    seg_root = resolve_idrid_seg_root(root_dir)
    train_dir = seg_root / "1. Original Images" / "a. Training Set"
    test_dir = seg_root / "1. Original Images" / "b. Testing Set"

    if not train_dir.is_dir() or not test_dir.is_dir():
        raise FileNotFoundError(f"Missing official Training/Testing image directories under {seg_root}")

    train_all_ids = sorted(
        p.stem for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )
    test_ids = sorted(
        p.stem for p in test_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg"}
    )

    if len(train_all_ids) != 54:
        raise ValueError(f"Expected 54 official training images, found {len(train_all_ids)}")
    if len(test_ids) != 27:
        raise ValueError(f"Expected 27 official test images, found {len(test_ids)}")

    rng = random.Random(seed)
    shuffled = list(train_all_ids)
    rng.shuffle(shuffled)

    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    val_ids = sorted(shuffled[:n_val])
    train_ids = sorted(shuffled[n_val:])

    assert not (set(train_ids) & set(val_ids)), "Leakage between train and val!"
    assert not (set(train_ids) & set(test_ids)), "Leakage between train and test!"
    assert not (set(val_ids) & set(test_ids)), "Leakage between val and test!"

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def normalize_rgb_image(
    image: Image.Image,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert a PIL RGB image to a normalized ``(3, H, W)`` FloatTensor."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


class IDRiDFullImageDataset(Dataset):
    """Research dataset for native-resolution IDRiD Part A images and masks."""

    def __init__(
        self,
        root_dir: Union[str, Path] = "data/raw/IDRiD",
        split: str = "train",
        val_fraction: float = 0.2,
        seed: int = 42,
        classes: Sequence[str] = LESION_CLASSES,
        expected_size: Optional[Tuple[int, int]] = EXPECTED_IDRID_SIZE,
        normalize: bool = True,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be 'train', 'val', or 'test', got {split!r}")

        self.seg_root = resolve_idrid_seg_root(root_dir)
        self.split = split
        self.classes = tuple(classes)
        self.expected_size = expected_size
        self.normalize = normalize

        splits = build_idrid_split(self.seg_root, val_fraction=val_fraction, seed=seed)
        self.image_ids: List[str] = splits[split]

        split_subdir = "b. Testing Set" if split == "test" else "a. Training Set"
        self.images_dir = self.seg_root / "1. Original Images" / split_subdir
        self.masks_dir = self.seg_root / "2. All Segmentation Groundtruths" / split_subdir

        self.samples: List[Dict[str, Any]] = []
        for img_id in self.image_ids:
            img_path = self.images_dir / f"{img_id}.jpg"
            if not img_path.is_file():
                raise FileNotFoundError(f"Missing image for {img_id}: {img_path}")

            mask_paths: Dict[str, Optional[Path]] = {}
            for cls in self.classes:
                candidate = self.masks_dir / LESION_FOLDER_MAP[cls] / f"{img_id}{LESION_SUFFIX_MAP[cls]}"
                mask_paths[cls] = candidate if candidate.is_file() else None

            self.samples.append(
                {
                    "image_id": img_id,
                    "image_path": img_path,
                    "mask_paths": mask_paths,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        img_id: str = sample["image_id"]
        img_path: Path = sample["image_path"]
        mask_paths: Dict[str, Optional[Path]] = sample["mask_paths"]

        with Image.open(img_path) as im:
            if self.expected_size is not None and im.size != self.expected_size:
                raise ValueError(
                    f"Image {img_id} has dimensions {im.size}, expected {self.expected_size}"
                )
            rgb_im = im.convert("RGB")
            img_w, img_h = rgb_im.size

        if self.normalize:
            image_tensor = normalize_rgb_image(rgb_im)
        else:
            arr = np.asarray(rgb_im, dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(arr).permute(2, 0, 1)

        mask_arrays = np.zeros((len(self.classes), img_h, img_w), dtype=np.float32)
        mask_valid: List[bool] = []
        for c_idx, cls in enumerate(self.classes):
            m_path = mask_paths[cls]
            if m_path is not None:
                mask_arrays[c_idx] = load_binary_mask(m_path, expected_size=(img_w, img_h))
                mask_valid.append(True)
            else:
                # Explicitly unavailable; zero array is masked out by mask_valid[c_idx] == False.
                mask_valid.append(False)

        return {
            "image": image_tensor,
            "masks": torch.from_numpy(mask_arrays),
            "mask_valid": torch.tensor(mask_valid, dtype=torch.bool),
            "image_id": img_id,
            "split": self.split,
        }
