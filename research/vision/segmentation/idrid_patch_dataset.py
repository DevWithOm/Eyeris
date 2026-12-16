"""Isolated research patch-based IDRiD dataset and sliding-window utilities.

Preserves small lesions (MA, small EX) at native 4288 x 2848 resolution instead of
downscaling full fundus images to 256 x 256. Strictly blocks the 27 held-out test
images from training or validation patch generation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from research.vision.segmentation.idrid_dataset import (
    EXPECTED_IDRID_SIZE,
    LESION_CLASSES,
    LESION_FOLDER_MAP,
    LESION_SUFFIX_MAP,
    build_idrid_split,
    load_binary_mask,
    normalize_rgb_image,
    resolve_idrid_seg_root,
)


@dataclass(frozen=True)
class PatchSpec:
    """Metadata describing a single native-resolution crop."""

    image_id: str
    split: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    patch_type: str  # "grid" or "lesion:<cls>" or "background"


def generate_tile_grid(
    width: int,
    height: int,
    patch_size: int = 512,
    overlap: int = 256,
) -> List[Tuple[int, int, int, int]]:
    """Generate deterministic sliding-window ``(xmin, ymin, xmax, ymax)`` tiles.

    Covers the full ``(width, height)`` canvas with boundary-clamped final tiles.
    """
    if patch_size <= 0:
        raise ValueError(f"patch_size must be positive, got {patch_size}")
    if overlap < 0 or overlap >= patch_size:
        raise ValueError(f"overlap must be in [0, patch_size), got {overlap}")
    if width < patch_size or height < patch_size:
        raise ValueError(f"Image ({width}, {height}) smaller than patch_size={patch_size}")

    stride = patch_size - overlap

    def _axis_starts(length: int) -> List[int]:
        starts = list(range(0, length - patch_size + 1, stride))
        last = length - patch_size
        if not starts or starts[-1] != last:
            starts.append(last)
        return starts

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    return [(x, y, x + patch_size, y + patch_size) for y in ys for x in xs]


def reconstruct_from_tiles(
    tile_probs: Sequence[torch.Tensor],
    coords: Sequence[Tuple[int, int, int, int]],
    image_size: Tuple[int, int],
) -> torch.Tensor:
    """Reconstruct a full-image probability map ``(C, H, W)`` by overlap averaging."""
    width, height = image_size
    if not tile_probs:
        raise ValueError("tile_probs must be non-empty")
    num_classes = tile_probs[0].shape[0]
    acc = torch.zeros((num_classes, height, width), dtype=torch.float32)
    counts = torch.zeros((1, height, width), dtype=torch.float32)

    for prob, (xmin, ymin, xmax, ymax) in zip(tile_probs, coords):
        acc[:, ymin:ymax, xmin:xmax] += prob.detach().cpu().float()
        counts[:, ymin:ymax, xmin:xmax] += 1.0

    return acc / torch.clamp(counts, min=1.0)


class IDRiDPatchDataset(Dataset):
    """Native-resolution patch dataset for IDRiD training and validation.

    By default, ``split='test'`` is forbidden so held-out test images cannot enter
    training, patch sampling, or validation tuning.
    """

    def __init__(
        self,
        root_dir: Union[str, Path] = "data/raw/IDRiD",
        split: str = "train",
        mode: str = "grid",
        patch_size: int = 512,
        overlap: int = 256,
        samples_per_lesion: int = 3,
        bg_samples: int = 2,
        val_fraction: float = 0.2,
        seed: int = 42,
        classes: Sequence[str] = LESION_CLASSES,
        augment: Optional[bool] = None,
        allow_test_for_eval: bool = False,
    ) -> None:
        if split == "test" and not allow_test_for_eval:
            raise ValueError(
                "split='test' is blocked in IDRiDPatchDataset to prevent test-set leakage. "
                "Use IDRiDFullImageDataset(split='test') with sliding-window evaluation instead."
            )
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unsupported split: {split!r}")
        if mode not in {"grid", "lesion_aware"}:
            raise ValueError(f"mode must be 'grid' or 'lesion_aware', got {mode!r}")

        self.seg_root = resolve_idrid_seg_root(root_dir)
        self.split = split
        self.mode = mode
        self.patch_size = patch_size
        self.overlap = overlap
        self.samples_per_lesion = samples_per_lesion
        self.bg_samples = bg_samples
        self.seed = seed
        self.classes = tuple(classes)
        self.augment = (split == "train") if augment is None else augment

        splits = build_idrid_split(self.seg_root, val_fraction=val_fraction, seed=seed)
        self.image_ids: List[str] = splits[split]

        split_subdir = "b. Testing Set" if split == "test" else "a. Training Set"
        self.images_dir = self.seg_root / "1. Original Images" / split_subdir
        self.masks_dir = self.seg_root / "2. All Segmentation Groundtruths" / split_subdir

        self.patch_specs: List[PatchSpec] = []
        self._build_patch_index()

    @property
    def parent_image_ids(self) -> set[str]:
        """Unique parent image IDs represented in this dataset."""
        return {spec.image_id for spec in self.patch_specs}

    def _mask_paths_for(self, img_id: str) -> Dict[str, Optional[Path]]:
        paths: Dict[str, Optional[Path]] = {}
        for cls in self.classes:
            candidate = self.masks_dir / LESION_FOLDER_MAP[cls] / f"{img_id}{LESION_SUFFIX_MAP[cls]}"
            paths[cls] = candidate if candidate.is_file() else None
        return paths

    def _build_patch_index(self) -> None:
        for img_id in self.image_ids:
            img_path = self.images_dir / f"{img_id}.jpg"
            with Image.open(img_path) as im:
                width, height = im.size
            if (width, height) != EXPECTED_IDRID_SIZE:
                raise ValueError(
                    f"Image {img_id} has dimensions {(width, height)}, expected {EXPECTED_IDRID_SIZE}"
                )

            if self.mode == "grid":
                for xmin, ymin, xmax, ymax in generate_tile_grid(
                    width=width,
                    height=height,
                    patch_size=self.patch_size,
                    overlap=self.overlap,
                ):
                    self.patch_specs.append(
                        PatchSpec(
                            image_id=img_id,
                            split=self.split,
                            xmin=xmin,
                            ymin=ymin,
                            xmax=xmax,
                            ymax=ymax,
                            patch_type="grid",
                        )
                    )
            else:
                self._append_lesion_aware_specs(img_id, width, height)

    def _append_lesion_aware_specs(self, img_id: str, width: int, height: int) -> None:
        mask_paths = self._mask_paths_for(img_id)
        half = self.patch_size // 2
        rng = np.random.RandomState(self.seed + sum(ord(ch) for ch in img_id))

        union_lesion = np.zeros((height, width), dtype=bool)
        for cls in self.classes:
            m_path = mask_paths[cls]
            if m_path is None:
                continue
            m_arr = load_binary_mask(m_path, expected_size=(width, height)) > 0.5
            union_lesion |= m_arr
            ys, xs = np.where(m_arr)
            if len(ys) == 0:
                continue
            pick = np.linspace(0, len(ys) - 1, min(self.samples_per_lesion, len(ys)), dtype=int)
            for idx in pick:
                cy, cx = int(ys[idx]), int(xs[idx])
                ymin = max(0, min(height - self.patch_size, cy - half))
                xmin = max(0, min(width - self.patch_size, cx - half))
                self.patch_specs.append(
                    PatchSpec(
                        image_id=img_id,
                        split=self.split,
                        xmin=xmin,
                        ymin=ymin,
                        xmax=xmin + self.patch_size,
                        ymax=ymin + self.patch_size,
                        patch_type=f"lesion:{cls}",
                    )
                )

        # Deterministic background fundus crops (no lesions inside crop)
        bg_added = 0
        for _ in range(self.bg_samples * 20):
            if bg_added >= self.bg_samples:
                break
            cy = int(rng.randint(int(0.2 * height), int(0.8 * height)))
            cx = int(rng.randint(int(0.2 * width), int(0.8 * width)))
            ymin = max(0, min(height - self.patch_size, cy - half))
            xmin = max(0, min(width - self.patch_size, cx - half))
            if not np.any(union_lesion[ymin : ymin + self.patch_size, xmin : xmin + self.patch_size]):
                self.patch_specs.append(
                    PatchSpec(
                        image_id=img_id,
                        split=self.split,
                        xmin=xmin,
                        ymin=ymin,
                        xmax=xmin + self.patch_size,
                        ymax=ymin + self.patch_size,
                        patch_type="background",
                    )
                )
                bg_added += 1

    def __len__(self) -> int:
        return len(self.patch_specs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        spec = self.patch_specs[idx]
        img_path = self.images_dir / f"{spec.image_id}.jpg"
        with Image.open(img_path) as im:
            rgb_crop = im.convert("RGB").crop((spec.xmin, spec.ymin, spec.xmax, spec.ymax))
            width, height = im.size

        img_tensor = normalize_rgb_image(rgb_crop)
        mask_arrays = np.zeros((len(self.classes), self.patch_size, self.patch_size), dtype=np.float32)
        mask_valid: List[bool] = []

        mask_paths = self._mask_paths_for(spec.image_id)
        for c_idx, cls in enumerate(self.classes):
            m_path = mask_paths[cls]
            if m_path is not None:
                full_mask = load_binary_mask(m_path, expected_size=(width, height))
                mask_arrays[c_idx] = full_mask[spec.ymin : spec.ymax, spec.xmin : spec.xmax]
                mask_valid.append(True)
            else:
                mask_valid.append(False)

        masks_tensor = torch.from_numpy(mask_arrays)
        if self.augment:
            if random.random() > 0.5:
                img_tensor = torch.flip(img_tensor, dims=[2])
                masks_tensor = torch.flip(masks_tensor, dims=[2])
            if random.random() > 0.5:
                img_tensor = torch.flip(img_tensor, dims=[1])
                masks_tensor = torch.flip(masks_tensor, dims=[1])

        return {
            "image": img_tensor,
            "masks": masks_tensor,
            "mask_valid": torch.tensor(mask_valid, dtype=torch.bool),
            "image_id": spec.image_id,
            "coords": (spec.xmin, spec.ymin, spec.xmax, spec.ymax),
            "patch_type": spec.patch_type,
        }
