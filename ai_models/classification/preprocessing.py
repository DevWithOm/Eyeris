"""
Diabetic Retinopathy Classification Preprocessing Pipeline.

Implements retinal border cropping, resizing, and ImageNet tensor normalization
identical to the APTOS 2019 training pipeline verified in historical project configs.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

# Verified standard ImageNet normalization constants used during training
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = 224
DEFAULT_CROP_TOLERANCE = 10
MIN_CROP_DIMENSION = 50


def compute_crop_box(
    image: Image.Image,
    tol: int = DEFAULT_CROP_TOLERANCE,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Computes the bounding box (xmin, ymin, xmax, ymax) of retinal foreground pixels.
    Returns None if foreground is empty or crop would be degenerate (< MIN_CROP_DIMENSION).
    """
    np_img = np.array(image)
    if np_img.ndim == 2:
        mask = np_img > tol
    else:
        mask = np_img.max(axis=2) > tol

    if not np.any(mask):
        return None

    row_nonzero = np.where(mask.any(axis=1))[0]
    col_nonzero = np.where(mask.any(axis=0))[0]

    if len(row_nonzero) == 0 or len(col_nonzero) == 0:
        return None

    ymin, ymax = int(row_nonzero[0]), int(row_nonzero[-1])
    xmin, xmax = int(col_nonzero[0]), int(col_nonzero[-1])

    # Prevent degenerate crops on abnormal or severely occluded images
    if (ymax - ymin < MIN_CROP_DIMENSION) or (xmax - xmin < MIN_CROP_DIMENSION):
        return None

    return (xmin, ymin, xmax, ymax)


def crop_fundus_borders(image: Image.Image, tol: int = DEFAULT_CROP_TOLERANCE) -> Image.Image:
    """
    Detects and crops black outer margins from retinal fundus photographs.
    
    Verified implementation from historical training source (origin/Shourya-Thorat:src/data.py
    and configs/default.yaml where crop_borders=True):
    - Identifies non-background pixels where max intensity across color channels > tol (default 10).
    - Obtains bounding rectangle [xmin, ymin, xmax, ymax] of retinal tissue.
    - Guards against degenerate crops (< 50px dimension) or blank images.

    Args:
        image: PIL Image (RGB or Grayscale).
        tol: Pixel intensity threshold to distinguish foreground retina from dark border.

    Returns:
        PIL.Image: Cropped image focused on retinal tissue.
    """
    box = compute_crop_box(image, tol=tol)
    if box is None:
        return image
    return image.crop(box)


def get_inference_transforms(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """
    Returns deterministic validation and inference transforms:
    1. Resize to (image_size, image_size) with bilinear interpolation.
    2. Convert PIL Image to PyTorch FloatTensor in range [0.0, 1.0].
    3. Normalize with ImageNet channel mean and standard deviation.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def preprocess_fundus_with_metadata(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    image_size: int = DEFAULT_IMAGE_SIZE,
    crop_borders: bool = True,
    crop_tolerance: int = DEFAULT_CROP_TOLERANCE,
    transform: Optional[transforms.Compose] = None,
) -> Dict[str, Any]:
    """
    Runs the exact classification preprocessing pipeline and returns both the batched tensor
    and intermediate spatial metadata (original_image, processed_image, crop_box) so downstream
    explainability (Grad-CAM) can reuse the exact same tensor without re-preprocessing.
    """
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image not found at path: {path}")
        with Image.open(path) as opened:
            orig_img = opened.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        orig_img = Image.fromarray(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        orig_img = image_input.convert("RGB")
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    crop_box: Optional[Tuple[int, int, int, int]] = None
    if crop_borders:
        crop_box = compute_crop_box(orig_img, tol=crop_tolerance)
        processed_img = orig_img.crop(crop_box) if crop_box is not None else orig_img
    else:
        processed_img = orig_img

    if transform is None:
        transform = get_inference_transforms(image_size=image_size)

    tensor: torch.Tensor = transform(processed_img).unsqueeze(0)

    return {
        "tensor": tensor,
        "original_image": orig_img,
        "processed_image": processed_img,
        "crop_box": crop_box,
    }


def preprocess_fundus_image(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    image_size: int = DEFAULT_IMAGE_SIZE,
    crop_borders: bool = True,
    crop_tolerance: int = DEFAULT_CROP_TOLERANCE,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """
    Full inference preprocessing pipeline for a single retinal fundus image.

    Steps:
      1. Load file path / array and convert to PIL Image in RGB format.
      2. Optionally crop black camera borders (matching training config).
      3. Apply deterministic resize and ImageNet tensor normalization.
      4. Add batch dimension: shape [1, 3, image_size, image_size].

    Args:
        image_input: File path (str/Path), PIL Image, or NumPy RGB array.
        image_size: Target square dimension (224 for EfficientNet-B0).
        crop_borders: Whether to crop peripheral dark borders (default True).
        crop_tolerance: Threshold for border detection (default 10).
        transform: Optional custom torchvision transform.

    Returns:
        torch.Tensor: Preprocessed tensor of shape [1, 3, image_size, image_size].
    """
    result = preprocess_fundus_with_metadata(
        image_input=image_input,
        image_size=image_size,
        crop_borders=crop_borders,
        crop_tolerance=crop_tolerance,
        transform=transform,
    )
    return result["tensor"]