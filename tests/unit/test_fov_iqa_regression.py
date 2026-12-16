"""Regression tests for Task: FOV clipping false-positive fix in src/vision/quality.py."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from integration.model_orchestrator import _run_quality_stage
from src.vision.quality import FOVStatus, QualityReason, QualityStatus, assess_quality

IDRID_TRAIN_DIR = Path("data/raw/IDRiD/A. Segmentation/1. Original Images/a. Training Set")
HAS_IDRID = IDRID_TRAIN_DIR.is_dir()


def _make_synthetic_fundus(
    width: int = 768,
    height: int = 512,
    radius_scale: float = 0.56,
    center_shift: tuple[int, int] = (0, 0),
    seed: int = 7,
) -> np.ndarray:
    """Create a textured synthetic RGB fundus image."""
    rng = np.random.RandomState(seed)
    yy, xx = np.ogrid[:height, :width]
    cy = height // 2 + center_shift[1]
    cx = width // 2 + center_shift[0]
    radius = min(width, height) * radius_scale
    inside = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)

    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[inside, 0] = 165
    img[inside, 1] = 105
    img[inside, 2] = 55
    noise = rng.randint(-28, 29, size=(height, width, 3))
    img = np.clip(img.astype(np.int16) + noise * inside[..., None], 0, 255).astype(np.uint8)
    return img


def test_symmetric_top_bottom_framing_not_flagged_as_clipped():
    # radius_scale=0.56 on 768x512 touches top & bottom, leaves left & right dark, fov_ratio ~0.64
    img = _make_synthetic_fundus(width=768, height=512, radius_scale=0.56)
    res = assess_quality(img)
    assert res["field_of_view_status"] == FOVStatus.ADEQUATE.value
    assert QualityReason.FOV_CLIPPED.value not in res["reason_codes"]
    assert res["status"] == QualityStatus.GRADABLE.value
    assert res["is_gradable"] is True


def test_left_right_and_multi_edge_clipping_still_detected():
    # Wide oval/circle touching left, right, top, and bottom (or shifted to touch left+top+bottom)
    img_lr = _make_synthetic_fundus(width=512, height=512, radius_scale=0.55)
    res_lr = assess_quality(img_lr)
    assert res_lr["field_of_view_status"] == FOVStatus.PARTIAL_CLIPPED.value
    assert QualityReason.FOV_CLIPPED.value in res_lr["reason_codes"]

    img_3edge = _make_synthetic_fundus(width=768, height=512, radius_scale=0.56, center_shift=(-140, 0))
    res_3edge = assess_quality(img_3edge)
    assert res_3edge["field_of_view_status"] == FOVStatus.PARTIAL_CLIPPED.value
    assert QualityReason.FOV_CLIPPED.value in res_3edge["reason_codes"]


def test_low_fov_coverage_thresholds_preserved():
    # fov_ratio between 0.35 and 0.45 -> PARTIAL_CLIPPED
    img_review = _make_synthetic_fundus(width=768, height=512, radius_scale=0.43)
    res_review = assess_quality(img_review)
    assert res_review["field_of_view_status"] == FOVStatus.PARTIAL_CLIPPED.value
    assert res_review["status"] == QualityStatus.REVIEW_REQUIRED.value

    # fov_ratio < 0.35 -> INSUFFICIENT + REASON_FOV_TOO_SMALL
    img_small = _make_synthetic_fundus(width=768, height=512, radius_scale=0.30)
    res_small = assess_quality(img_small)
    assert res_small["field_of_view_status"] == FOVStatus.INSUFFICIENT.value
    assert QualityReason.FOV_TOO_SMALL.value in res_small["reason_codes"]
    assert res_small["status"] == QualityStatus.UNGRADABLE.value


def test_blank_and_unavailable_safety_preserved(tmp_path: Path):
    blank = np.zeros((512, 512, 3), dtype=np.uint8)
    res_blank = assess_quality(blank)
    assert res_blank["is_gradable"] is False
    assert res_blank["status"] == QualityStatus.UNGRADABLE.value

    img_path = tmp_path / "f.png"
    Image.fromarray(_make_synthetic_fundus()).save(img_path)
    with patch("computer_vision.image_quality.assess_quality", side_effect=RuntimeError("boom")):
        q, prov = _run_quality_stage(str(img_path))
    assert q["status"] == "UNAVAILABLE"
    assert "IQA_ENGINE_UNAVAILABLE" in q["reason_codes"]
    assert prov["available"] is False


@pytest.mark.skipif(not HAS_IDRID, reason="IDRiD dataset not present locally")
def test_real_idrid_08_and_01_to_05_fov_not_false_positive():
    # IDRiD_08 (EYE-517307F9) should now pass as GRADABLE with ADEQUATE FOV
    res_08 = assess_quality(str(IDRID_TRAIN_DIR / "IDRiD_08.jpg"))
    assert res_08["field_of_view_status"] == FOVStatus.ADEQUATE.value
    assert QualityReason.FOV_CLIPPED.value not in res_08["reason_codes"]
    assert res_08["status"] == QualityStatus.GRADABLE.value
    assert res_08["is_gradable"] is True

    for name in ["IDRiD_01.jpg", "IDRiD_02.jpg", "IDRiD_03.jpg", "IDRiD_04.jpg", "IDRiD_05.jpg"]:
        r = assess_quality(str(IDRID_TRAIN_DIR / name))
        assert r["field_of_view_status"] == FOVStatus.ADEQUATE.value
        assert QualityReason.FOV_CLIPPED.value not in r["reason_codes"]
