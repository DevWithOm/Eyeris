from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import torch

from integration.pipeline import analyse_case


def _save_textured_synthetic_fundus(path: Path, width: int = 600, height: int = 600) -> None:
    """Generates a sharp, well-exposed synthetic fundus image that legitimately passes IQA."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    center = (width // 2, height // 2)
    radius = int(min(width, height) * 0.42)
    cv2.circle(img, center, radius, (40, 108, 120), -1)
    cv2.line(img, (center[0] - radius // 2, center[1]), (center[0] + radius // 2, center[1]), (20, 40, 180), 3)
    cv2.line(img, (center[0], center[1] - radius // 2), (center[0], center[1] + radius // 2), (15, 35, 170), 2)
    cv2.line(img, (center[0] - 50, center[1] - 50), (center[0] + 50, center[1] + 50), (18, 38, 175), 2)
    cv2.circle(img, (center[0] + radius // 3, center[1]), 22, (80, 220, 240), -1)
    cv2.circle(img, (center[0] - radius // 4, center[1]), 12, (10, 20, 90), -1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path)


def test_pipeline_analyse_case_with_mock(tmp_path: Path):
    # Realistic textured retinal image passes real quality check without bypasses
    test_img_path = tmp_path / "synthetic_fundus.png"
    _save_textured_synthetic_fundus(test_img_path)

    result = analyse_case(str(test_img_path), config={"case_id": "EYE-MOCK01", "allow_mock": True})
    assert "case_id" in result
    assert result["status"] == "completed"
    assert result["quality"]["is_gradable"] is True
    assert result["classification"]["predicted_grade"] in [0, 1, 2, 3, 4]
    assert "clinical_decision" in result
    assert "disclaimer" in result
    assert result["provenance"] is not None
    assert result["explainability"]["calibrated_confidence"] is None
    assert result["explainability"]["calibration_method"] == "uncalibrated"


def test_pipeline_analyse_case_safe_default(tmp_path: Path):
    # Test with default allow_mock=False using realistic textured fundus image
    test_img_path = tmp_path / "synthetic_fundus.png"
    _save_textured_synthetic_fundus(test_img_path)

    result = analyse_case(str(test_img_path), config={"case_id": "EYE-SAFE01"})
    assert "case_id" in result
    assert result["status"] in ["completed", "pending_review"]
    assert result["provenance"] is not None
    if result["status"] == "completed":
        assert result["classification"]["predicted_grade"] in [0, 1, 2, 3, 4]
        assert result["segmentation"]["status"] == "UNAVAILABLE"
        assert result["segmentation"]["lesions_detected"] is None
        assert result["segmentation"]["lesion_detected"] is None
        assert result["explainability"]["calibrated_confidence"] is None
        assert result["explainability"]["is_calibrated"] is False
        assert result["explainability"]["calibration_method"] == "uncalibrated"
        assert result["explainability"]["raw_confidence"] is not None
        assert result["provenance"]["explainability"]["used_shared_tensor"] is True
        assert result["provenance"]["segmentation"]["available"] is False
        assert "clinical_decision" in result
    else:
        assert result["classification"] is None
        assert result["clinical_decision"]["urgency"] == "manual_review"


def test_pipeline_blank_image_rejected(tmp_path: Path):
    # Uniform blank 512x512 image MUST be rejected even if dimensions >= 256 or allow_mock=True
    blank_path = tmp_path / "blank_uniform.png"
    img = Image.new("RGB", (512, 512), color=(120, 40, 20))
    img.save(blank_path)

    for allow_mock in (False, True):
        result = analyse_case(str(blank_path), config={"allow_mock": allow_mock})
        assert result["status"] == "rejected_quality"
        assert result["quality"]["is_gradable"] is False
        assert "REASON_BLANK_IMAGE" in result["quality"]["rejection_reasons"]
        assert result["classification"] is None
        assert result["segmentation"] is None
        assert result["explainability"] is None
        assert result["clinical_decision"]["urgency"] == "recapture_required"
        assert result["provenance"]["classification"]["status"] == "SKIPPED"


def test_pipeline_quality_rejection(tmp_path: Path):
    # Create an image that fails resolution check (<256x256)
    test_tiny_path = tmp_path / "tiny_image.png"
    img = Image.new("RGB", (64, 64), color=(0, 0, 0))
    img.save(test_tiny_path)

    result = analyse_case(str(test_tiny_path))
    assert result["status"] == "rejected_quality"
    assert result["quality"]["is_gradable"] is False
    assert result["clinical_decision"]["urgency"] == "recapture_required"


def test_pipeline_gradcam_preprocessing_consistency(tmp_path: Path):
    # Verify Grad-CAM inside pipeline sees the exact same tensor & logits as predict_grade
    from ai_models.classification.model import get_gradcam_target_layer
    from ai_models.classification.predict import get_cached_model, predict_grade
    from ai_models.classification.preprocessing import preprocess_fundus_image, preprocess_fundus_with_metadata
    from ai_models.explainability.gradcam import generate_gradcam

    test_img_path = tmp_path / "consistency_fundus.png"
    _save_textured_synthetic_fundus(test_img_path)

    cls_res = predict_grade(str(test_img_path))
    cls_tensor = preprocess_fundus_image(str(test_img_path), image_size=224, crop_borders=True)
    prep = preprocess_fundus_with_metadata(str(test_img_path), image_size=224, crop_borders=True)

    assert torch.equal(cls_tensor, prep["tensor"])

    model = get_cached_model()
    target_layer = get_gradcam_target_layer(model)
    gc_res = generate_gradcam(
        image_path=str(test_img_path),
        model=model,
        target_layer=target_layer,
        target_class=cls_res["predicted_grade"],
        preprocessed_tensor=prep["tensor"],
        crop_box=prep["crop_box"],
        processed_image=prep["processed_image"],
    )

    assert gc_res["metadata"]["used_shared_tensor"] is True
    assert gc_res["predicted_class"] == cls_res["predicted_grade"]
    assert np.allclose(gc_res["class_probabilities"], cls_res["probabilities"], atol=1e-5)
