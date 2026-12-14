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


def test_explainability_skips_real_gradcam_for_missing_or_mock_classification(tmp_path: Path, monkeypatch):
    import ai_models.explainability.gradcam as gradcam_mod
    import integration.model_orchestrator as orch_mod

    test_img_path = tmp_path / "fundus.png"
    _save_textured_synthetic_fundus(test_img_path)

    def _forbid_real_gradcam(*args, **kwargs):
        raise AssertionError("Real generate_gradcam must not execute when classification is None or mocked.")

    monkeypatch.setattr(gradcam_mod, "generate_gradcam", _forbid_real_gradcam)

    # 1. Missing classification -> UNAVAILABLE
    expl_none, prov_none = orch_mod._run_explainability_stage(
        str(test_img_path),
        classification_result=None,
        config={"allow_mock": False},
    )
    assert expl_none is None
    assert prov_none["available"] is False
    assert prov_none["status"] == "UNAVAILABLE"
    assert prov_none["reason"] == "classification_unavailable"
    assert prov_none["used_shared_tensor"] is False

    # 2. End-to-end orchestrator when classification stage returns None
    monkeypatch.setattr(
        orch_mod,
        "_run_classification_stage",
        lambda *_a, **_kw: (None, {"available": False, "status": "UNAVAILABLE"}),
    )
    pipeline_res = orch_mod.orchestrate_screening("EYE-NOCLS", str(test_img_path))
    assert pipeline_res["status"] == "pending_review"
    assert pipeline_res["explainability"] is None
    assert pipeline_res["provenance"]["explainability"]["status"] == "UNAVAILABLE"

    # 3. Mocked classification with allow_mock=True -> explicit MOCK provenance without real Grad-CAM
    mock_cls = {"predicted_grade": 2, "raw_confidence": 0.68, "is_mock": True}
    expl_mock, prov_mock = orch_mod._run_explainability_stage(
        str(test_img_path),
        classification_result=mock_cls,
        config={"allow_mock": True},
    )
    assert expl_mock is not None
    assert expl_mock["status"] == "MOCK"
    assert expl_mock["is_mock"] is True
    assert expl_mock["gradcam_heatmap_path"] is None
    assert prov_mock["status"] == "MOCK"
    assert prov_mock["reason"] == "classification_is_mock"
    assert prov_mock["is_mock"] is True

    # 4. Mocked classification with allow_mock=False -> UNAVAILABLE
    expl_mock_disallowed, prov_mock_disallowed = orch_mod._run_explainability_stage(
        str(test_img_path),
        classification_result=mock_cls,
        config={"allow_mock": False},
    )
    assert expl_mock_disallowed is None
    assert prov_mock_disallowed["status"] == "UNAVAILABLE"
    assert prov_mock_disallowed["reason"] == "classification_is_mock"


def test_orchestrator_segmentation_preserves_pixel_counts_and_mask_shape(tmp_path: Path, monkeypatch):
    import ai_models.segmentation.predict as seg_predict_mod
    import integration.model_orchestrator as orch_mod
    from backend.app.schemas.prediction import LesionSegmentationResult

    test_img_path = tmp_path / "fundus_seg.png"
    _save_textured_synthetic_fundus(test_img_path)

    fake_seg = {
        "status": "SUCCESS",
        "mask_shape": [100, 128],
        "lesion_detected": True,
        "lesions_detected": True,
        "per_class_areas": {
            "MA": round(25 / 12800, 6),
            "HE": round(50 / 12800, 6),
            "EX": round(200 / 12800, 6),
            "SE": 0.0,
        },
        "per_class_pixel_counts": {"MA": 25, "HE": 50, "EX": 200, "SE": 0},
        "lesion_counts": {"MA": 1, "HE": 1, "EX": 1, "SE": 0},
        "mask_path": None,
        "overlay_path": None,
        "checkpoint_status": "tmp_ckpt.pth",
        "checkpoint_path": "tmp_ckpt.pth",
    }
    monkeypatch.setattr(seg_predict_mod, "segment_lesions", lambda **_kw: dict(fake_seg))

    seg_out, seg_prov = orch_mod._run_segmentation_stage(str(test_img_path), config={})
    assert seg_out["status"] == "AVAILABLE"
    assert seg_out["mask_shape"] == [100, 128]
    assert seg_out["lesion_areas"] == {
        "hard_exudates_pixels": 200,
        "hemorrhages_pixels": 50,
        "microaneurysms_pixels": 25,
        "cotton_wool_spots_pixels": 0,
    }
    assert seg_out["per_class_areas"]["EX"] == round(200 / 12800, 6)
    assert seg_prov["available"] is True

    validated = LesionSegmentationResult.model_validate(seg_out)
    assert validated.mask_shape == [100, 128]
    assert validated.lesion_areas.hard_exudates_pixels == 200
    assert validated.per_class_areas["EX"] == round(200 / 12800, 6)


def test_calibration_artifact_handling(tmp_path: Path):
    import json
    from ai_models.explainability.calibration import TemperatureScaler
    import integration.model_orchestrator as orch_mod

    test_img_path = tmp_path / "cal_fundus.png"
    _save_textured_synthetic_fundus(test_img_path)

    real_cls = {
        "predicted_grade": 0,
        "grade_name": "No DR",
        "probabilities": [0.80, 0.10, 0.05, 0.03, 0.02],
        "raw_confidence": 0.80,
        "is_mock": False,
    }

    # Invalid cases must fail closed as uncalibrated
    missing_path = tmp_path / "missing_cal.json"

    corrupt_path = tmp_path / "corrupt_cal.json"
    corrupt_path.write_text("{not valid json", encoding="utf-8")

    unfitted_path = tmp_path / "unfitted_cal.json"
    unfitted_path.write_text(
        json.dumps({"method": "temperature_scaling", "temperature": 1.5, "is_fitted": False}),
        encoding="utf-8",
    )

    neg_temp_path = tmp_path / "negative_temp.json"
    neg_temp_path.write_text(
        json.dumps({"method": "temperature_scaling", "temperature": -1.5, "is_fitted": True}),
        encoding="utf-8",
    )

    zero_temp_path = tmp_path / "zero_temp.json"
    zero_temp_path.write_text(
        json.dumps({"method": "temperature_scaling", "temperature": 0.0, "is_fitted": True}),
        encoding="utf-8",
    )

    for bad_path in (missing_path, corrupt_path, unfitted_path, neg_temp_path, zero_temp_path):
        expl, prov = orch_mod._run_explainability_stage(
            str(test_img_path),
            classification_result=real_cls,
            config={"case_id": "EYE-CALTEST", "calibration_artifact_path": str(bad_path)},
        )
        assert expl is not None
        assert expl["is_calibrated"] is False
        assert expl["calibration_method"] == "uncalibrated"
        assert expl["calibrated_confidence"] is None
        assert prov["is_calibrated"] is False
        assert prov["calibration_method"] == "uncalibrated"

    # Valid fitted TemperatureScaler fitted strictly on synthetic validation logits (never test data)
    rng = np.random.default_rng(7)
    val_labels = rng.integers(0, 5, size=120)
    val_logits = rng.normal(0.0, 0.3, size=(120, 5)).astype(np.float32)
    val_logits[np.arange(120), val_labels] += 3.0

    scaler = TemperatureScaler(initial_temperature=1.5)
    scaler.fit(val_logits, val_labels)
    valid_cal_path = tmp_path / "valid_temperature_scaling.json"
    scaler.save(valid_cal_path)

    expl_valid, prov_valid = orch_mod._run_explainability_stage(
        str(test_img_path),
        classification_result=real_cls,
        config={"case_id": "EYE-CALTEST", "calibration_artifact_path": str(valid_cal_path)},
    )
    assert expl_valid is not None
    assert expl_valid["is_calibrated"] is True
    assert expl_valid["calibration_method"] == "temperature_scaling"
    assert isinstance(expl_valid["calibrated_confidence"], float)
    assert 0.0 <= expl_valid["calibrated_confidence"] <= 1.0
    assert prov_valid["is_calibrated"] is True
    assert prov_valid["calibration_method"] == "temperature_scaling"
