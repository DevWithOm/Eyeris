"""Regression tests for Task 4.1: Removal of unsafe PIL 0.90 IQA fallback."""

import builtins
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from backend.app.schemas.prediction import QualityAssessmentResult
from integration.decision_engine import evaluate_screening_decision
from integration.model_orchestrator import _run_quality_stage, orchestrate_screening


def _make_textured_fundus_image(path: Path, size: tuple[int, int] = (512, 512)) -> Path:
    rng = np.random.RandomState(42)
    h, w = size[1], size[0]
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h // 2, w // 2
    radius = min(h, w) * 0.44
    inside = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (radius ** 2)

    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[inside, 0] = 175
    img[inside, 1] = 95
    img[inside, 2] = 45
    noise = rng.randint(-18, 19, size=(h, w, 3))
    img = np.clip(img.astype(np.int16) + noise * inside[..., None], 0, 255).astype(np.uint8)
    Image.fromarray(img, mode="RGB").save(path)
    return path


def test_iqa_exception_fails_closed_without_090_fallback(tmp_path: Path):
    img_path = _make_textured_fundus_image(tmp_path / "fundus.png")
    with patch("computer_vision.image_quality.assess_quality", side_effect=RuntimeError("OpenCV failure")):
        quality, prov = _run_quality_stage(str(img_path))

    assert quality["status"] == "UNAVAILABLE"
    assert quality["is_gradable"] is False
    assert quality["overall_quality_score"] is None
    assert quality["quality_score"] is None
    assert quality["overall_quality_score"] != 0.90
    assert "IQA_ENGINE_UNAVAILABLE" in quality["reason_codes"]
    assert "IQA_ENGINE_UNAVAILABLE" in quality["rejection_reasons"]
    assert prov["available"] is False
    assert prov["status"] == "UNAVAILABLE"
    assert QualityAssessmentResult(**quality).overall_quality_score is None


def test_missing_iqa_engine_import_error_fails_closed(tmp_path: Path):
    img_path = _make_textured_fundus_image(tmp_path / "fundus.png")
    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name == "computer_vision.image_quality":
            raise ImportError("No module named computer_vision.image_quality")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_mock_import):
        quality, prov = _run_quality_stage(str(img_path))

    assert quality["status"] == "UNAVAILABLE"
    assert quality["is_gradable"] is False
    assert quality["overall_quality_score"] is None
    assert "IQA_ENGINE_UNAVAILABLE" in quality["reason_codes"]
    assert prov["available"] is False
    assert prov["status"] == "UNAVAILABLE"


def test_corrupt_image_never_classified_gradable_or_090(tmp_path: Path):
    corrupt_path = tmp_path / "corrupt.jpg"
    corrupt_path.write_bytes(b"not-a-valid-image-stream")

    quality, prov = _run_quality_stage(str(corrupt_path))
    assert quality["is_gradable"] is False
    assert quality["status"] in {"UNGRADABLE", "UNAVAILABLE"}
    assert quality["overall_quality_score"] != 0.90


def test_valid_image_successful_iqa(tmp_path: Path):
    img_path = _make_textured_fundus_image(tmp_path / "valid_fundus.png")
    quality, prov = _run_quality_stage(str(img_path))

    assert prov["available"] is True
    assert prov["status"] == "AVAILABLE"
    assert prov["engine"] == "heuristic_cv"
    assert quality["status"] in {"GRADABLE", "REVIEW_REQUIRED", "UNGRADABLE"}
    assert isinstance(quality["overall_quality_score"], float)


def test_downstream_orchestration_and_decision_handle_iqa_unavailable(tmp_path: Path):
    img_path = _make_textured_fundus_image(tmp_path / "fundus.png")
    with patch("computer_vision.image_quality.assess_quality", side_effect=AttributeError("broken engine")):
        result = orchestrate_screening(case_id="case-iqa-test", image_path=str(img_path))

    qa = result["quality"]
    assert qa["status"] == "UNAVAILABLE"
    assert qa["is_gradable"] is False
    assert qa["overall_quality_score"] is None
    assert "IQA_ENGINE_UNAVAILABLE" in qa["reason_codes"]
    assert result["provenance"]["quality"]["available"] is False
    assert result["provenance"]["classification"]["status"] == "SKIPPED"
    assert result["provenance"]["classification"]["reason"] == "iqa_engine_unavailable"
    assert result["provenance"]["segmentation"]["status"] == "SKIPPED"
    assert result["provenance"]["explainability"]["status"] == "SKIPPED"
    assert result["clinical_decision"]["referral_recommended"] is False
    assert result["clinical_decision"]["review_required"] is True
    assert result["clinical_decision"]["urgency"] == "manual_review"
    assert "IQA_ENGINE_UNAVAILABLE" in result["clinical_decision"]["rationale"]

    # Direct decision_engine check
    dec = evaluate_screening_decision(
        quality={"status": "UNAVAILABLE", "is_gradable": False, "overall_quality_score": None, "reason_codes": ["IQA_ENGINE_UNAVAILABLE"]},
        classification=None,
    )
    assert dec["urgency"] == "manual_review"
    assert dec["review_required"] is True
