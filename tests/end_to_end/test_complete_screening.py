from pathlib import Path
from PIL import Image
import cv2
import numpy as np

from integration.pipeline import analyse_case


def _create_synthetic_fundus_image(file_path: Path, width: int = 600, height: int = 600) -> None:
    """Creates a textured synthetic retinal fundus photograph that passes real IQA."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    center = (width // 2, height // 2)
    radius = int(min(width, height) * 0.42)
    cv2.circle(arr, center, radius, (40, 108, 120), -1)
    cv2.line(arr, (center[0] - radius // 2, center[1]), (center[0] + radius // 2, center[1]), (20, 40, 180), 3)
    cv2.line(arr, (center[0], center[1] - radius // 2), (center[0], center[1] + radius // 2), (15, 35, 170), 2)
    cv2.line(arr, (center[0] - 50, center[1] - 50), (center[0] + 50, center[1] + 50), (18, 38, 175), 2)
    cv2.circle(arr, (center[0] + radius // 3, center[1]), 22, (80, 220, 240), -1)
    cv2.circle(arr, (center[0] - radius // 4, center[1]), 12, (10, 20, 90), -1)
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(file_path)


def test_complete_screening(tmp_path: Path):
    """End-to-end integration test verifying complete screening provenance and fail-closed safety:
    Quality Assessment -> DR Classification -> Fail-Closed Segmentation -> Grad-CAM & Provenance -> Decision.
    """
    test_img = tmp_path / "complete_screening_test.png"
    _create_synthetic_fundus_image(test_img)

    result = analyse_case(str(test_img), config={"case_id": "EYE-E2E001"})

    # 1. Pipeline metadata and contract structure
    assert result["case_id"] == "EYE-E2E001"
    assert "timestamp" in result
    assert result["status"] == "completed"
    assert "disclaimer" in result

    # 2. Quality Assessment stage
    qc = result["quality"]
    assert qc["is_gradable"] is True
    assert 0.0 <= qc["overall_quality_score"] <= 1.0
    assert "metrics" in qc
    assert "sharpness_score" in qc["metrics"]
    assert "illumination_score" in qc["metrics"]

    # 3. DR Classification stage
    cls = result["classification"]
    assert cls is not None
    assert cls["predicted_grade"] in [0, 1, 2, 3, 4]
    assert isinstance(cls["grade_name"], str)
    assert "raw_probabilities" in cls
    assert isinstance(cls["referable_dr"], bool)

    # 4. Segmentation stage (fail-closed when checkpoint is unavailable)
    seg = result["segmentation"]
    assert seg is not None
    assert seg["status"] == "UNAVAILABLE"
    assert seg["lesions_detected"] is None
    assert seg["lesion_detected"] is None
    assert seg["lesion_areas"] is None
    assert seg["lesion_mask_path"] is None

    # 5. Explainability & Calibration provenance stage
    expl = result["explainability"]
    assert expl is not None
    assert "target_class" in expl
    assert expl["calibrated_confidence"] is None
    assert expl["is_calibrated"] is False
    assert expl["calibration_method"] == "uncalibrated"
    assert expl["raw_confidence"] is not None
    assert 0.0 <= expl["uncertainty_score"] <= 1.0

    # 6. Provenance
    prov = result["provenance"]
    assert prov is not None
    assert prov["classification"]["available"] is True
    assert prov["segmentation"]["available"] is False
    assert prov["segmentation"]["status"] == "UNAVAILABLE"
    assert prov["explainability"]["used_shared_tensor"] is True
    assert prov["explainability"]["calibration_method"] == "uncalibrated"

    # 7. Clinical Decision Engine
    decision = result["clinical_decision"]
    assert isinstance(decision["referral_recommended"], bool)
    assert decision["urgency"] in [
        "annual_screening",
        "routine_monitoring",
        "routine_referral",
        "prompt_referral",
        "urgent_referral",
        "urgent_review",
        "manual_review",
        "recapture_required",
    ]
    assert "rationale" in decision
    assert "action_required" in decision
