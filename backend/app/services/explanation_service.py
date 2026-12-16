from pathlib import Path
from sqlalchemy.orm import Session
from backend.app.core.config import settings
from backend.app.db.models import ScreeningRecord
from backend.app.schemas.explanation import ExplanationDetailResponse

def _pick_case_asset(case_id: str, candidates: list[str]) -> str | None:
    case_dir = Path(settings.storage_root) / "cases" / case_id
    for filename in candidates:
        if (case_dir / filename).exists():
            return f"/storage/cases/{case_id}/{filename}"
    return None

def get_explanation_for_case(case_id: str, db: Session) -> ExplanationDetailResponse | None:
    record = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
    if not record:
        return None

    target_class = record.predicted_grade
    grade_name = record.grade_name
    confidence = record.calibrated_confidence
    uncertainty = record.uncertainty_score
    is_uncertain = (uncertainty > 0.35) if uncertainty is not None else None
    is_calibrated = confidence is not None
    calibration_method = "temperature_scaling" if is_calibrated else "uncalibrated"

    case_dir = Path(settings.storage_root) / "cases" / record.case_id
    heatmap_file = case_dir / "gradcam_heatmap.png"
    overlay_file = case_dir / "gradcam_overlay.jpg"
    seg_mask_file = case_dir / "lesion_mask.png"

    heatmap_url = _pick_case_asset(record.case_id, ["gradcam_heatmap.png", "gradcam.png"])
    overlay_url = _pick_case_asset(record.case_id, ["gradcam_overlay.jpg", "gradcam_overlay.png"])
    mask_url = _pick_case_asset(record.case_id, ["lesion_mask.png"])

    return ExplanationDetailResponse(
        case_id=record.case_id,
        target_class=target_class,
        grade_name=grade_name,
        gradcam_heatmap_url=heatmap_url,
        overlay_image_url=overlay_url,
        calibrated_confidence=confidence,
        uncertainty_score=uncertainty,
        is_uncertain=is_uncertain,
        is_calibrated=is_calibrated,
        calibration_method=calibration_method,
        segmentation_mask_url=mask_url,
    )
