from pathlib import Path
from sqlalchemy.orm import Session
from backend.app.core.config import settings
from backend.app.db.models import ScreeningRecord
from backend.app.schemas.explanation import ExplanationDetailResponse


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

    return ExplanationDetailResponse(
        case_id=record.case_id,
        target_class=target_class,
        grade_name=grade_name,
        gradcam_heatmap_url=f"/storage/cases/{record.case_id}/gradcam_heatmap.png" if heatmap_file.is_file() else None,
        overlay_image_url=f"/storage/cases/{record.case_id}/gradcam_overlay.jpg" if overlay_file.is_file() else None,
        calibrated_confidence=confidence,
        uncertainty_score=uncertainty,
        is_uncertain=is_uncertain,
        is_calibrated=is_calibrated,
        calibration_method=calibration_method,
        segmentation_mask_url=f"/storage/cases/{record.case_id}/lesion_mask.png" if seg_mask_file.is_file() else None,
    )
