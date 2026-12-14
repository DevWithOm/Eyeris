from datetime import datetime, timezone
from sqlalchemy.orm import Session
from backend.app.db.models import ScreeningRecord
from backend.app.schemas.explanation import GradCAMResult
from backend.app.schemas.prediction import (
    GradePredictionResult,
    QualityAssessmentResult,
)
from backend.app.schemas.screening import (
    ClinicalDecision,
    ScreeningReportResponse,
    ScreeningResponse,
    ScreeningStatus,
)
from integration.report_generator import generate_screening_report


def get_report_for_case(case_id: str, db: Session) -> ScreeningReportResponse | None:
    record = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
    if not record:
        return None

    # Reconstruct strictly from persisted database values; never fabricate missing metrics.
    quality_result = QualityAssessmentResult(
        is_gradable=record.is_gradable,
        overall_quality_score=record.overall_quality_score,
        metrics=None,
        rejection_reasons=[],
    )

    classification_result = None
    if record.predicted_grade is not None:
        classification_result = GradePredictionResult(
            predicted_grade=record.predicted_grade,
            grade_name=record.grade_name or f"Grade {record.predicted_grade}",
            raw_probabilities=None,
            referable_dr=record.referable,
            model_version=record.model_version,
        )

    explainability_result = None
    if record.predicted_grade is not None and (
        record.calibrated_confidence is not None or record.uncertainty_score is not None
    ):
        is_cal = record.calibrated_confidence is not None
        explainability_result = GradCAMResult(
            target_class=record.predicted_grade,
            calibrated_confidence=record.calibrated_confidence,
            uncertainty_score=record.uncertainty_score,
            is_uncertain=(record.uncertainty_score > 0.35) if record.uncertainty_score is not None else None,
            is_calibrated=is_cal,
            calibration_method="temperature_scaling" if is_cal else "uncalibrated",
        )

    clinical_decision = ClinicalDecision(
        referral_recommended=record.referable,
        urgency=record.urgency,
        rationale=record.rationale,
        action_required=record.action_required,
    )

    screening_resp = ScreeningResponse(
        case_id=record.case_id,
        timestamp=record.created_at or datetime.now(timezone.utc),
        status=ScreeningStatus(record.status)
        if record.status in [s.value for s in ScreeningStatus]
        else ScreeningStatus.COMPLETED,
        quality=quality_result,
        classification=classification_result,
        segmentation=None,
        explainability=explainability_result,
        clinical_decision=clinical_decision,
    )

    report_dict = generate_screening_report(case_id, screening_resp.model_dump())

    return ScreeningReportResponse(
        report_id=report_dict["report_id"],
        case_id=record.case_id,
        generated_at=datetime.now(timezone.utc),
        patient_identifier=record.patient_identifier,
        summary_markdown=report_dict["summary_markdown"],
        screening_result=screening_resp,
    )
