from pathlib import Path
from backend.app.core.config import settings
from backend.app.db.models import ScreeningRecord
from backend.app.db.session import get_sessionmaker
from backend.app.services.explanation_service import get_explanation_for_case
from backend.app.services.report_service import get_report_for_case


def test_report_and_explanation_do_not_fabricate_missing_values():
    SessionLocal = get_sessionmaker()
    case_id = "EYE-MISSINGVALS"
    with SessionLocal() as db:
        existing = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
        if existing:
            db.delete(existing)
            db.commit()

        rec = ScreeningRecord(
            case_id=case_id,
            status="pending_review",
            is_gradable=None,
            overall_quality_score=None,
            predicted_grade=None,
            grade_name=None,
            calibrated_confidence=None,
            uncertainty_score=None,
            referable=None,
            urgency=None,
            rationale=None,
            action_required=None,
            model_version=None,
        )
        db.add(rec)
        db.commit()

        report = get_report_for_case(case_id, db)
        assert report is not None
        assert report.screening_result.quality.is_gradable is None
        assert report.screening_result.quality.overall_quality_score is None
        assert report.screening_result.quality.metrics is None
        assert report.screening_result.classification is None
        assert report.screening_result.explainability is None
        assert report.screening_result.clinical_decision.referral_recommended is None
        assert report.screening_result.clinical_decision.urgency is None
        assert "Unavailable" in report.summary_markdown

        expl = get_explanation_for_case(case_id, db)
        assert expl is not None
        assert expl.target_class is None
        assert expl.grade_name is None
        assert expl.calibrated_confidence is None
        assert expl.uncertainty_score is None
        assert expl.is_uncertain is None
        assert expl.is_calibrated is False
        assert expl.calibration_method == "uncalibrated"
        assert expl.gradcam_heatmap_url is None
        assert expl.overlay_image_url is None
        assert expl.segmentation_mask_url is None

        db.delete(rec)
        db.commit()


def test_explanation_resolves_only_existing_artifacts(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "storage_root", str(tmp_path))
    case_id = "EYE-ARTIFACTS01"
    case_dir = tmp_path / "cases" / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "gradcam_heatmap.png").write_bytes(b"png")

    SessionLocal = get_sessionmaker()
    with SessionLocal() as db:
        existing = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
        if existing:
            db.delete(existing)
            db.commit()

        rec = ScreeningRecord(
            case_id=case_id,
            status="completed",
            is_gradable=True,
            overall_quality_score=0.88,
            predicted_grade=2,
            grade_name="Moderate",
            calibrated_confidence=None,
            uncertainty_score=0.21,
            referable=True,
            urgency="routine_referral",
            rationale="Moderate DR detected",
            action_required="Referral",
            model_version="1.0.0",
        )
        db.add(rec)
        db.commit()

        expl = get_explanation_for_case(case_id, db)
        assert expl is not None
        assert expl.gradcam_heatmap_url == f"/storage/cases/{case_id}/gradcam_heatmap.png"
        assert expl.overlay_image_url is None
        assert expl.segmentation_mask_url is None
        assert expl.calibrated_confidence is None
        assert expl.uncertainty_score == 0.21
        assert expl.is_uncertain is False
        assert expl.is_calibrated is False
        assert expl.calibration_method == "uncalibrated"

        db.delete(rec)
        db.commit()


def test_report_preserves_missing_grade_name_and_raw_confidence():
    SessionLocal = get_sessionmaker()
    case_id = "EYE-MISSINGGRADE"
    with SessionLocal() as db:
        existing = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
        if existing:
            db.delete(existing)
            db.commit()

        rec = ScreeningRecord(
            case_id=case_id,
            status="completed",
            is_gradable=True,
            overall_quality_score=0.90,
            predicted_grade=2,
            grade_name=None,
            calibrated_confidence=None,
            uncertainty_score=None,
            referable=True,
            urgency="routine_referral",
            rationale="Referable grade",
            action_required="Refer",
            model_version="1.0.0",
        )
        db.add(rec)
        db.commit()

        report = get_report_for_case(case_id, db)
        assert report is not None
        assert report.screening_result.classification is not None
        assert report.screening_result.classification.predicted_grade == 2
        assert report.screening_result.classification.grade_name is None
        assert report.screening_result.classification.raw_confidence is None
        assert report.screening_result.classification.raw_probabilities is None
        assert report.screening_result.explainability is None

        db.delete(rec)
        db.commit()
