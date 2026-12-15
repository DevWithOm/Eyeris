from typing import Any
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinician_feedback import (
    ClinicianDecisionType,
    ClinicianFeedbackStore,
)
from ai_models.evidence_graph.nbe_pipeline import NextBestExamPipeline
from ai_models.evidence_graph.next_best_exam import (
    ExaminationConstraintConfig,
    NextBestExamRecommendation,
)
from ai_models.evidence_graph.rule_baseline import RuleBasedGraphReasoner
from backend.app.db.models import ScreeningRecord
from backend.app.db.session import get_db

router = APIRouter(prefix="/evidence", tags=["evidence-graph"])

# In-memory clinician feedback store for the local session
_feedback_store = ClinicianFeedbackStore()
_graph_builder = ClinicalEvidenceGraphBuilder()
_rule_reasoner = RuleBasedGraphReasoner()
_nbe_pipeline = NextBestExamPipeline(feedback_store=_feedback_store)


class FeedbackRequest(BaseModel):
    recommendation_id: str
    exam_name: str
    decision: ClinicianDecisionType
    reason: str
    clinician_id: str = "clinician_local"
    modified_recommendation: dict[str, Any] | None = None


class NBEConstraintsRequest(BaseModel):
    already_performed: list[str] = []
    unavailable_exams: list[str] = []
    unavailable_equipment: list[str] = []
    declined_exams: list[str] = []
    satisfied_prerequisites: list[str] = ["gradable_fundus"]
    max_recommendations: int = 3


def _record_to_pipeline_output(record: ScreeningRecord) -> dict[str, Any]:
    is_gradable = record.is_gradable if record.is_gradable is not None else True
    has_cls = record.predicted_grade is not None
    return {
        "case_id": record.case_id,
        "status": record.status,
        "quality": {
            "is_gradable": is_gradable,
            "overall_quality_score": record.overall_quality_score or (0.90 if is_gradable else 0.40),
            "metrics": {
                "sharpness_score": record.overall_quality_score or 0.85,
                "illumination_score": record.overall_quality_score or 0.85,
                "contrast_score": record.overall_quality_score or 0.85,
                "field_definition_score": 0.90 if is_gradable else 0.40,
            },
            "rejection_reasons": [] if is_gradable else ["low_quality"],
        },
        "classification": (
            {
                "predicted_grade": record.predicted_grade,
                "grade_name": record.grade_name or f"Grade {record.predicted_grade}",
                "referable_dr": bool(record.referable),
                "model_version": record.model_version,
            }
            if has_cls
            else None
        ),
        "segmentation": None,
        "explainability": (
            {
                "calibrated_confidence": record.calibrated_confidence or 0.85,
                "uncertainty_score": record.uncertainty_score or 0.12,
                "is_uncertain": (record.uncertainty_score or 0.0) > 0.35,
                "gradcam_heatmap_path": f"storage/cases/{record.case_id}/gradcam_heatmap.png",
            }
            if has_cls
            else None
        ),
        "clinical_decision": {
            "referral_recommended": bool(record.referable),
            "urgency": record.urgency or "routine",
        },
    }


@router.get("/{case_id}")
def get_evidence_analysis(case_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    record = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Screening case '{case_id}' not found.",
        )

    pipeline_output = _record_to_pipeline_output(record)
    graph = _graph_builder.build(
        pipeline_output,
        patient_id=record.patient_identifier,
        image_path=record.image_path,
    )
    rule_out = _rule_reasoner.reason(graph)
    prereqs = {"gradable_fundus"} if (record.is_gradable is not False) else set()
    nbe_res = _nbe_pipeline.run(
        graph=graph,
        model_prediction={"confidence": record.calibrated_confidence} if record.calibrated_confidence is not None else None,
        uncertainty=record.uncertainty_score,
        constraints=ExaminationConstraintConfig(satisfied_prerequisites=prereqs),
    )
    comp_res = _nbe_pipeline.completeness_pipeline.run(
        graph=graph,
        model_prediction={"confidence": record.calibrated_confidence} if record.calibrated_confidence is not None else None,
        uncertainty=record.uncertainty_score,
    )

    return {
        "case_id": case_id,
        "graph_summary": {
            "num_nodes": len(graph.nodes),
            "num_edges": len(graph.edges),
            "consistency_score": round(graph.consistency_score, 4),
            "node_types": sorted({n.node_type.value for n in graph.nodes}),
        },
        "rule_baseline": rule_out.to_dict(),
        "completeness": {
            "assessments": [a.to_dict() for a in comp_res.assessments],
            "adequacy_summary": comp_res.adequacy_summary.to_dict(),
        },
        "abstention": nbe_res.abstention_decision.to_dict(),
        "recommendations": [r.to_dict() for r in nbe_res.recommendations],
        "constraints_encountered": nbe_res.constraints_encountered,
        "unresolved_evidence_gaps": nbe_res.unresolved_evidence_gaps,
        "feedback_status": nbe_res.clinician_feedback_status,
    }


@router.post("/{case_id}/feedback")
def submit_clinician_feedback(
    case_id: str,
    payload: FeedbackRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Screening case '{case_id}' not found.",
        )

    rec_stub = NextBestExamRecommendation(
        recommendation_id=payload.recommendation_id,
        exam_name=payload.exam_name,
        evidence_gap="clinician_reviewed_gap",
        reason="Clinician feedback recorded via UI.",
        expected_evidence_gained="Pending examination execution.",
        priority=1,
        rank_score=0.0,
        relevant_requirement_ids=[],
        supporting_node_ids=[],
        constraints_and_limitations=[],
        clinician_approval_required=True,
        resolves_mandatory_requirement=False,
        why_preferred="User-selected recommendation",
    )
    fb = _feedback_store.record_feedback(
        recommendation=rec_stub,
        case_id=case_id,
        decision=payload.decision,
        reason=payload.reason,
        clinician_id=payload.clinician_id,
        modified_recommendation=payload.modified_recommendation,
    )
    return {
        "feedback": fb.to_dict(),
        "feedback_status": _feedback_store.get_status_summary(case_id),
    }


@router.post("/{case_id}/nbe")
def recompute_nbe_recommendations(
    case_id: str,
    payload: NBEConstraintsRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.query(ScreeningRecord).filter(ScreeningRecord.case_id == case_id).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Screening case '{case_id}' not found.",
        )
    pipeline_output = _record_to_pipeline_output(record)
    graph = _graph_builder.build(pipeline_output, patient_id=record.patient_identifier)
    cfg = ExaminationConstraintConfig(
        already_performed=set(payload.already_performed),
        unavailable_exams=set(payload.unavailable_exams),
        unavailable_equipment=set(payload.unavailable_equipment),
        declined_exams=set(payload.declined_exams),
        satisfied_prerequisites=set(payload.satisfied_prerequisites),
        max_recommendations=payload.max_recommendations,
    )
    nbe_res = _nbe_pipeline.run(
        graph=graph,
        model_prediction={"confidence": record.calibrated_confidence} if record.calibrated_confidence is not None else None,
        uncertainty=record.uncertainty_score,
        constraints=cfg,
    )
    return nbe_res.to_dict()
