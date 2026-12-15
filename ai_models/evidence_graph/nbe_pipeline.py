from dataclasses import dataclass
from typing import Any

from ai_models.evidence_graph.abstention import AbstentionDecision, AbstentionPolicyConfig
from ai_models.evidence_graph.clinical_schema import ClinicalEvidenceGraph
from ai_models.evidence_graph.clinician_feedback import ClinicianFeedbackStore
from ai_models.evidence_graph.completeness import AdequacySummary
from ai_models.evidence_graph.completeness_pipeline import EvidenceCompletenessPipeline
from ai_models.evidence_graph.evidence_requirements import EvidenceRequirementProfile
from ai_models.evidence_graph.next_best_exam import (
    ExaminationConstraintConfig,
    NextBestExamRecommendation,
    NextBestExaminationEngine,
)


@dataclass
class NBEPipelineResult:
    case_id: str
    adequacy_summary: AdequacySummary
    abstention_decision: AbstentionDecision
    recommendations: list[NextBestExamRecommendation]
    constraints_encountered: list[str]
    clinician_feedback_status: dict[str, Any]
    unresolved_evidence_gaps: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "adequacy_summary": self.adequacy_summary.to_dict(),
            "abstention_decision": self.abstention_decision.to_dict(),
            "recommendations": [r.to_dict() for r in self.recommendations],
            "constraints_encountered": self.constraints_encountered,
            "clinician_feedback_status": self.clinician_feedback_status,
            "unresolved_evidence_gaps": self.unresolved_evidence_gaps,
        }


class NextBestExamPipeline:
    """
    Connects EvidenceCompletenessPipeline, NextBestExaminationEngine, and
    ClinicianFeedbackStore without overriding SafeAbstentionEngine.
    """

    def __init__(
        self,
        completeness_pipeline: EvidenceCompletenessPipeline | None = None,
        nbe_engine: NextBestExaminationEngine | None = None,
        feedback_store: ClinicianFeedbackStore | None = None,
        policy_config: AbstentionPolicyConfig | None = None,
    ) -> None:
        self.completeness_pipeline = completeness_pipeline or EvidenceCompletenessPipeline(
            policy_config=policy_config
        )
        self.nbe_engine = nbe_engine or NextBestExaminationEngine()
        self.feedback_store = feedback_store or ClinicianFeedbackStore()

    def run(
        self,
        graph: ClinicalEvidenceGraph,
        profile: EvidenceRequirementProfile | None = None,
        model_prediction: dict[str, Any] | None = None,
        uncertainty: float | None = None,
        constraints: ExaminationConstraintConfig | None = None,
    ) -> NBEPipelineResult:
        comp_res = self.completeness_pipeline.run(
            graph=graph,
            profile=profile,
            model_prediction=model_prediction,
            uncertainty=uncertainty,
        )
        recs, blocked = self.nbe_engine.recommend(
            graph=graph,
            assessments=comp_res.assessments,
            constraints=constraints,
            model_uncertainty=uncertainty,
        )
        unresolved = [
            f"{a.requirement_id} ({a.status.value})"
            for a in comp_res.assessments
            if not a.satisfied
        ]
        feedback_status = self.feedback_store.get_status_summary(graph.case_id)

        return NBEPipelineResult(
            case_id=graph.case_id,
            adequacy_summary=comp_res.adequacy_summary,
            abstention_decision=comp_res.abstention_decision,
            recommendations=recs,
            constraints_encountered=blocked,
            clinician_feedback_status=feedback_status,
            unresolved_evidence_gaps=unresolved,
        )
