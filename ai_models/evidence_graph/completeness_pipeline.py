from dataclasses import dataclass
from typing import Any

from ai_models.evidence_graph.abstention import (
    AbstentionDecision,
    AbstentionPolicyConfig,
    SafeAbstentionEngine,
)
from ai_models.evidence_graph.clinical_schema import ClinicalEvidenceGraph
from ai_models.evidence_graph.completeness import (
    AdequacySummary,
    EvidenceAssessment,
    EvidenceCompletenessEngine,
)
from ai_models.evidence_graph.evidence_requirements import (
    EvidenceRequirementProfile,
    get_default_dr_profile,
)


@dataclass
class CompletenessPipelineResult:
    case_id: str
    profile_id: str
    assessments: list[EvidenceAssessment]
    adequacy_summary: AdequacySummary
    abstention_decision: AbstentionDecision

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "profile_id": self.profile_id,
            "assessments": [a.to_dict() for a in self.assessments],
            "adequacy_summary": self.adequacy_summary.to_dict(),
            "abstention_decision": self.abstention_decision.to_dict(),
        }


class EvidenceCompletenessPipeline:
    """
    Isolated integration interface for Task 3: runs EvidenceCompletenessEngine
    and SafeAbstentionEngine on a ClinicalEvidenceGraph without modifying
    existing pipeline.py or other team members' code.
    """

    def __init__(
        self,
        completeness_engine: EvidenceCompletenessEngine | None = None,
        abstention_engine: SafeAbstentionEngine | None = None,
        policy_config: AbstentionPolicyConfig | None = None,
    ) -> None:
        self.completeness_engine = completeness_engine or EvidenceCompletenessEngine()
        self.abstention_engine = abstention_engine or SafeAbstentionEngine(config=policy_config)

    def run(
        self,
        graph: ClinicalEvidenceGraph,
        profile: EvidenceRequirementProfile | None = None,
        model_prediction: dict[str, Any] | None = None,
        uncertainty: float | None = None,
    ) -> CompletenessPipelineResult:
        active_profile = profile or get_default_dr_profile()
        assessments, summary = self.completeness_engine.assess(graph=graph, profile=active_profile)

        confidence: float | None = None
        if model_prediction is not None:
            if "confidence" in model_prediction and model_prediction["confidence"] is not None:
                confidence = float(model_prediction["confidence"])
            elif isinstance(model_prediction.get("probabilities"), list) and model_prediction["probabilities"]:
                confidence = float(max(model_prediction["probabilities"]))

        decision = self.abstention_engine.decide(
            assessments=assessments,
            summary=summary,
            model_confidence=confidence,
            model_uncertainty=uncertainty,
        )

        return CompletenessPipelineResult(
            case_id=graph.case_id,
            profile_id=active_profile.profile_id,
            assessments=assessments,
            adequacy_summary=summary,
            abstention_decision=decision,
        )
