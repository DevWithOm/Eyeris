from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
import uuid

from ai_models.evidence_graph.next_best_exam import NextBestExamRecommendation


class ClinicianDecisionType(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFIED = "modified"
    DEFERRED = "deferred"


@dataclass
class ClinicianFeedbackRecord:
    feedback_id: str
    recommendation_id: str
    case_id: str
    decision: ClinicianDecisionType
    reason: str
    timestamp: str
    original_recommendation: dict[str, Any]
    modified_recommendation: dict[str, Any] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["decision"] = self.decision.value
        return data


class ClinicianFeedbackStore:
    """
    Records structured clinician feedback on Next-Best-Examination
    recommendations while preserving the original recommendation.
    - APPROVED does NOT mark an examination as performed.
    - REJECTED does NOT mark a missing requirement as satisfied.
    """

    def __init__(self) -> None:
        self._records: list[ClinicianFeedbackRecord] = []

    def record_feedback(
        self,
        recommendation: NextBestExamRecommendation,
        case_id: str,
        decision: ClinicianDecisionType,
        reason: str,
        clinician_id: str = "clinician_unassigned",
        modified_recommendation: dict[str, Any] | None = None,
    ) -> ClinicianFeedbackRecord:
        if decision == ClinicianDecisionType.MODIFIED and not modified_recommendation:
            raise ValueError("modified_recommendation must be provided when decision is MODIFIED.")

        record = ClinicianFeedbackRecord(
            feedback_id=f"fb-{uuid.uuid4().hex[:8]}",
            recommendation_id=recommendation.recommendation_id,
            case_id=case_id,
            decision=decision,
            reason=reason,
            timestamp=datetime.now(timezone.utc).isoformat(),
            original_recommendation=recommendation.to_dict(),
            modified_recommendation=dict(modified_recommendation) if modified_recommendation else None,
            provenance={
                "clinician_id": clinician_id,
                "source_module": "ai_models.evidence_graph.clinician_feedback",
                "exam_completed": False,
                "requirement_satisfied": False,
            },
        )
        self._records.append(record)
        return record

    def get_feedback_for_case(self, case_id: str) -> list[ClinicianFeedbackRecord]:
        return [r for r in self._records if r.case_id == case_id]

    def get_status_summary(self, case_id: str) -> dict[str, Any]:
        records = self.get_feedback_for_case(case_id)
        counts: dict[str, int] = {d.value: 0 for d in ClinicianDecisionType}
        for r in records:
            counts[r.decision.value] += 1
        return {
            "total_feedback": len(records),
            "counts": counts,
            "records": [r.to_dict() for r in records],
        }
