from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from ai_models.evidence_graph.completeness import (
    AdequacySummary,
    EvidenceAssessment,
    EvidenceStatus,
)


class AbstentionAction(str, Enum):
    PROCEED = "proceed"
    ABSTAIN = "abstain"
    ESCALATE = "escalate"
    REQUEST_EVIDENCE = "request_evidence"


@dataclass
class AbstentionPolicyConfig:
    max_uncertainty_threshold: float = 0.35
    min_confidence_threshold: float = 0.60
    min_adequacy_score: float = 0.70
    escalate_on_conflict: bool = True
    abstain_on_low_quality_mandatory: bool = True


@dataclass
class AbstentionDecision:
    action: AbstentionAction
    can_proceed: bool
    reasons: list[str]
    escalation_reasons: list[str]
    missing_evidence_ids: list[str]
    recommended_next_step: str
    disclaimer: str = (
        "Automated screening-support decision only. Never a clinical diagnosis; "
        "requires review by a qualified clinician."
    )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.value
        return data


class SafeAbstentionEngine:
    """
    Determines whether the system can PROCEED, ABSTAIN, ESCALATE, or
    REQUEST_EVIDENCE based on evidence completeness, quality, conflicts,
    and model uncertainty. Never allows a GNN prediction to override
    mandatory evidence requirements.
    """

    def __init__(self, config: AbstentionPolicyConfig | None = None) -> None:
        self.config = config or AbstentionPolicyConfig()

    def decide(
        self,
        assessments: list[EvidenceAssessment],
        summary: AdequacySummary,
        model_confidence: float | None = None,
        model_uncertainty: float | None = None,
    ) -> AbstentionDecision:
        reasons: list[str] = []
        escalation_reasons: list[str] = []
        missing_ids = [
            a.requirement_id
            for a in assessments
            if a.status in {EvidenceStatus.MISSING, EvidenceStatus.NOT_PERFORMED, EvidenceStatus.UNAVAILABLE}
        ]

        mandatory_failures = [a for a in assessments if a.mandatory and not a.satisfied]
        conflicts = [a for a in assessments if a.status == EvidenceStatus.CONFLICTING]
        inconclusive = [a for a in assessments if a.status == EvidenceStatus.INCONCLUSIVE]
        low_quality_mandatory = [
            a for a in mandatory_failures if a.status == EvidenceStatus.LOW_QUALITY
        ]
        unavailable_mandatory = [
            a for a in mandatory_failures if a.status == EvidenceStatus.UNAVAILABLE
        ]
        missing_mandatory = [
            a for a in mandatory_failures if a.status in {EvidenceStatus.MISSING, EvidenceStatus.NOT_PERFORMED}
        ]

        # 1. Conflicts -> ESCALATE
        if conflicts and self.config.escalate_on_conflict:
            for c in conflicts:
                msg = f"Conflicting evidence for {c.requirement_id}: {c.reason}"
                reasons.append(msg)
                escalation_reasons.append(msg)
            return AbstentionDecision(
                action=AbstentionAction.ESCALATE,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=escalation_reasons,
                missing_evidence_ids=missing_ids,
                recommended_next_step="Escalate case to a qualified clinician to resolve conflicting findings.",
            )

        # 2. Low-quality mandatory evidence -> ABSTAIN
        if low_quality_mandatory and self.config.abstain_on_low_quality_mandatory:
            for lq in low_quality_mandatory:
                reasons.append(f"Mandatory evidence {lq.requirement_id} failed quality check: {lq.reason}")
            return AbstentionDecision(
                action=AbstentionAction.ABSTAIN,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=[],
                missing_evidence_ids=missing_ids,
                recommended_next_step="Abstain from automated grading and request image recapture.",
            )

        # 3. Unavailable mandatory evidence -> ABSTAIN
        if unavailable_mandatory:
            for ua in unavailable_mandatory:
                reasons.append(f"Mandatory evidence {ua.requirement_id} is unavailable: {ua.reason}")
            return AbstentionDecision(
                action=AbstentionAction.ABSTAIN,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=[],
                missing_evidence_ids=missing_ids,
                recommended_next_step="Abstain until required evidence source becomes accessible.",
            )

        # 4. Missing or not-performed mandatory evidence -> REQUEST_EVIDENCE
        if missing_mandatory:
            for mm in missing_mandatory:
                reasons.append(f"Mandatory evidence {mm.requirement_id} is {mm.status.value}: {mm.reason}")
            return AbstentionDecision(
                action=AbstentionAction.REQUEST_EVIDENCE,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=[],
                missing_evidence_ids=missing_ids,
                recommended_next_step="Acquire missing mandatory evidence before continuing.",
            )

        # 5. Inconclusive mandatory evidence or unknown mandatory status -> REQUEST_EVIDENCE / ABSTAIN
        if mandatory_failures:
            for mf in mandatory_failures:
                reasons.append(f"Mandatory evidence {mf.requirement_id} is {mf.status.value}: {mf.reason}")
            action = AbstentionAction.REQUEST_EVIDENCE if inconclusive else AbstentionAction.ABSTAIN
            return AbstentionDecision(
                action=action,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=[],
                missing_evidence_ids=missing_ids,
                recommended_next_step="Collect additional diagnostic evidence or abstain from automated output.",
            )

        # 6. High model uncertainty or low model confidence -> ESCALATE
        if model_uncertainty is not None and model_uncertainty > self.config.max_uncertainty_threshold:
            msg = (
                f"Model uncertainty ({model_uncertainty:.2f}) exceeds configured threshold "
                f"({self.config.max_uncertainty_threshold:.2f})."
            )
            reasons.append(msg)
            escalation_reasons.append(msg)
            return AbstentionDecision(
                action=AbstentionAction.ESCALATE,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=escalation_reasons,
                missing_evidence_ids=missing_ids,
                recommended_next_step="Escalate to clinician review due to elevated model uncertainty.",
            )

        if model_confidence is not None and model_confidence < self.config.min_confidence_threshold:
            msg = (
                f"Model confidence ({model_confidence:.2f}) is below configured threshold "
                f"({self.config.min_confidence_threshold:.2f})."
            )
            reasons.append(msg)
            escalation_reasons.append(msg)
            return AbstentionDecision(
                action=AbstentionAction.ESCALATE,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=escalation_reasons,
                missing_evidence_ids=missing_ids,
                recommended_next_step="Escalate to clinician review due to low model confidence.",
            )

        # 7. Overall adequacy check
        if summary.overall_adequacy_score < self.config.min_adequacy_score:
            reasons.append(
                f"Overall adequacy score ({summary.overall_adequacy_score:.2f}) is below "
                f"minimum threshold ({self.config.min_adequacy_score:.2f})."
            )
            return AbstentionDecision(
                action=AbstentionAction.REQUEST_EVIDENCE,
                can_proceed=False,
                reasons=reasons,
                escalation_reasons=[],
                missing_evidence_ids=missing_ids,
                recommended_next_step="Collect missing optional evidence to meet adequacy threshold.",
            )

        return AbstentionDecision(
            action=AbstentionAction.PROCEED,
            can_proceed=True,
            reasons=["All mandatory evidence requirements and reliability thresholds are satisfied."],
            escalation_reasons=[],
            missing_evidence_ids=missing_ids,
            recommended_next_step="Proceed with clinician-reviewed screening support output.",
        )
