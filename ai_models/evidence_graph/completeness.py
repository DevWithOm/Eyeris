from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from ai_models.evidence_graph.clinical_schema import (
    ClinicalEvidenceGraph,
    ClinicalNode,
    ClinicalNodeType,
)
from ai_models.evidence_graph.evidence_requirements import (
    EvidenceRequirement,
    EvidenceRequirementProfile,
)


class EvidenceStatus(str, Enum):
    PRESENT = "present"
    MISSING = "missing"
    NOT_PERFORMED = "not_performed"
    UNAVAILABLE = "unavailable"
    INCONCLUSIVE = "inconclusive"
    LOW_QUALITY = "low_quality"
    CONFLICTING = "conflicting"
    UNKNOWN = "unknown"


@dataclass
class EvidenceAssessment:
    requirement_id: str
    mandatory: bool
    status: EvidenceStatus
    satisfied: bool
    supporting_node_ids: list[str]
    provenance: list[dict[str, Any]]
    quality_or_confidence: float | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class AdequacySummary:
    total_requirements: int
    satisfied_requirements: int
    missing_requirements: int
    unavailable_requirements: int
    inconclusive_requirements: int
    conflicting_requirements: int
    low_quality_requirements: int
    not_performed_requirements: int
    unknown_requirements: int
    overall_adequacy_score: float
    mandatory_completion_rate: float
    all_mandatory_satisfied: bool
    inadequacy_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvidenceCompletenessEngine:
    """
    Evaluates a ClinicalEvidenceGraph against an EvidenceRequirementProfile.
    Distinguishes PRESENT, MISSING, NOT_PERFORMED, UNAVAILABLE, INCONCLUSIVE,
    LOW_QUALITY, CONFLICTING, and UNKNOWN without silently discarding conflicts.
    """

    def __init__(self, mandatory_weight: float = 0.7, optional_weight: float = 0.3) -> None:
        if mandatory_weight < 0 or optional_weight < 0 or (mandatory_weight + optional_weight) <= 0:
            raise ValueError("Weights must be non-negative and sum to > 0.")
        self.mandatory_weight = mandatory_weight
        self.optional_weight = optional_weight

    def assess(
        self,
        graph: ClinicalEvidenceGraph,
        profile: EvidenceRequirementProfile,
    ) -> tuple[list[EvidenceAssessment], AdequacySummary]:
        profile.validate()
        assessments = [self._assess_requirement(graph, req) for req in profile.requirements]
        summary = self._compute_adequacy_summary(assessments)
        return assessments, summary

    def _assess_requirement(
        self,
        graph: ClinicalEvidenceGraph,
        req: EvidenceRequirement,
    ) -> EvidenceAssessment:
        # 1. Check explicit missing_evidence nodes linked to this requirement
        missing_nodes = [
            n for n in graph.nodes
            if n.node_type == ClinicalNodeType.MISSING_EVIDENCE
            and n.attributes.get("requirement_id") == req.requirement_id
        ]

        # 2. Find matching evidence nodes by type/stage
        matching_nodes = self._find_matching_nodes(graph, req)
        if not matching_nodes and not missing_nodes:
            # Check if examination itself was not performed
            exam_nodes = [n for n in graph.nodes if n.node_type == ClinicalNodeType.EXAMINATION]
            if exam_nodes and exam_nodes[0].attributes.get("status") == "not_performed":
                return EvidenceAssessment(
                    requirement_id=req.requirement_id,
                    mandatory=req.mandatory,
                    status=EvidenceStatus.NOT_PERFORMED,
                    satisfied=False,
                    supporting_node_ids=[exam_nodes[0].node_id],
                    provenance=[exam_nodes[0].provenance.to_dict()],
                    quality_or_confidence=None,
                    reason=f"Examination was not performed for '{req.description}'.",
                )
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=EvidenceStatus.MISSING,
                satisfied=False,
                supporting_node_ids=[],
                provenance=[],
                quality_or_confidence=None,
                reason=f"No evidence nodes found for '{req.description}'.",
            )

        # 3. Handle explicit missing_evidence without available supporting nodes
        available_nodes = [n for n in matching_nodes if n.available]
        if missing_nodes and not available_nodes:
            m_node = missing_nodes[0]
            explicit_status = m_node.attributes.get("status")
            if explicit_status == EvidenceStatus.NOT_PERFORMED.value:
                status = EvidenceStatus.NOT_PERFORMED
            elif explicit_status == EvidenceStatus.UNAVAILABLE.value:
                status = EvidenceStatus.UNAVAILABLE
            else:
                status = EvidenceStatus.MISSING
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=status,
                satisfied=False,
                supporting_node_ids=[m_node.node_id],
                provenance=[m_node.provenance.to_dict()],
                quality_or_confidence=None,
                reason=m_node.label,
            )

        if not available_nodes and matching_nodes:
            n0 = matching_nodes[0]
            explicit_status = n0.attributes.get("status")
            if explicit_status == EvidenceStatus.UNKNOWN.value:
                status = EvidenceStatus.UNKNOWN
            elif explicit_status == EvidenceStatus.NOT_PERFORMED.value:
                status = EvidenceStatus.NOT_PERFORMED
            else:
                status = EvidenceStatus.UNAVAILABLE
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=status,
                satisfied=False,
                supporting_node_ids=[n.node_id for n in matching_nodes],
                provenance=[n.provenance.to_dict() for n in matching_nodes],
                quality_or_confidence=None,
                reason=f"Evidence for '{req.description}' is {status.value}.",
            )

        # 4. Check for conflicting evidence (preserve all supporting nodes)
        if self._has_conflict(graph, req, available_nodes):
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=EvidenceStatus.CONFLICTING,
                satisfied=False,
                supporting_node_ids=[n.node_id for n in available_nodes],
                provenance=[n.provenance.to_dict() for n in available_nodes],
                quality_or_confidence=min(n.confidence for n in available_nodes),
                reason=f"Conflicting evidence detected for '{req.description}'.",
            )

        # 5. Check explicit inconclusive / unknown flags or quality threshold
        primary = available_nodes[0]
        explicit_status = primary.attributes.get("status")
        if explicit_status == EvidenceStatus.INCONCLUSIVE.value:
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=EvidenceStatus.INCONCLUSIVE,
                satisfied=False,
                supporting_node_ids=[n.node_id for n in available_nodes],
                provenance=[n.provenance.to_dict() for n in available_nodes],
                quality_or_confidence=primary.confidence,
                reason=f"Evidence for '{req.description}' is inconclusive.",
            )
        if explicit_status == EvidenceStatus.UNKNOWN.value:
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=EvidenceStatus.UNKNOWN,
                satisfied=False,
                supporting_node_ids=[n.node_id for n in available_nodes],
                provenance=[n.provenance.to_dict() for n in available_nodes],
                quality_or_confidence=primary.confidence,
                reason=f"Evidence status for '{req.description}' is unknown.",
            )

        if req.min_quality is not None and primary.confidence < req.min_quality:
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=EvidenceStatus.LOW_QUALITY,
                satisfied=False,
                supporting_node_ids=[n.node_id for n in available_nodes],
                provenance=[n.provenance.to_dict() for n in available_nodes],
                quality_or_confidence=primary.confidence,
                reason=(
                    f"Quality/confidence {primary.confidence:.2f} is below minimum "
                    f"threshold {req.min_quality:.2f}."
                ),
            )

        if req.required_evidence_type == "medical_image" and not primary.attributes.get("is_gradable", True):
            return EvidenceAssessment(
                requirement_id=req.requirement_id,
                mandatory=req.mandatory,
                status=EvidenceStatus.LOW_QUALITY,
                satisfied=False,
                supporting_node_ids=[n.node_id for n in available_nodes],
                provenance=[n.provenance.to_dict() for n in available_nodes],
                quality_or_confidence=primary.confidence,
                reason="Medical image is flagged as ungradable.",
            )

        return EvidenceAssessment(
            requirement_id=req.requirement_id,
            mandatory=req.mandatory,
            status=EvidenceStatus.PRESENT,
            satisfied=True,
            supporting_node_ids=[n.node_id for n in available_nodes],
            provenance=[n.provenance.to_dict() for n in available_nodes],
            quality_or_confidence=primary.confidence,
            reason=f"Requirement '{req.description}' is satisfied.",
        )

    def _find_matching_nodes(
        self,
        graph: ClinicalEvidenceGraph,
        req: EvidenceRequirement,
    ) -> list[ClinicalNode]:
        ev_type = req.required_evidence_type
        if ev_type == "explainability":
            primary = [
                n for n in graph.nodes
                if n.node_id == "gradcam_explainability"
                or n.node_type.value == "explainability"
            ]
        else:
            primary = [n for n in graph.nodes if n.node_type.value == ev_type]

        if any(n.available for n in primary):
            return primary

        if req.substitutable_by:
            substitutes = [
                n for n in graph.nodes
                if n.node_id in req.substitutable_by and n.available
            ]
            if substitutes:
                return substitutes

        return primary

    def _has_conflict(
        self,
        graph: ClinicalEvidenceGraph,
        req: EvidenceRequirement,
        available_nodes: list[ClinicalNode],
    ) -> bool:
        if any(n.attributes.get("conflicting", False) for n in available_nodes):
            return True
        if req.required_evidence_type == "prediction":
            pred_node = available_nodes[0]
            pred_grade = int(pred_node.attributes.get("predicted_grade") or 0)
            findings = [n for n in graph.nodes if n.node_type == ClinicalNodeType.CLINICAL_FINDING and n.available]
            seg_stage = graph.get_node("lesion_segmenter")
            if pred_grade >= 2 and seg_stage and seg_stage.available and not findings:
                return True
        return False

    def _compute_adequacy_summary(self, assessments: list[EvidenceAssessment]) -> AdequacySummary:
        total = len(assessments)
        satisfied = sum(1 for a in assessments if a.satisfied)
        missing = sum(1 for a in assessments if a.status == EvidenceStatus.MISSING)
        unavailable = sum(1 for a in assessments if a.status == EvidenceStatus.UNAVAILABLE)
        inconclusive = sum(1 for a in assessments if a.status == EvidenceStatus.INCONCLUSIVE)
        conflicting = sum(1 for a in assessments if a.status == EvidenceStatus.CONFLICTING)
        low_quality = sum(1 for a in assessments if a.status == EvidenceStatus.LOW_QUALITY)
        not_performed = sum(1 for a in assessments if a.status == EvidenceStatus.NOT_PERFORMED)
        unknown = sum(1 for a in assessments if a.status == EvidenceStatus.UNKNOWN)

        mandatory_items = [a for a in assessments if a.mandatory]
        optional_items = [a for a in assessments if not a.mandatory]

        mandatory_rate = (
            sum(1 for a in mandatory_items if a.satisfied) / len(mandatory_items)
            if mandatory_items
            else 1.0
        )
        optional_rate = (
            sum(1 for a in optional_items if a.satisfied) / len(optional_items)
            if optional_items
            else 1.0
        )
        all_mandatory_satisfied = all(a.satisfied for a in mandatory_items)

        w_sum = self.mandatory_weight + self.optional_weight
        overall_score = (self.mandatory_weight * mandatory_rate + self.optional_weight * optional_rate) / w_sum

        reasons = [
            f"{a.requirement_id} ({a.status.value}): {a.reason}"
            for a in assessments
            if not a.satisfied
        ]

        return AdequacySummary(
            total_requirements=total,
            satisfied_requirements=satisfied,
            missing_requirements=missing,
            unavailable_requirements=unavailable,
            inconclusive_requirements=inconclusive,
            conflicting_requirements=conflicting,
            low_quality_requirements=low_quality,
            not_performed_requirements=not_performed,
            unknown_requirements=unknown,
            overall_adequacy_score=round(overall_score, 4),
            mandatory_completion_rate=round(mandatory_rate, 4),
            all_mandatory_satisfied=all_mandatory_satisfied,
            inadequacy_reasons=reasons,
        )
