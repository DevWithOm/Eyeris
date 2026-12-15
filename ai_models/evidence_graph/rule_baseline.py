from dataclasses import asdict, dataclass, field
from typing import Any

from ai_models.evidence_graph.clinical_schema import (
    ClinicalEvidenceGraph,
    ClinicalNodeType,
    ClinicalRelationType,
)


@dataclass
class RuleBaselineOutput:
    case_id: str
    predicted_grade: int
    referable_dr: bool
    confidence: float
    missing_evidence: list[str]
    conflicts: list[str]
    reasoning_steps: list[str]
    node_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RuleBasedGraphReasoner:
    """
    Interpretable rule-based baseline operating directly on ClinicalEvidenceGraph
    entities and typed relationships. Independent of EvidenceGNN.
    """

    def reason(self, graph: ClinicalEvidenceGraph) -> RuleBaselineOutput:
        reasoning_steps: list[str] = []
        missing_evidence: list[str] = []
        conflicts: list[str] = []

        node_counts: dict[str, int] = {}
        for node in graph.nodes:
            key = node.node_type.value
            node_counts[key] = node_counts.get(key, 0) + 1

        # 1. Detect missing evidence nodes & unfulfilled requirements
        for node in graph.nodes:
            if node.node_type == ClinicalNodeType.MISSING_EVIDENCE:
                missing_evidence.append(node.label)
                reasoning_steps.append(f"Missing evidence detected: {node.label}.")

        # 2. Inspect image quality & prediction nodes
        img_nodes = [n for n in graph.nodes if n.node_type == ClinicalNodeType.MEDICAL_IMAGE]
        pred_nodes = [n for n in graph.nodes if n.node_type == ClinicalNodeType.PREDICTION]
        finding_nodes = [n for n in graph.nodes if n.node_type == ClinicalNodeType.CLINICAL_FINDING]
        disease_nodes = [n for n in graph.nodes if n.node_type == ClinicalNodeType.DISEASE]

        is_gradable = True
        if img_nodes:
            is_gradable = bool(img_nodes[0].attributes.get("is_gradable", True))
            q_score = float(img_nodes[0].confidence)
            reasoning_steps.append(
                f"Medical image quality: {'gradable' if is_gradable else 'ungradable'} (score={q_score:.2f})."
            )

        predicted_grade = 0
        confidence = 0.5
        if pred_nodes and pred_nodes[0].available:
            predicted_grade = int(pred_nodes[0].attributes.get("predicted_grade") or 0)
            confidence = float(pred_nodes[0].confidence)
            reasoning_steps.append(
                f"Upstream prediction node indicates Grade {predicted_grade} (confidence={confidence:.2f})."
            )
        else:
            reasoning_steps.append("No available prediction node; defaulting to conservative Grade 0.")

        referable_dr = predicted_grade >= 2
        if disease_nodes and disease_nodes[0].attributes.get("referable_dr"):
            referable_dr = True

        # 3. Conflict detection across typed relationships
        if not is_gradable and pred_nodes and pred_nodes[0].available:
            conflicts.append("Prediction exists despite ungradable medical image.")
            reasoning_steps.append("Conflict: prediction node present on ungradable image.")

        seg_edges = [
            e for e in graph.edges
            if e.source == "lesion_segmenter" and e.relation == ClinicalRelationType.PRODUCES_FINDING
        ]
        if referable_dr and not finding_nodes and not seg_edges:
            conflicts.append("Referable DR predicted without supporting clinical lesion findings.")
            reasoning_steps.append("Conflict: referable DR lacks lesion finding evidence.")

        if not referable_dr and finding_nodes:
            conflicts.append("Clinical lesion findings present despite non-referable DR grade.")
            reasoning_steps.append("Conflict: lesion findings contradict non-referable grade.")

        if not conflicts:
            reasoning_steps.append("No cross-entity conflicts detected in clinical evidence graph.")

        return RuleBaselineOutput(
            case_id=graph.case_id,
            predicted_grade=predicted_grade,
            referable_dr=referable_dr,
            confidence=confidence,
            missing_evidence=missing_evidence,
            conflicts=conflicts,
            reasoning_steps=reasoning_steps,
            node_counts=node_counts,
        )
