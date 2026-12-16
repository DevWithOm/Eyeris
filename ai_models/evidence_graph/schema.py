from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class ExamActionType(str, Enum):
    STOP_AND_REPORT = "stop_and_report"
    REQUEST_RECAPTURE = "request_recapture"
    RUN_SEGMENTATION_REFINEMENT = "run_segmentation_refinement"
    RUN_GRADCAM_INSPECTION = "run_gradcam_inspection"
    ESCALATE_CLINICIAN_REVIEW = "escalate_clinician_review"


@dataclass
class EvidenceNode:
    node_id: str
    node_type: str
    features: list[float]
    confidence: float = 1.0
    available: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvidenceEdge:
    source: str
    target: str
    relation: str
    weight: float = 1.0


@dataclass
class EvidenceGraph:
    case_id: str
    nodes: list[EvidenceNode]
    edges: list[EvidenceEdge]
    feature_dim: int
    consistency_score: float = 1.0

    def node_index_map(self) -> dict[str, int]:
        return {node.node_id: idx for idx, node in enumerate(self.nodes)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "feature_dim": self.feature_dim,
            "consistency_score": round(self.consistency_score, 4),
            "nodes": [asdict(n) for n in self.nodes],
            "edges": [asdict(e) for e in self.edges],
        }


@dataclass
class AdaptiveExamAction:
    action: ExamActionType
    priority: int
    rationale: str
    expected_information_gain: float
    target_stage: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["action"] = self.action.value
        return data


@dataclass
class EvidenceReasoningResult:
    case_id: str
    predicted_grade: int
    grade_probabilities: list[float]
    referral_probability: float
    calibrated_confidence: float
    uncertainty_score: float
    consistency_score: float
    node_attributions: dict[str, float]
    recommended_actions: list[AdaptiveExamAction]
    graph_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "predicted_grade": self.predicted_grade,
            "grade_probabilities": [round(p, 4) for p in self.grade_probabilities],
            "referral_probability": round(self.referral_probability, 4),
            "calibrated_confidence": round(self.calibrated_confidence, 4),
            "uncertainty_score": round(self.uncertainty_score, 4),
            "consistency_score": round(self.consistency_score, 4),
            "node_attributions": {k: round(v, 4) for k, v in self.node_attributions.items()},
            "recommended_actions": [a.to_dict() for a in self.recommended_actions],
            "graph_summary": self.graph_summary,
        }
