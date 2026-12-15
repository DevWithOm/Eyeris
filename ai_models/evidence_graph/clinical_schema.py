from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class ClinicalNodeType(str, Enum):
    PATIENT = "patient"
    EYE = "eye"
    EXAMINATION = "examination"
    MEDICAL_IMAGE = "medical_image"
    CLINICAL_FINDING = "clinical_finding"
    DISEASE = "disease"
    PREDICTION = "prediction"
    EVIDENCE_REQUIREMENT = "evidence_requirement"
    MISSING_EVIDENCE = "missing_evidence"
    PROCESSING_STAGE = "processing_stage"


class ClinicalRelationType(str, Enum):
    HAS_EYE = "has_eye"
    UNDERGOES_EXAM = "undergoes_exam"
    CAPTURES_IMAGE = "captures_image"
    PRODUCES_FINDING = "produces_finding"
    INDICATES_DISEASE = "indicates_disease"
    HAS_PREDICTION = "has_prediction"
    REQUIRES_EVIDENCE = "requires_evidence"
    MISSING_REQUIRED_EVIDENCE = "missing_required_evidence"
    FULFILLS_REQUIREMENT = "fulfills_requirement"
    DERIVED_FROM = "derived_from"
    # Processing-stage relations preserved from the 5-stage graph
    GATES = "gates"
    INFORMS = "informs"
    SUPPORTS = "supports"
    CALIBRATES = "calibrates"
    ATTENDS_TO = "attends_to"
    CORROBORATES = "corroborates"


ALLOWED_RELATIONS: dict[ClinicalRelationType, tuple[set[ClinicalNodeType], set[ClinicalNodeType]]] = {
    ClinicalRelationType.HAS_EYE: ({ClinicalNodeType.PATIENT}, {ClinicalNodeType.EYE}),
    ClinicalRelationType.UNDERGOES_EXAM: ({ClinicalNodeType.EYE}, {ClinicalNodeType.EXAMINATION}),
    ClinicalRelationType.CAPTURES_IMAGE: ({ClinicalNodeType.EXAMINATION}, {ClinicalNodeType.MEDICAL_IMAGE}),
    ClinicalRelationType.PRODUCES_FINDING: (
        {ClinicalNodeType.MEDICAL_IMAGE, ClinicalNodeType.PROCESSING_STAGE},
        {ClinicalNodeType.CLINICAL_FINDING},
    ),
    ClinicalRelationType.INDICATES_DISEASE: (
        {ClinicalNodeType.CLINICAL_FINDING, ClinicalNodeType.PREDICTION},
        {ClinicalNodeType.DISEASE},
    ),
    ClinicalRelationType.HAS_PREDICTION: (
        {ClinicalNodeType.EXAMINATION, ClinicalNodeType.PROCESSING_STAGE},
        {ClinicalNodeType.PREDICTION},
    ),
    ClinicalRelationType.REQUIRES_EVIDENCE: (
        {ClinicalNodeType.DISEASE, ClinicalNodeType.EXAMINATION},
        {ClinicalNodeType.EVIDENCE_REQUIREMENT},
    ),
    ClinicalRelationType.MISSING_REQUIRED_EVIDENCE: (
        {ClinicalNodeType.EVIDENCE_REQUIREMENT},
        {ClinicalNodeType.MISSING_EVIDENCE},
    ),
    ClinicalRelationType.FULFILLS_REQUIREMENT: (
        {ClinicalNodeType.MEDICAL_IMAGE, ClinicalNodeType.CLINICAL_FINDING, ClinicalNodeType.PROCESSING_STAGE},
        {ClinicalNodeType.EVIDENCE_REQUIREMENT},
    ),
    ClinicalRelationType.DERIVED_FROM: (
        {ClinicalNodeType.CLINICAL_FINDING, ClinicalNodeType.PREDICTION, ClinicalNodeType.PROCESSING_STAGE},
        {ClinicalNodeType.MEDICAL_IMAGE, ClinicalNodeType.PROCESSING_STAGE},
    ),
    ClinicalRelationType.GATES: ({ClinicalNodeType.PROCESSING_STAGE}, {ClinicalNodeType.PROCESSING_STAGE}),
    ClinicalRelationType.INFORMS: ({ClinicalNodeType.PROCESSING_STAGE}, {ClinicalNodeType.PROCESSING_STAGE}),
    ClinicalRelationType.SUPPORTS: ({ClinicalNodeType.PROCESSING_STAGE}, {ClinicalNodeType.PROCESSING_STAGE}),
    ClinicalRelationType.CALIBRATES: ({ClinicalNodeType.PROCESSING_STAGE}, {ClinicalNodeType.PROCESSING_STAGE}),
    ClinicalRelationType.ATTENDS_TO: ({ClinicalNodeType.PROCESSING_STAGE}, {ClinicalNodeType.PROCESSING_STAGE}),
    ClinicalRelationType.CORROBORATES: ({ClinicalNodeType.PROCESSING_STAGE}, {ClinicalNodeType.PROCESSING_STAGE}),
}


@dataclass
class ProvenanceRecord:
    source_module: str
    stage: str
    case_id: str
    model_version: str | None = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ClinicalNode:
    node_id: str
    node_type: ClinicalNodeType
    label: str
    features: list[float]
    provenance: ProvenanceRecord
    confidence: float = 1.0
    available: bool = True
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["node_type"] = self.node_type.value
        return data


@dataclass
class ClinicalEdge:
    source: str
    target: str
    relation: ClinicalRelationType
    weight: float = 1.0
    provenance: ProvenanceRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["relation"] = self.relation.value
        return data


@dataclass
class ClinicalEvidenceGraph:
    case_id: str
    nodes: list[ClinicalNode]
    edges: list[ClinicalEdge]
    consistency_score: float = 1.0

    def get_node(self, node_id: str) -> ClinicalNode | None:
        return next((n for n in self.nodes if n.node_id == node_id), None)

    def validate(self) -> None:
        node_map = {n.node_id: n for n in self.nodes}
        for edge in self.edges:
            if edge.source not in node_map:
                raise ValueError(f"Edge source '{edge.source}' not found in graph nodes.")
            if edge.target not in node_map:
                raise ValueError(f"Edge target '{edge.target}' not found in graph nodes.")
            allowed_src, allowed_dst = ALLOWED_RELATIONS[edge.relation]
            src_type = node_map[edge.source].node_type
            dst_type = node_map[edge.target].node_type
            if src_type not in allowed_src or dst_type not in allowed_dst:
                raise ValueError(
                    f"Invalid relation '{edge.relation.value}': {src_type.value} -> {dst_type.value}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "consistency_score": round(self.consistency_score, 4),
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }
