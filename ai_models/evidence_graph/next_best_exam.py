from dataclasses import asdict, dataclass, field
from typing import Any

from ai_models.evidence_graph.clinical_schema import ClinicalEvidenceGraph
from ai_models.evidence_graph.completeness import (
    EvidenceAssessment,
    EvidenceStatus,
)


@dataclass
class ExaminationConstraintConfig:
    already_performed: set[str] = field(default_factory=set)
    unavailable_exams: set[str] = field(default_factory=set)
    unavailable_equipment: set[str] = field(default_factory=set)
    declined_exams: set[str] = field(default_factory=set)
    satisfied_prerequisites: set[str] = field(default_factory=set)
    max_recommendations: int = 3
    max_cost_units: float | None = None


@dataclass
class ExamActionSpec:
    """
    Configurable example examination action for software testing.
    Unvalidated clinical assumption: requires expert clinical validation.
    """

    action_id: str
    exam_name: str
    target_requirement_ids: list[str]
    expected_evidence: str
    required_equipment: list[str] = field(default_factory=list)
    prerequisites: list[str] = field(default_factory=list)
    cost_units: float = 1.0
    clinician_approval_required: bool = True


@dataclass
class NextBestExamRecommendation:
    recommendation_id: str
    exam_name: str
    evidence_gap: str
    reason: str
    expected_evidence_gained: str
    priority: int
    rank_score: float
    relevant_requirement_ids: list[str]
    supporting_node_ids: list[str]
    constraints_and_limitations: list[str]
    clinician_approval_required: bool
    resolves_mandatory_requirement: bool
    why_preferred: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def get_default_exam_catalog() -> list[ExamActionSpec]:
    """
    Default configurable action catalog for software testing only.
    """
    return [
        ExamActionSpec(
            action_id="exam_recapture_fundus",
            exam_name="Repeat Retinal Fundus Photography",
            target_requirement_ids=["req:gradable_fundus"],
            expected_evidence="Gradable macula-centered retinal fundus photograph",
            required_equipment=["fundus_camera"],
            prerequisites=[],
            cost_units=1.0,
            clinician_approval_required=False,
        ),
        ExamActionSpec(
            action_id="exam_run_dr_classifier",
            exam_name="Run DR Severity Classification",
            target_requirement_ids=["req:dr_classification"],
            expected_evidence="0-4 DR severity classification prediction",
            required_equipment=[],
            prerequisites=["gradable_fundus"],
            cost_units=0.5,
            clinician_approval_required=False,
        ),
        ExamActionSpec(
            action_id="exam_lesion_segmentation",
            exam_name="Run Retinal Lesion Segmentation",
            target_requirement_ids=["req:lesion_segmentation"],
            expected_evidence="Pixel-level retinal lesion segmentation findings",
            required_equipment=[],
            prerequisites=["gradable_fundus"],
            cost_units=0.5,
            clinician_approval_required=False,
        ),
        ExamActionSpec(
            action_id="exam_gradcam_inspection",
            exam_name="Generate Grad-CAM Spatial Explanation",
            target_requirement_ids=["req:gradcam_explanation"],
            expected_evidence="Grad-CAM spatial attention heatmap",
            required_equipment=[],
            prerequisites=["gradable_fundus"],
            cost_units=0.3,
            clinician_approval_required=False,
        ),
        ExamActionSpec(
            action_id="exam_dilated_ophthalmology_consult",
            exam_name="Dilated Slit-Lamp / Ophthalmology Consultation",
            target_requirement_ids=["req:dr_classification", "req:lesion_segmentation"],
            expected_evidence="Qualified clinician resolution of conflicting or uncertain findings",
            required_equipment=["slit_lamp"],
            prerequisites=[],
            cost_units=3.0,
            clinician_approval_required=True,
        ),
    ]


class NextBestExaminationEngine:
    """
    Generates constrained, transparently ranked Next-Best-Examination (NBE)
    recommendations driven by evidence gaps, conflicts, quality, and uncertainty.
    """

    def __init__(self, catalog: list[ExamActionSpec] | None = None) -> None:
        self.catalog = catalog or get_default_exam_catalog()

    def recommend(
        self,
        graph: ClinicalEvidenceGraph,
        assessments: list[EvidenceAssessment],
        constraints: ExaminationConstraintConfig | None = None,
        model_uncertainty: float | None = None,
    ) -> tuple[list[NextBestExamRecommendation], list[str]]:
        cfg = constraints or ExaminationConstraintConfig()
        assessment_map = {a.requirement_id: a for a in assessments}

        candidates: list[NextBestExamRecommendation] = []
        blocked_reasons: list[str] = []
        seen_actions: set[str] = set()

        # Identify unsatisfied requirements or elevated uncertainty
        unsatisfied = [a for a in assessments if not a.satisfied]
        if not unsatisfied and (model_uncertainty is None or model_uncertainty <= 0.35):
            return [], []

        for spec in self.catalog:
            if spec.action_id in seen_actions:
                continue

            matched = [
                assessment_map[rid]
                for rid in spec.target_requirement_ids
                if rid in assessment_map and not assessment_map[rid].satisfied
            ]
            # Also allow clinician consultation when uncertainty is elevated
            uncertainty_trigger = (
                spec.action_id == "exam_dilated_ophthalmology_consult"
                and model_uncertainty is not None
                and model_uncertainty > 0.35
            )
            if not matched and not uncertainty_trigger:
                continue

            # Check constraints
            block = self._check_constraints(spec, cfg)
            if block is not None:
                blocked_reasons.append(f"{spec.exam_name}: {block}")
                continue

            seen_actions.add(spec.action_id)
            resolves_mandatory = any(a.mandatory for a in matched)
            has_conflict = any(a.status == EvidenceStatus.CONFLICTING for a in matched)
            has_low_quality = any(a.status == EvidenceStatus.LOW_QUALITY for a in matched)
            has_inconclusive = any(a.status == EvidenceStatus.INCONCLUSIVE for a in matched)

            # Transparent, deterministic ranking score (not a medical probability)
            score = 0.0
            if resolves_mandatory:
                score += 50.0
            if has_conflict or uncertainty_trigger:
                score += 30.0
            if has_low_quality:
                score += 25.0
            if has_inconclusive:
                score += 20.0
            score += 10.0 * len(matched)
            if model_uncertainty is not None:
                score += 10.0 * min(max(model_uncertainty, 0.0), 1.0)
            score -= 0.5 * spec.cost_units

            gap_desc = (
                ", ".join(f"{a.requirement_id} ({a.status.value})" for a in matched)
                if matched
                else f"elevated_model_uncertainty ({model_uncertainty:.2f})"
            )
            supporting_nodes = sorted({nid for a in matched for nid in a.supporting_node_ids})
            why_preferred = (
                "Resolves mandatory evidence gap"
                if resolves_mandatory
                else "Addresses conflict/uncertainty or optional corroborating evidence"
            )

            candidates.append(
                NextBestExamRecommendation(
                    recommendation_id=f"nbe:{graph.case_id}:{spec.action_id}",
                    exam_name=spec.exam_name,
                    evidence_gap=gap_desc,
                    reason=matched[0].reason if matched else "Model uncertainty exceeds threshold.",
                    expected_evidence_gained=spec.expected_evidence,
                    priority=1 if resolves_mandatory or has_conflict or uncertainty_trigger else 2,
                    rank_score=round(score, 4),
                    relevant_requirement_ids=[a.requirement_id for a in matched],
                    supporting_node_ids=supporting_nodes,
                    constraints_and_limitations=[
                        "Ranking score is a deterministic software priority, not a medical probability.",
                        "Unvalidated example action profile; requires clinical judgment.",
                    ],
                    clinician_approval_required=spec.clinician_approval_required,
                    resolves_mandatory_requirement=resolves_mandatory,
                    why_preferred=why_preferred,
                )
            )

        candidates.sort(key=lambda r: (-r.rank_score, r.priority, r.recommendation_id))
        if cfg.max_recommendations >= 0:
            candidates = candidates[: cfg.max_recommendations]
        return candidates, blocked_reasons

    def _check_constraints(self, spec: ExamActionSpec, cfg: ExaminationConstraintConfig) -> str | None:
        if spec.action_id in cfg.already_performed or spec.exam_name in cfg.already_performed:
            return "examination already performed"
        if spec.action_id in cfg.unavailable_exams or spec.exam_name in cfg.unavailable_exams:
            return "examination unavailable"
        if spec.action_id in cfg.declined_exams or spec.exam_name in cfg.declined_exams:
            return "declined by patient or clinician"
        for eq in spec.required_equipment:
            if eq in cfg.unavailable_equipment:
                return f"required equipment '{eq}' unavailable"
        for prereq in spec.prerequisites:
            if prereq not in cfg.satisfied_prerequisites:
                return f"unsatisfied prerequisite '{prereq}'"
        if cfg.max_cost_units is not None and spec.cost_units > cfg.max_cost_units:
            return f"cost {spec.cost_units} exceeds max_cost_units {cfg.max_cost_units}"
        return None
