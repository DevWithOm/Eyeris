from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EvidenceRequirement:
    """
    Defines a single clinical or processing-stage evidence requirement.
    NOTE: Example profiles are configurable for software testing and are NOT
    clinically validated medical guidelines.
    """

    requirement_id: str
    disease_context: str
    required_evidence_type: str
    description: str
    mandatory: bool = True
    min_quality: float | None = None
    substitutable_by: list[str] = field(default_factory=list)
    abstain_if_missing: bool = True
    rationale: str = ""

    def validate(self) -> None:
        if not self.requirement_id or not self.requirement_id.strip():
            raise ValueError("requirement_id must be a non-empty string.")
        if not self.required_evidence_type or not self.required_evidence_type.strip():
            raise ValueError(f"Requirement '{self.requirement_id}' must specify required_evidence_type.")
        if self.min_quality is not None and not (0.0 <= self.min_quality <= 1.0):
            raise ValueError(f"Requirement '{self.requirement_id}' min_quality must be in [0.0, 1.0].")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceRequirementProfile:
    """
    Collection of evidence requirements for a target clinical context.
    """

    profile_id: str
    disease_context: str
    requirements: list[EvidenceRequirement]
    clinical_validation_status: str = "unvalidated_software_testing_profile"

    def validate(self) -> None:
        if not self.profile_id or not self.profile_id.strip():
            raise ValueError("profile_id must be a non-empty string.")
        if not self.requirements:
            raise ValueError("EvidenceRequirementProfile must contain at least one requirement.")
        seen_ids: set[str] = set()
        for req in self.requirements:
            req.validate()
            if req.requirement_id in seen_ids:
                raise ValueError(f"Duplicate requirement_id '{req.requirement_id}' in profile '{self.profile_id}'.")
            seen_ids.add(req.requirement_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "disease_context": self.disease_context,
            "clinical_validation_status": self.clinical_validation_status,
            "requirements": [r.to_dict() for r in self.requirements],
        }


def get_default_dr_profile() -> EvidenceRequirementProfile:
    """
    Example configurable profile for Diabetic Retinopathy screening software tests.
    Unvalidated clinical assumptions: thresholds and mandatory flags are for
    engineering verification only and require expert clinical validation.
    """
    profile = EvidenceRequirementProfile(
        profile_id="dr_screening_default_v1",
        disease_context="diabetic_retinopathy_screening",
        requirements=[
            EvidenceRequirement(
                requirement_id="req:gradable_fundus",
                disease_context="diabetic_retinopathy_screening",
                required_evidence_type="medical_image",
                description="Gradable retinal fundus photograph",
                mandatory=True,
                min_quality=0.60,
                substitutable_by=[],
                abstain_if_missing=True,
                rationale="Automated retinal grading requires an adequately illuminated, focused fundus image.",
            ),
            EvidenceRequirement(
                requirement_id="req:dr_classification",
                disease_context="diabetic_retinopathy_screening",
                required_evidence_type="prediction",
                description="DR severity classification prediction",
                mandatory=True,
                min_quality=0.50,
                substitutable_by=[],
                abstain_if_missing=True,
                rationale="Primary severity classification is required to support screening triage.",
            ),
            EvidenceRequirement(
                requirement_id="req:lesion_segmentation",
                disease_context="diabetic_retinopathy_screening",
                required_evidence_type="clinical_finding",
                description="Retinal lesion segmentation findings",
                mandatory=False,
                min_quality=None,
                substitutable_by=["gradcam_explainability"],
                abstain_if_missing=False,
                rationale="Lesion-level findings corroborate severity grading and support clinical review.",
            ),
            EvidenceRequirement(
                requirement_id="req:gradcam_explanation",
                disease_context="diabetic_retinopathy_screening",
                required_evidence_type="explainability",
                description="Grad-CAM spatial attention map",
                mandatory=False,
                min_quality=None,
                substitutable_by=["lesion_segmenter"],
                abstain_if_missing=False,
                rationale="Spatial attribution helps clinicians verify anatomical regions driving the prediction.",
            ),
        ],
    )
    profile.validate()
    return profile
