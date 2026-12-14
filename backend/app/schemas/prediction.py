from pydantic import BaseModel, Field, model_validator


class QualityMetrics(BaseModel):
    sharpness_score: float = Field(ge=0.0, le=1.0)
    illumination_score: float = Field(ge=0.0, le=1.0)
    contrast_score: float = Field(ge=0.0, le=1.0)
    field_definition_score: float = Field(ge=0.0, le=1.0)


class QualityAssessmentResult(BaseModel):
    is_gradable: bool | None = None
    overall_quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    metrics: QualityMetrics | None = None
    rejection_reasons: list[str] = Field(default_factory=list)


class GradePredictionResult(BaseModel):
    predicted_grade: int = Field(ge=0, le=4)
    grade_name: str | None = None
    raw_probabilities: dict[str, float] | None = None
    raw_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    referable_dr: bool | None = None
    model_version: str | None = None


class LesionAreaSummary(BaseModel):
    hard_exudates_pixels: int = 0
    hemorrhages_pixels: int = 0
    microaneurysms_pixels: int = 0
    cotton_wool_spots_pixels: int = 0


class LesionSegmentationResult(BaseModel):
    status: str = "AVAILABLE"
    checkpoint_status: str | None = None
    lesions_detected: bool | None = None
    lesion_detected: bool | None = None
    mask_shape: list[int] | None = None
    lesion_areas: LesionAreaSummary | None = None
    per_class_areas: dict[str, float] | None = None
    lesion_mask_path: str | None = None
    model_version: str | None = None

    @model_validator(mode="after")
    def _sync_lesion_detected_aliases(self) -> "LesionSegmentationResult":
        if self.lesions_detected is None and self.lesion_detected is not None:
            self.lesions_detected = self.lesion_detected
        elif self.lesion_detected is None and self.lesions_detected is not None:
            self.lesion_detected = self.lesions_detected
        elif (
            self.lesions_detected is not None
            and self.lesion_detected is not None
            and self.lesions_detected != self.lesion_detected
        ):
            raise ValueError("lesions_detected and lesion_detected must match when both are provided.")
        return self
