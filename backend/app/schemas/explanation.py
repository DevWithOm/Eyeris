from pydantic import BaseModel, Field


class GradCAMResult(BaseModel):
    status: str = "AVAILABLE"
    gradcam_heatmap_path: str | None = None
    overlay_image_path: str | None = None
    target_class: int = Field(ge=0, le=4)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    raw_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    uncertainty_score: float | None = Field(default=None, ge=0.0, le=1.0)
    is_uncertain: bool | None = False
    is_calibrated: bool = False
    calibration_method: str = "uncalibrated"


class ExplanationDetailResponse(BaseModel):
    case_id: str
    target_class: int | None = None
    grade_name: str | None = None
    gradcam_heatmap_url: str | None = None
    overlay_image_url: str | None = None
    calibrated_confidence: float | None = None
    uncertainty_score: float | None = None
    is_uncertain: bool | None = None
    is_calibrated: bool = False
    calibration_method: str = "uncalibrated"
    segmentation_mask_url: str | None = None
