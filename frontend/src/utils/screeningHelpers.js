export const HERO_EYE_IMAGE = "/images/hero_eye_3d.svg";

export const SAMPLE_FUNDUS_IMAGE = "/images/fundus_sample_moderate.png";

export const SAMPLE_GRADCAM_IMAGE = "/images/fundus_gradcam_overlay.png";

export const EMPTY_STATE_IMAGE = "/images/empty_state_eye.svg";

export const GRADE_META = {
  0: {
    shortLabel: "Grade 0 · No DR",
    fullTitle: "No Diabetic Retinopathy",
    description: "No observable diabetic retinopathy lesions detected in the analyzed retinal field.",
    badgeClass: "bg-light-grade-0-container text-light-on-grade-0-container",
    barClass: "bg-light-grade-0",
    textClass: "text-light-grade-0",
  },
  1: {
    shortLabel: "Grade 1 · Mild",
    fullTitle: "Mild Non-Proliferative DR",
    description: "Subtle microaneurysms detected. Routine clinical monitoring advised.",
    badgeClass: "bg-light-grade-1-container text-light-on-grade-1-container",
    barClass: "bg-light-grade-1",
    textClass: "text-light-grade-1",
  },
  2: {
    shortLabel: "Grade 2 · Moderate",
    fullTitle: "Moderate Non-Proliferative DR",
    description: "Microaneurysms and localized retinal hemorrhages detected. Requires clinical evaluation to monitor progression.",
    badgeClass: "bg-light-grade-2-container text-light-on-grade-2-container",
    barClass: "bg-light-grade-2",
    textClass: "text-light-grade-2",
  },
  3: {
    shortLabel: "Grade 3 · Severe",
    fullTitle: "Severe Non-Proliferative DR",
    description: "Extensive intraretinal hemorrhages or venous abnormalities observed. Prompt ophthalmology evaluation advised.",
    badgeClass: "bg-light-grade-3-container text-light-on-grade-3-container",
    barClass: "bg-light-grade-3",
    textClass: "text-light-grade-3",
  },
  4: {
    shortLabel: "Grade 4 · Proliferative",
    fullTitle: "Proliferative Diabetic Retinopathy",
    description: "High-risk neovascular or proliferative retinal changes suspected. Urgent specialist referral required.",
    badgeClass: "bg-light-grade-4-container text-light-on-grade-4-container",
    barClass: "bg-light-grade-4",
    textClass: "text-light-grade-4",
  },
};

export function getGradeBadge(grade, gradeName, status) {
  if (status === "rejected_quality") {
    return {
      label: "Ungraded",
      badgeClass: "bg-light-surface-container text-light-on-surface-variant",
    };
  }
  if (grade != null && GRADE_META[grade]) {
    return {
      label: GRADE_META[grade].shortLabel,
      badgeClass: GRADE_META[grade].badgeClass,
    };
  }
  return {
    label: gradeName || "Pending Review",
    badgeClass: "bg-light-surface-container text-light-on-surface-variant",
  };
}

export function formatUncertaintyLabel(uncertainty) {
  if (uncertainty == null) return "N/A";
  const tier = uncertainty <= 0.15 ? "Low" : uncertainty <= 0.35 ? "Moderate" : "High";
  return `${tier} (${uncertainty.toFixed(2)})`;
}

export function formatShortDate(dateValue) {
  if (!dateValue) return "N/A";
  return new Date(dateValue).toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

export const SAMPLE_CASES = [
  {
    case_id: "EYE-2026-0418",
    patient_label: "Patient PT-88412",
    eye_label: "Left Eye (OS)",
    created_at: "2026-12-14T10:30:00Z",
    status: "completed",
    quality_gradable: true,
    overall_quality_score: 0.92,
    predicted_grade: 2,
    grade_name: "Moderate",
    calibrated_confidence: 0.914,
    uncertainty_score: 0.08,
    referable: true,
    urgency: "within_4_weeks",
    rationale: "Microaneurysms and localized retinal hemorrhages detected. Requires clinical evaluation to monitor progression.",
    action_required: "Refer patient for dilated fundus examination and clinical management within 4 weeks.",
    image_url: SAMPLE_FUNDUS_IMAGE,
    gradcam_url: SAMPLE_GRADCAM_IMAGE,
    is_sample: true,
  },
  {
    case_id: "EYE-2026-0417",
    patient_label: "Patient PT-88390",
    eye_label: "Right Eye (OD)",
    created_at: "2026-12-14T09:15:00Z",
    status: "completed",
    quality_gradable: true,
    overall_quality_score: 0.95,
    predicted_grade: 0,
    grade_name: "No DR",
    calibrated_confidence: 0.962,
    uncertainty_score: 0.04,
    referable: false,
    urgency: "routine",
    rationale: "No referable diabetic retinopathy indicators detected.",
    action_required: "Routine annual dilated retinal monitoring.",
    image_url: SAMPLE_FUNDUS_IMAGE,
    gradcam_url: SAMPLE_GRADCAM_IMAGE,
    is_sample: true,
  },
  {
    case_id: "EYE-2026-0416",
    patient_label: "Patient PT-88354",
    eye_label: "Left Eye (OS)",
    created_at: "2026-12-13T16:45:00Z",
    status: "completed",
    quality_gradable: true,
    overall_quality_score: 0.89,
    predicted_grade: 3,
    grade_name: "Severe",
    calibrated_confidence: 0.885,
    uncertainty_score: 0.11,
    referable: true,
    urgency: "urgent",
    rationale: "Severe NPDR indicators present across multiple retinal quadrants.",
    action_required: "Urgent ophthalmology referral recommended.",
    image_url: SAMPLE_FUNDUS_IMAGE,
    gradcam_url: SAMPLE_GRADCAM_IMAGE,
    is_sample: true,
  },
  {
    case_id: "EYE-2026-0415",
    patient_label: "Patient PT-88319",
    eye_label: "Right Eye (OD)",
    created_at: "2026-12-13T11:20:00Z",
    status: "rejected_quality",
    quality_gradable: false,
    overall_quality_score: 0.42,
    predicted_grade: null,
    grade_name: null,
    calibrated_confidence: null,
    uncertainty_score: null,
    referable: false,
    urgency: "recapture",
    rationale: "Uneven illumination and peripheral motion blur detected.",
    action_required: "Retake fundus image before DR grading.",
    image_url: SAMPLE_FUNDUS_IMAGE,
    gradcam_url: null,
    is_sample: true,
  },
  {
    case_id: "EYE-2026-0414",
    patient_label: "Patient PT-88280",
    eye_label: "Left Eye (OS)",
    created_at: "2026-12-11T14:10:00Z",
    status: "completed",
    quality_gradable: true,
    overall_quality_score: 0.91,
    predicted_grade: 1,
    grade_name: "Mild",
    calibrated_confidence: 0.87,
    uncertainty_score: 0.13,
    referable: false,
    urgency: "routine",
    rationale: "Mild non-proliferative findings detected.",
    action_required: "Routine follow-up in 6–12 months.",
    image_url: SAMPLE_FUNDUS_IMAGE,
    gradcam_url: SAMPLE_GRADCAM_IMAGE,
    is_sample: true,
  },
  {
    case_id: "EYE-2026-0413",
    patient_label: "Patient PT-88241",
    eye_label: "Right Eye (OD)",
    created_at: "2026-12-10T15:05:00Z",
    status: "completed",
    quality_gradable: true,
    overall_quality_score: 0.90,
    predicted_grade: 4,
    grade_name: "Proliferative",
    calibrated_confidence: 0.932,
    uncertainty_score: 0.07,
    referable: true,
    urgency: "immediate",
    rationale: "Proliferative DR indicators detected.",
    action_required: "Immediate specialist ophthalmology evaluation.",
    image_url: SAMPLE_FUNDUS_IMAGE,
    gradcam_url: SAMPLE_GRADCAM_IMAGE,
    is_sample: true,
  },
];
