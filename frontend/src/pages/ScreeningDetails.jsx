import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import {
  getEvidenceAnalysis,
  getExplanation,
  getScreening,
  recomputeNBERecommendations,
  resolveAssetUrl,
  submitClinicianFeedback,
  updateScreeningReview,
} from "../services/api";
import {
  GRADE_META,
  SAMPLE_CASES,
  SAMPLE_FUNDUS_IMAGE,
  SAMPLE_GRADCAM_IMAGE,
  formatShortDate,
  formatUncertaintyLabel,
} from "../utils/screeningHelpers";

export default function ScreeningDetails() {
  const { caseId } = useParams();
  const [screening, setScreening] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [evidenceData, setEvidenceData] = useState(null);
  const [feedbackBusyId, setFeedbackBusyId] = useState(null);
  const [feedbackMessage, setFeedbackMessage] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [viewMode, setViewMode] = useState("original");
  const [reviewStatus, setReviewStatus] = useState("");
  const [reviewUrgency, setReviewUrgency] = useState("");
  const [reviewSaving, setReviewSaving] = useState(false);
  const [reviewMessage, setReviewMessage] = useState(null);

  useEffect(() => {
    async function fetchCaseData() {
      try {
        setLoading(true);
        setError(null);
        const [scData, explData, evData] = await Promise.all([
          getScreening(caseId),
          getExplanation(caseId).catch(() => null),
          getEvidenceAnalysis(caseId).catch(() => null),
        ]);
        setScreening(scData);
        setExplanation(explData);
        setEvidenceData(evData);
        setReviewStatus(scData?.status || "completed");
        setReviewUrgency(scData?.urgency || "routine_monitoring");
      } catch (err) {
        const sampleMatch = SAMPLE_CASES.find((c) => c.case_id === caseId);
        if (sampleMatch) {
          setScreening(sampleMatch);
          setExplanation({
            case_id: sampleMatch.case_id,
            overlay_image_url: sampleMatch.gradcam_url,
            gradcam_heatmap_url: sampleMatch.gradcam_url,
            calibrated_confidence: sampleMatch.calibrated_confidence,
            uncertainty_score: sampleMatch.uncertainty_score,
          });
        } else {
          setError(err.message || `Failed to retrieve case details for ${caseId}`);
        }
      } finally {
        setLoading(false);
      }
    }
    fetchCaseData();
  }, [caseId]);

  async function handleReviewSave(e) {
    e.preventDefault();
    setReviewSaving(true);
    setReviewMessage(null);
    try {
      const updated = await updateScreeningReview(caseId, {
        status: reviewStatus,
        urgency: reviewUrgency,
      });
      setScreening(updated);
      setReviewMessage("Clinician review status updated.");
    } catch (err) {
      setReviewMessage(err.message || "Failed to update review status.");
    } finally {
      setReviewSaving(false);
    }
  }

  if (loading) {
    return (
      <main className="flex-1 w-full max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl">
        <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl text-center font-body text-body-md text-light-on-surface-variant">
          Loading screening case {caseId}...
        </div>
      </main>
    );
  }

  if (error || !screening) {
    return (
      <main className="flex-1 w-full max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl">
        <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl flex flex-col items-start gap-gutter-md shadow-sm">
          <h1 className="font-headline text-headline-md text-light-on-surface">Case Not Found or Inaccessible</h1>
          <p className="font-body text-body-md text-light-on-surface-variant">
            {error || `Case ${caseId} does not exist in the database.`}
          </p>
          <Link
            to="/history"
            className="inline-flex items-center justify-center rounded-full bg-light-primary text-light-on-primary px-6 py-2.5 font-body text-label-lg"
          >
            Return to History
          </Link>
        </div>
      </main>
    );
  }

  const isQualityUnavailable = screening.overall_quality_score == null && !screening.quality_gradable;
  const isGradable = Boolean(
    screening.quality_gradable ??
      (screening.overall_quality_score != null ? screening.overall_quality_score >= 0.6 : false)
  );
  const isReviewRequired = !isQualityUnavailable && !isGradable && screening.overall_quality_score >= 0.35;
  const qualityBadgeLabel = isQualityUnavailable
    ? "UNAVAILABLE"
    : isGradable
    ? "GRADABLE"
    : isReviewRequired
    ? "REVIEW_REQUIRED"
    : "UNGRADABLE";
  const isReferral = Boolean(screening.referable);
  const needsManualOrRecapture = screening.urgency === "manual_review" || screening.urgency === "recapture_required";
  const activeGrade = screening.predicted_grade;
  const gradeInfo = activeGrade != null ? GRADE_META[activeGrade] : null;

  const originalImgUrl = resolveAssetUrl(screening.image_url) || (screening.is_sample ? SAMPLE_FUNDUS_IMAGE : null);
  const gradcamImgUrl =
    resolveAssetUrl(explanation?.overlay_image_url || explanation?.gradcam_heatmap_url) ||
    (screening.is_sample ? SAMPLE_GRADCAM_IMAGE : null);
  const segMaskUrl = resolveAssetUrl(explanation?.segmentation_mask_url);
  const hasGradcam = Boolean(gradcamImgUrl);
  const activeSingleUrl = viewMode === "gradcam" && gradcamImgUrl ? gradcamImgUrl : originalImgUrl;

  async function handleFeedback(rec, decision) {
    try {
      setFeedbackBusyId(rec.recommendation_id);
      setFeedbackMessage(null);
      const res = await submitClinicianFeedback(caseId, {
        recommendation_id: rec.recommendation_id,
        exam_name: rec.exam_name,
        decision,
        reason: `Clinician marked ${decision} via Case Analysis workspace.`,
        modified_recommendation:
          decision === "modified" ? { exam_name: `${rec.exam_name} (Clinician Adjusted)` } : null,
      });
      setEvidenceData((prev) => (prev ? { ...prev, feedback_status: res.feedback_status } : prev));
      setFeedbackMessage(`Recorded '${decision.toUpperCase()}' for ${rec.exam_name}.`);
    } catch (err) {
      setFeedbackMessage(err.message || "Failed to record clinician feedback.");
    } finally {
      setFeedbackBusyId(null);
    }
  }

  async function handleRefreshNBE() {
    try {
      setFeedbackBusyId("refresh-nbe");
      const res = await recomputeNBERecommendations(caseId, {
        satisfied_prerequisites: isGradable ? ["gradable_fundus"] : [],
        max_recommendations: 3,
      });
      setEvidenceData((prev) =>
        prev
          ? {
              ...prev,
              recommendations: res.recommendations || [],
              constraints_encountered: res.constraints_encountered || [],
            }
          : prev
      );
      setFeedbackMessage("Re-evaluated Next-Best-Examination recommendations.");
    } catch (err) {
      setFeedbackMessage(err.message || "Failed to refresh NBE recommendations.");
    } finally {
      setFeedbackBusyId(null);
    }
  }

  return (
    <main className="flex-1 w-full max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl flex flex-col gap-gutter-lg">
      {/* Contextual Case Header */}
      <div className="flex flex-wrap items-center justify-between gap-gutter-md">
        <div className="flex items-center gap-gutter-md">
          <Link
            to="/history"
            aria-label="Back to Screening History"
            className="inline-flex items-center justify-center w-10 h-10 rounded-full bg-pure-white border border-light-outline-variant text-light-on-surface hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              arrow_back
            </span>
          </Link>
          <div className="flex flex-col">
            <div className="flex flex-wrap items-center gap-gutter-sm">
              <h1 className="font-headline text-headline-md text-light-on-surface">Case Analysis</h1>
              <span className="font-mono text-mono-md text-light-on-primary-container bg-light-primary-container px-3 py-0.5 rounded-full tabular-nums">
                {screening.case_id}
              </span>
            </div>
            <span className="font-body text-body-md text-light-on-surface-variant tabular-nums">
              {screening.patient_label ? `${screening.patient_label} · ` : ""}
              {screening.eye_label ? `${screening.eye_label} · ` : ""}
              Screened {formatShortDate(screening.created_at)}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-gutter-sm">
          {!screening.is_sample && (
            <Link
              to={`/reports/${screening.case_id}`}
              className="inline-flex items-center justify-center gap-2 rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-5 py-2.5 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
            >
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                description
              </span>
              <span>View Report</span>
            </Link>
          )}
          <Link
            to="/screening/new"
            className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-6 py-2.5 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              add
            </span>
            <span>New Screening</span>
          </Link>
        </div>
      </div>

      {/* Split Medical Imaging Workspace */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-xl items-start">
        {/* Left: Large Retinal Fundus & Grad-CAM Viewer */}
        <section
          aria-label="Retinal image viewer"
          className="lg:col-span-7 bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-md"
        >
          <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
            <div className="flex items-center gap-gutter-xs bg-light-surface-container-low p-1 rounded-full border border-light-outline-variant">
              <button
                type="button"
                onClick={() => setViewMode("original")}
                className={`rounded-full px-4 py-1.5 font-body text-label-md transition-colors duration-state-change ease-state-change ${
                  viewMode === "original"
                    ? "bg-pure-white text-light-primary shadow-sm"
                    : "text-light-on-surface-variant hover:text-light-on-surface"
                }`}
              >
                Original Fundus
              </button>
              <button
                type="button"
                disabled={!hasGradcam}
                onClick={() => setViewMode("gradcam")}
                className={`rounded-full px-4 py-1.5 font-body text-label-md transition-colors duration-state-change ease-state-change disabled:opacity-50 ${
                  viewMode === "gradcam"
                    ? "bg-pure-white text-light-primary shadow-sm"
                    : "text-light-on-surface-variant hover:text-light-on-surface"
                }`}
              >
                Grad-CAM Heatmap
              </button>
              <button
                type="button"
                disabled={!hasGradcam}
                onClick={() => setViewMode("split")}
                className={`rounded-full px-4 py-1.5 font-body text-label-md transition-colors duration-state-change ease-state-change disabled:opacity-50 ${
                  viewMode === "split"
                    ? "bg-pure-white text-light-primary shadow-sm"
                    : "text-light-on-surface-variant hover:text-light-on-surface"
                }`}
              >
                Side-by-Side
              </button>
            </div>

            <span
              className={`font-body text-label-md flex items-center gap-1.5 ${
                hasGradcam ? "text-light-grade-0" : "text-light-on-surface-variant"
              }`}
            >
              <span
                className={`w-2 h-2 rounded-full ${hasGradcam ? "bg-light-grade-0" : "bg-light-outline"}`}
                aria-hidden="true"
              />
              {hasGradcam ? "Grad-CAM available" : "Grad-CAM unavailable"}
            </span>
          </div>

          {viewMode !== "split" ? (
            <div className="aspect-square w-full rounded-xl overflow-hidden bg-light-inverse-surface border border-light-outline-variant">
              <img
                src={activeSingleUrl}
                alt={`Retinal fundus scan for case ${screening.case_id}`}
                className="w-full h-full object-cover"
              />
            </div>
          ) : (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-gutter-md">
              <div className="flex flex-col gap-gutter-xs">
                <div className="aspect-square rounded-xl overflow-hidden bg-light-inverse-surface border border-light-outline-variant">
                  <img src={originalImgUrl} alt="Original retinal fundus image" className="w-full h-full object-cover" />
                </div>
                <span className="font-body text-label-md text-light-on-surface-variant text-center">Original Fundus</span>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                <div className="aspect-square rounded-xl overflow-hidden bg-light-inverse-surface border border-light-outline-variant">
                  <img src={gradcamImgUrl} alt="Grad-CAM attention overlay" className="w-full h-full object-cover" />
                </div>
                <span className="font-body text-label-md text-light-on-surface-variant text-center">
                  Grad-CAM Attention
                </span>
              </div>
            </div>
          )}

          <p className="font-body text-body-md text-light-on-surface-variant">
            Grad-CAM highlights retinal regions that contributed most to the model&apos;s severity classification.
          </p>
        </section>

        {/* Right: Clinical Analysis Results Panel */}
        <aside aria-label="AI screening results" className="lg:col-span-5 flex flex-col gap-gutter-md">
          {/* DR Severity Card */}
          <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-md">
            <div className="flex items-center justify-between gap-gutter-sm">
              <span className="font-body text-label-md text-light-on-surface-variant">DR Severity Classification</span>
              <span
                className={`inline-flex items-center rounded-full px-3 py-1 font-body text-label-md ${
                  gradeInfo ? gradeInfo.badgeClass : "bg-light-surface-container text-light-on-surface-variant"
                }`}
              >
                {activeGrade != null ? `Grade ${activeGrade}` : "Pending"}
              </span>
            </div>

            <h2 className="font-headline text-headline-md text-light-on-surface">
              {gradeInfo ? gradeInfo.fullTitle : screening.grade_name || "Classification Unavailable"}
            </h2>
            <p className="font-body text-body-md text-light-on-surface-variant text-pretty">
              {screening.rationale ||
                gradeInfo?.description ||
                "Automated classification metrics are unavailable for this record."}
            </p>

            {/* Subtle 0-4 Severity Scale */}
            <div className="grid grid-cols-5 gap-1.5 pt-gutter-xs" aria-label="Severity scale 0 to 4">
              {[0, 1, 2, 3, 4].map((g) => {
                const isSelected = activeGrade === g;
                const meta = GRADE_META[g];
                return (
                  <div key={g} className="flex flex-col items-center gap-1">
                    <span
                      className={`w-full h-2 rounded-full ${
                        isSelected ? meta.barClass : meta.badgeClass.split(" ")[0]
                      }`}
                    />
                    <span
                      className={`font-body text-label-md ${
                        isSelected ? meta.textClass : "text-light-on-surface-variant"
                      }`}
                    >
                      {g}
                    </span>
                  </div>
                );
              })}
            </div>
          </article>

          {/* Image Quality & Uncertainty */}
          <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-md">
            <div className="flex items-center justify-between gap-gutter-md pb-gutter-sm border-b border-light-outline-variant">
              <span className="font-body text-body-md text-light-on-surface-variant">Image Quality</span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 font-body text-label-md ${
                  isGradable
                    ? "bg-light-grade-0-container text-light-on-grade-0-container"
                    : "bg-light-tertiary-container text-light-on-tertiary-container"
                }`}
              >
                <span className="material-symbols-outlined text-label-lg" aria-hidden="true">
                  {isGradable ? "check_circle" : "warning"}
                </span>
                {qualityBadgeLabel}
              </span>
            </div>

            {!isGradable && !isQualityUnavailable && (
              <div className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-3 font-body text-body-md text-light-on-surface-variant">
                <strong>Attention:</strong>{" "}
                {isReviewRequired
                  ? "Image quality requires clinical review or verification before relying on automated grading."
                  : "Image quality was flagged as ungradable. Standard imaging protocol advises immediate recapture."}
              </div>
            )}

            <div className="flex items-center justify-between gap-gutter-md pb-gutter-sm border-b border-light-outline-variant">
              <span className="font-body text-body-md text-light-on-surface-variant">Model Confidence</span>
              <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                {screening.calibrated_confidence != null
                  ? `${(screening.calibrated_confidence * 100).toFixed(1)}%`
                  : "N/A"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-gutter-md pb-gutter-sm border-b border-light-outline-variant">
              <span className="font-body text-body-md text-light-on-surface-variant">Calibration Status</span>
              <span className="font-body text-label-md text-light-on-surface">
                {explanation?.is_calibrated ? "Calibrated (Temperature Scaling)" : "Uncalibrated"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-gutter-md pb-gutter-sm border-b border-light-outline-variant">
              <span className="font-body text-body-md text-light-on-surface-variant">Prediction Uncertainty</span>
              <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                {formatUncertaintyLabel(screening.uncertainty_score)}
              </span>
            </div>

            <div className="flex flex-col gap-1">
              <span className="font-body text-body-md text-light-on-surface-variant">Lesion Segmentation</span>
              {segMaskUrl ? (
                <img src={segMaskUrl} alt="Lesion segmentation mask" className="w-full rounded-xl border border-light-outline-variant" />
              ) : (
                <span className="font-body text-label-md text-light-on-surface-variant">
                  Lesion Segmentation: UNAVAILABLE (missing masks do not imply zero lesions)
                </span>
              )}
            </div>
          </article>

          {/* Referral Recommendation */}
          <article
            className={`rounded-2xl p-gutter-lg flex flex-col gap-gutter-xs ${
              isReferral || needsManualOrRecapture
                ? "bg-light-tertiary-container text-light-on-tertiary-container"
                : "bg-light-grade-0-container text-light-on-grade-0-container"
            }`}
          >
            <div className="flex items-center gap-gutter-sm">
              <span className="material-symbols-outlined text-title-lg" aria-hidden="true">
                clinical_notes
              </span>
              <h3 className="font-headline text-title-lg">
                {isReferral
                  ? "Ophthalmology Referral Recommended"
                  : needsManualOrRecapture
                  ? "Clinician Review / Recapture Required"
                  : "Routine Monitoring Recommended"}
              </h3>
            </div>
            <p className="font-body text-body-md text-pretty">
              {screening.action_required ||
                (isReferral
                  ? "Refer patient for dilated fundus examination and clinical management."
                  : "Continue routine annual retinal screening follow-up.")}
            </p>
          </article>

          {/* Clinician Review Workflow */}
          {!screening.is_sample && (
            <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-sm">
              <h3 className="font-headline text-title-lg text-light-on-surface">Clinician Review &amp; Override</h3>
              <form onSubmit={handleReviewSave} className="flex flex-col gap-gutter-sm">
                <label className="flex flex-col gap-1 font-body text-label-md text-light-on-surface-variant">
                  <span>Review Workflow Status</span>
                  <select
                    id="review-status"
                    className="rounded-xl border border-light-outline-variant bg-pure-white px-3 py-2 text-body-md text-light-on-surface"
                    value={reviewStatus}
                    onChange={(e) => setReviewStatus(e.target.value)}
                    disabled={reviewSaving}
                  >
                    <option value="completed">completed</option>
                    <option value="pending_review">pending_review</option>
                    <option value="rejected_quality">rejected_quality</option>
                  </select>
                </label>
                <label className="flex flex-col gap-1 font-body text-label-md text-light-on-surface-variant">
                  <span>Clinician Urgency Override</span>
                  <select
                    id="review-urgency"
                    className="rounded-xl border border-light-outline-variant bg-pure-white px-3 py-2 text-body-md text-light-on-surface"
                    value={reviewUrgency}
                    onChange={(e) => setReviewUrgency(e.target.value)}
                    disabled={reviewSaving}
                  >
                    <option value="routine_monitoring">routine_monitoring</option>
                    <option value="routine_referral">routine_referral</option>
                    <option value="prompt_referral">prompt_referral</option>
                    <option value="urgent_referral">urgent_referral</option>
                    <option value="manual_review">manual_review</option>
                    <option value="recapture_required">recapture_required</option>
                  </select>
                </label>
                <button
                  type="submit"
                  disabled={reviewSaving}
                  className="rounded-full bg-light-primary text-light-on-primary px-5 py-2 font-body text-label-md hover:bg-light-secondary transition-colors disabled:opacity-50"
                >
                  {reviewSaving ? "Saving Review..." : "Save Clinician Review"}
                </button>
                {reviewMessage && <p className="font-body text-label-md text-light-on-surface-variant">{reviewMessage}</p>}
              </form>
            </article>
          )}

          {/* Mandatory Clinical Disclaimer */}
          <div className="rounded-xl border border-light-outline-variant bg-light-surface-container-low p-gutter-md flex items-start gap-gutter-sm">
            <span className="material-symbols-outlined text-light-primary text-title-md shrink-0 mt-0.5" aria-hidden="true">
              info
            </span>
            <p className="font-body text-body-md text-light-on-surface-variant">
              AI-generated screening support. Results require review and confirmation by a qualified clinician.
            </p>
          </div>
        </aside>
      </div>

      {/* Part B: Clinical Evidence Graph, Completeness, Safe Abstention & NBE */}
      {evidenceData && (
        <section aria-label="Evidence Graph and Safe Abstention" className="flex flex-col gap-gutter-lg pt-gutter-md">
          <div className="flex flex-wrap items-center justify-between gap-gutter-md">
            <div className="flex flex-col gap-gutter-xs">
              <h2 className="font-headline text-headline-md text-light-on-surface">
                Clinical Evidence Graph &amp; Safe Abstention
              </h2>
              <p className="font-body text-body-md text-light-on-surface-variant">
                Graph nodes: {evidenceData.graph_summary?.num_nodes ?? 0} · Edges:{" "}
                {evidenceData.graph_summary?.num_edges ?? 0} · Cross-stage consistency:{" "}
                {evidenceData.graph_summary?.consistency_score ?? 1.0}
              </p>
            </div>
            <button
              type="button"
              disabled={feedbackBusyId === "refresh-nbe"}
              onClick={handleRefreshNBE}
              className="inline-flex items-center gap-2 rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-5 py-2 font-body text-label-md hover:bg-light-primary-container transition-colors"
            >
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                refresh
              </span>
              <span>Re-evaluate Next-Best-Exam</span>
            </button>
          </div>

          {/* Safe Abstention & Adequacy Row */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg">
            <article className="lg:col-span-6 bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-md">
              <div className="flex items-center justify-between gap-gutter-sm">
                <span className="font-body text-label-md text-light-on-surface-variant">Safe Abstention Decision</span>
                <span
                  className={`inline-flex items-center rounded-full px-3 py-1 font-mono text-mono-sm uppercase ${
                    evidenceData.abstention?.action === "proceed"
                      ? "bg-light-grade-0-container text-light-on-grade-0-container"
                      : "bg-light-tertiary-container text-light-on-tertiary-container"
                  }`}
                >
                  {evidenceData.abstention?.action}
                </span>
              </div>
              <p className="font-body text-body-md text-light-on-surface">
                {evidenceData.abstention?.recommended_next_step}
              </p>
              <ul className="flex flex-col gap-1 font-body text-body-md text-light-on-surface-variant">
                {(evidenceData.abstention?.reasons || []).map((r, idx) => (
                  <li key={idx}>• {r}</li>
                ))}
              </ul>
            </article>

            <article className="lg:col-span-6 bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-md">
              <div className="flex items-center justify-between gap-gutter-sm">
                <span className="font-body text-label-md text-light-on-surface-variant">Evidence Completeness</span>
                <span className="font-mono text-mono-md text-light-on-surface">
                  Adequacy: {((evidenceData.completeness?.adequacy_summary?.overall_adequacy_score ?? 0) * 100).toFixed(0)}%
                </span>
              </div>
              <div className="flex flex-col gap-gutter-xs">
                {(evidenceData.completeness?.assessments || []).map((a) => (
                  <div
                    key={a.requirement_id}
                    className="flex items-center justify-between gap-gutter-sm rounded-xl bg-light-surface-container-low px-3 py-2"
                  >
                    <span className="font-mono text-mono-sm text-light-on-surface">{a.requirement_id}</span>
                    <span
                      className={`rounded-full px-2.5 py-0.5 font-body text-label-sm uppercase ${
                        a.satisfied
                          ? "bg-light-grade-0-container text-light-on-grade-0-container"
                          : "bg-light-tertiary-container text-light-on-tertiary-container"
                      }`}
                    >
                      {a.status}
                    </span>
                  </div>
                ))}
              </div>
            </article>
          </div>

          {/* Next-Best-Examination Recommendations & Clinician Feedback Buttons */}
          <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm flex flex-col gap-gutter-md">
            <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
              <h3 className="font-headline text-title-lg text-light-on-surface">
                Next-Best-Examination Recommendations
              </h3>
              <span className="font-body text-label-md text-light-on-surface-variant">
                Feedback recorded: {evidenceData.feedback_status?.total_feedback ?? 0}
              </span>
            </div>

            {feedbackMessage && (
              <div className="rounded-xl bg-light-primary-container text-light-on-primary-container px-4 py-2 font-body text-body-md">
                {feedbackMessage}
              </div>
            )}

            {(!evidenceData.recommendations || evidenceData.recommendations.length === 0) ? (
              <p className="font-body text-body-md text-light-on-surface-variant">
                No additional examinations recommended under current constraints.
              </p>
            ) : (
              <div className="flex flex-col gap-gutter-md">
                {evidenceData.recommendations.map((rec) => (
                  <div
                    key={rec.recommendation_id}
                    className="rounded-xl border border-light-outline-variant bg-light-surface-container-low p-gutter-md flex flex-col gap-gutter-sm"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
                      <span className="font-headline text-title-md text-light-on-surface">{rec.exam_name}</span>
                      <span className="font-mono text-mono-sm text-light-primary">
                        Priority {rec.priority} · Score {rec.rank_score}
                      </span>
                    </div>
                    <p className="font-body text-body-md text-light-on-surface-variant">
                      <strong>Gap:</strong> {rec.evidence_gap} — {rec.reason}
                    </p>
                    <div className="flex flex-wrap items-center gap-gutter-xs pt-gutter-xs">
                      {["approved", "rejected", "modified", "deferred"].map((decision) => (
                        <button
                          key={decision}
                          type="button"
                          disabled={feedbackBusyId === rec.recommendation_id}
                          onClick={() => handleFeedback(rec, decision)}
                          className="rounded-full bg-pure-white border border-light-outline-variant px-4 py-1.5 font-body text-label-md text-light-on-surface hover:bg-light-primary-container hover:text-light-primary transition-colors capitalize disabled:opacity-50"
                        >
                          {decision}
                        </button>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </article>
        </section>
      )}
    </main>
  );
}
