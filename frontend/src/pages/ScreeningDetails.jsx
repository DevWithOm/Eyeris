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

export default function ScreeningDetails() {
  const { caseId } = useParams();
  const [screening, setScreening] = useState(null);
  const [explanation, setExplanation] = useState(null);
  const [evidenceData, setEvidenceData] = useState(null);
  const [feedbackBusyId, setFeedbackBusyId] = useState(null);
  const [feedbackMessage, setFeedbackMessage] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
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
        setError(err.message || `Failed to retrieve case details for ${caseId}`);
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
      <div className="page-container loading-container">
        <span className="spinner"></span>
        <p>Loading screening case {caseId}...</p>
      </div>
    );
  }

  if (error || !screening) {
    return (
      <div className="page-container">
        <div className="error-box">
          <h2>Case Not Found or Inaccessible</h2>
          <p>{error || `Case ${caseId} does not exist in the database.`}</p>
          <div className="mt-3">
            <Link to="/history" className="btn btn-primary">Return to History</Link>
          </div>
        </div>
      </div>
    );
  }

  const isQualityUnavailable = screening.overall_quality_score == null && !screening.quality_gradable;
  const isGradable = Boolean(screening.quality_gradable ?? (screening.overall_quality_score != null && screening.overall_quality_score >= 0.6));
  const isReviewRequired = !isQualityUnavailable && !isGradable && screening.overall_quality_score >= 0.35;
  const qualityBadgeLabel = isQualityUnavailable
    ? "UNAVAILABLE"
    : isGradable
    ? "GRADABLE"
    : isReviewRequired
    ? "REVIEW_REQUIRED"
    : "UNGRADABLE";
  const qualityBadgeClass = isQualityUnavailable || isReviewRequired
    ? "badge-warning"
    : isGradable
    ? "badge-success"
    : "badge-danger";
  const isReferral = Boolean(screening.referable);
  const needsManualOrRecapture = screening.urgency === "manual_review" || screening.urgency === "recapture_required";
  const imageUrl = resolveAssetUrl(screening.image_url);
  const overlayUrl = resolveAssetUrl(explanation?.overlay_image_url);
  const heatmapUrl = resolveAssetUrl(explanation?.gradcam_heatmap_url);
  const segMaskUrl = resolveAssetUrl(explanation?.segmentation_mask_url);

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
    <div className="page-container screening-details-page">
      {/* Top Breadcrumb & Actions */}
      <div className="details-header">
        <div>
          <div className="breadcrumb">
            <Link to="/history">Screenings</Link> / <span>{screening.case_id}</span>
          </div>
          <h1 className="page-title">
            Case Details: <code className="case-id">{screening.case_id}</code>
          </h1>
          <p className="page-subtitle">
            Examined on {new Date(screening.created_at).toLocaleString()} • Status: <span className="badge badge-info">{screening.status}</span>
          </p>
        </div>

        <div className="header-actions">
          <Link to={`/reports/${screening.case_id}`} className="btn btn-primary">
            📄 View Full Report
          </Link>
          <Link to="/screening/new" className="btn btn-outline">
            + New Screening
          </Link>
        </div>
      </div>

      {/* Primary Triage Alert Banner */}
      <div className={`triage-banner ${isReferral || needsManualOrRecapture ? "triage-referral" : "triage-routine"}`}>
        <div className="triage-icon">{isReferral || needsManualOrRecapture ? "⚠️" : "✅"}</div>
        <div className="triage-text">
          <h3>
            {isReferral
              ? "CLINICAL REFERRAL RECOMMENDED"
              : needsManualOrRecapture
              ? "CLINICIAN REVIEW / RECAPTURE REQUIRED"
              : "ROUTINE ANNUAL MONITORING RECOMMENDED"}
          </h3>
          <p>
            <strong>Urgency Tier:</strong> {screening.urgency ? screening.urgency.replace("_", " ").toUpperCase() : "ROUTINE"}
          </p>
          <p className="triage-rationale">{screening.rationale || "Automated assessment complete."}</p>
        </div>
      </div>

      {/* Grid of Clinical Cards */}
      <div className="details-grid">
        {/* Quality Assessment Card */}
        <div className="card detail-card">
          <div className="card-header">
            <h3>Image Quality Assessment</h3>
            <span className={`badge ${qualityBadgeClass}`}>
              {qualityBadgeLabel}
            </span>
          </div>
          <div className="card-body">
            <div className="metric-row">
              <span className="metric-label">Overall Quality Score:</span>
              <span className="metric-value">
                {screening.overall_quality_score != null
                  ? `${(screening.overall_quality_score * 100).toFixed(1)}%`
                  : "N/A"}
              </span>
            </div>
            {!isGradable && !isQualityUnavailable && (
              <div className="quality-alert-box mt-2">
                <strong>Attention:</strong>{" "}
                {isReviewRequired
                  ? "Image quality requires clinical review or verification before relying on automated grading."
                  : "Image quality was flagged as ungradable. Standard imaging protocol advises immediate recapture."}
              </div>
            )}
          </div>
        </div>

        {/* DR Classification Card */}
        <div className="card detail-card">
          <div className="card-header">
            <h3>Diabetic Retinopathy Grade</h3>
            {screening.predicted_grade != null ? (
              <span className={`grade-tag grade-${screening.predicted_grade}`}>
                Grade {screening.predicted_grade}
              </span>
            ) : (
              <span className="badge badge-warning">Unavailable</span>
            )}
          </div>
          <div className="card-body">
            {screening.predicted_grade != null ? (
              <>
                <div className="metric-row">
                  <span className="metric-label">Severity Diagnosis:</span>
                  <span className="metric-value">
                    <strong>{screening.grade_name || `Grade ${screening.predicted_grade}`}</strong>
                  </span>
                </div>
                <div className="metric-row">
                  <span className="metric-label">Model Engine:</span>
                  <span className="metric-value font-mono">{screening.model_version || "EfficientNet-B0"}</span>
                </div>
              </>
            ) : (
              <div className="unavailable-notice">
                <p><strong>Deep Learning Classification Model Unavailable:</strong></p>
                <p className="subtext">
                  The automated classifier is not loaded or weights are absent. Case has been routed for manual clinical evaluation.
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Confidence & Explainability Card */}
        <div className="card detail-card">
          <div className="card-header">
            <h3>Calibrated Confidence & Uncertainty</h3>
          </div>
          <div className="card-body">
            {screening.calibrated_confidence != null ? (
              <>
                <div className="metric-row">
                  <span className="metric-label">Temperature-Calibrated Confidence:</span>
                  <span className="metric-value">{(screening.calibrated_confidence * 100).toFixed(1)}%</span>
                </div>
                <div className="metric-row">
                  <span className="metric-label">Epistemic Uncertainty Score:</span>
                  <span className="metric-value">
                    {screening.uncertainty_score != null ? (screening.uncertainty_score * 100).toFixed(1) + "%" : "N/A"}
                  </span>
                </div>
              </>
            ) : (
              <div className="unavailable-notice">
                <p>Confidence calibration metrics not computed for this record.</p>
              </div>
            )}

            <div className="metric-row">
              <span className="metric-label">Calibration Status:</span>
              <span className="metric-value">
                {explanation?.is_calibrated ? "Calibrated (Temperature Scaling)" : "Uncalibrated"}
              </span>
            </div>

            {overlayUrl || heatmapUrl ? (
              <div className="mt-2">
                <span className="badge badge-info">Grad-CAM Heatmap Generated</span>
              </div>
            ) : (
              <div className="unavailable-notice mt-2">
                <p>Grad-CAM explainability heatmap unavailable for this case.</p>
              </div>
            )}
          </div>
        </div>

        {/* Visual Evidence Card (Original, Grad-CAM, Segmentation) */}
        <div className="card detail-card">
          <div className="card-header">
            <h3>Visual Evidence &amp; Segmentation</h3>
          </div>
          <div className="card-body">
            {imageUrl ? (
              <div className="mb-2">
                <p><strong>Original Fundus Image</strong></p>
                <img src={imageUrl} alt="Original retinal fundus" style={{ maxWidth: "100%", borderRadius: "6px" }} />
              </div>
            ) : (
              <p className="subtext">Original fundus image URL unavailable.</p>
            )}
            {overlayUrl && (
              <div className="mb-2">
                <p><strong>Grad-CAM Attention Overlay (Attribution Only — Not Lesion Segmentation)</strong></p>
                <img src={overlayUrl} alt="Grad-CAM attention overlay" style={{ maxWidth: "100%", borderRadius: "6px" }} />
              </div>
            )}
            {segMaskUrl ? (
              <div className="mb-2">
                <p><strong>Lesion Segmentation Mask</strong></p>
                <img src={segMaskUrl} alt="Lesion segmentation mask" style={{ maxWidth: "100%", borderRadius: "6px" }} />
              </div>
            ) : (
              <div className="unavailable-notice mt-2">
                <p><strong>Lesion Segmentation: UNAVAILABLE</strong></p>
                <p className="subtext">No compatible production segmentation checkpoint is active; missing masks do not imply zero lesions.</p>
              </div>
            )}
          </div>
        </div>

        {/* Action & Clinician Review Card */}
        <div className="card detail-card">
          <div className="card-header">
            <h3>Clinical Next Steps &amp; Review</h3>
          </div>
          <div className="card-body">
            <p className="action-text">{screening.action_required || "Standard protocol follow-up."}</p>
            <form onSubmit={handleReviewSave} className="mt-3">
              <div className="form-group">
                <label htmlFor="review-status">Review Workflow Status:</label>
                <select
                  id="review-status"
                  className="form-control"
                  value={reviewStatus}
                  onChange={(e) => setReviewStatus(e.target.value)}
                  disabled={reviewSaving}
                >
                  <option value="completed">completed</option>
                  <option value="pending_review">pending_review</option>
                  <option value="rejected_quality">rejected_quality</option>
                </select>
              </div>
              <div className="form-group mt-2">
                <label htmlFor="review-urgency">Clinician Urgency Override:</label>
                <select
                  id="review-urgency"
                  className="form-control"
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
              </div>
              <button type="submit" className="btn btn-outline btn-block mt-2" disabled={reviewSaving}>
                {reviewSaving ? "Saving Review..." : "Save Clinician Review"}
              </button>
              {reviewMessage && <p className="subtext mt-1">{reviewMessage}</p>}
            </form>
            <div className="mt-3">
              <Link to={`/reports/${screening.case_id}`} className="btn btn-secondary btn-block">
                Generate Official Handoff Report
              </Link>
            </div>
          </div>
        </div>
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
    </div>
  );
}

