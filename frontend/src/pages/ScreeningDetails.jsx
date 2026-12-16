import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getExplanation, getScreening, resolveAssetUrl, updateScreeningReview } from "../services/api";

export default function ScreeningDetails() {
  const { caseId } = useParams();
  const [screening, setScreening] = useState(null);
  const [explanation, setExplanation] = useState(null);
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
        const [scData, explData] = await Promise.all([
          getScreening(caseId),
          getExplanation(caseId).catch(() => null),
        ]);
        setScreening(scData);
        setExplanation(explData);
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
  const isReferral = Boolean(screening.referable);
  const needsManualOrRecapture = screening.urgency === "manual_review" || screening.urgency === "recapture_required";
  const imageUrl = resolveAssetUrl(screening.image_url);
  const overlayUrl = resolveAssetUrl(explanation?.overlay_image_url);
  const heatmapUrl = resolveAssetUrl(explanation?.gradcam_heatmap_url);
  const segMaskUrl = resolveAssetUrl(explanation?.segmentation_mask_url);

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
            <span className={`badge ${isQualityUnavailable ? "badge-warning" : isGradable ? "badge-success" : "badge-danger"}`}>
              {isQualityUnavailable ? "UNAVAILABLE" : isGradable ? "GRADABLE" : "UNGRADABLE"}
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
            {!isGradable && (
              <div className="quality-alert-box mt-2">
                <strong>Attention:</strong> Image quality was flagged as ungradable. Standard imaging protocol advises immediate recapture.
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
    </div>
  );
}

