import React, { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { getExplanation, getScreening, resolveAssetUrl } from "../services/api";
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
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [viewMode, setViewMode] = useState("original");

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

  const isGradable =
    screening.quality_gradable ??
    (screening.overall_quality_score != null ? screening.overall_quality_score >= 0.6 : true);
  const isReferral = Boolean(screening.referable);
  const activeGrade = screening.predicted_grade;
  const gradeInfo = activeGrade != null ? GRADE_META[activeGrade] : null;

  const originalImgUrl = resolveAssetUrl(screening.image_url) || SAMPLE_FUNDUS_IMAGE;
  const gradcamImgUrl =
    resolveAssetUrl(explanation?.overlay_image_url || explanation?.gradcam_heatmap_url) ||
    (screening.is_sample ? SAMPLE_GRADCAM_IMAGE : null);
  const hasGradcam = Boolean(gradcamImgUrl);
  const activeSingleUrl = viewMode === "gradcam" && gradcamImgUrl ? gradcamImgUrl : originalImgUrl;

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
                {isGradable ? "Acceptable" : "Recapture"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-gutter-md pb-gutter-sm border-b border-light-outline-variant">
              <span className="font-body text-body-md text-light-on-surface-variant">Model Confidence</span>
              <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                {screening.calibrated_confidence != null
                  ? `${(screening.calibrated_confidence * 100).toFixed(1)}%`
                  : "N/A"}
              </span>
            </div>

            <div className="flex items-center justify-between gap-gutter-md">
              <span className="font-body text-body-md text-light-on-surface-variant">Prediction Uncertainty</span>
              <span className="font-mono text-mono-md text-light-on-surface tabular-nums">
                {formatUncertaintyLabel(screening.uncertainty_score)}
              </span>
            </div>
          </article>

          {/* Referral Recommendation */}
          <article
            className={`rounded-2xl p-gutter-lg flex flex-col gap-gutter-xs ${
              isReferral
                ? "bg-light-tertiary-container text-light-on-tertiary-container"
                : "bg-light-grade-0-container text-light-on-grade-0-container"
            }`}
          >
            <div className="flex items-center gap-gutter-sm">
              <span className="material-symbols-outlined text-title-lg" aria-hidden="true">
                clinical_notes
              </span>
              <h3 className="font-headline text-title-lg">
                {isReferral ? "Ophthalmology Referral Recommended" : "Routine Monitoring Recommended"}
              </h3>
            </div>
            <p className="font-body text-body-md text-pretty">
              {screening.action_required ||
                (isReferral
                  ? "Refer patient for dilated fundus examination and clinical management."
                  : "Continue routine annual retinal screening follow-up.")}
            </p>
          </article>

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
    </main>
  );
}
