import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { checkHealth, listScreenings } from "../services/api";
import {
  EMPTY_STATE_IMAGE,
  HERO_EYE_IMAGE,
  SAMPLE_CASES,
  formatShortDate,
  getGradeBadge,
} from "../utils/screeningHelpers";

export default function Dashboard() {
  const [screenings, setScreenings] = useState([]);
  const [backendHealthy, setBackendHealthy] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [previewSample, setPreviewSample] = useState(false);

  useEffect(() => {
    async function loadData() {
      try {
        setLoading(true);
        setError(null);
        const [data, health] = await Promise.all([
          listScreenings(50, 0),
          checkHealth().catch(() => null),
        ]);
        setScreenings(Array.isArray(data) ? data : []);
        setBackendHealthy(Boolean(health && (health.status === "ok" || health.status === "healthy")));
      } catch (err) {
        setError(err.message);
        setBackendHealthy(false);
      } finally {
        setLoading(false);
      }
    }
    loadData();
  }, []);

  const activeRecords = previewSample && screenings.length === 0 ? SAMPLE_CASES : screenings;
  const totalCount = activeRecords.length;
  const referableCount = activeRecords.filter((s) => Boolean(s.referable)).length;
  const recaptureCount = activeRecords.filter(
    (s) => s.status === "rejected_quality" || s.quality_gradable === false
  ).length;
  const recentCases = activeRecords.slice(0, 4);

  return (
    <main className="flex-1 w-full max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl flex flex-col gap-section">
      {/* Hero Section */}
      <section
        aria-labelledby="hero-heading"
        className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg sm:p-gutter-xl lg:p-section shadow-sm"
      >
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-xl items-center">
          <div className="lg:col-span-7 flex flex-col items-start gap-gutter-lg">
            <h1
              id="hero-heading"
              className="font-headline text-display-lg-mobile sm:text-display-lg text-light-on-surface text-balance"
            >
              Your vision. Our intelligence.
            </h1>
            <p className="font-body text-body-lg text-light-on-surface-variant max-w-prose text-pretty">
              AI-assisted retinal screening designed to support earlier detection and better clinical decisions.
            </p>
            <div className="pt-gutter-xs">
              <Link
                to="/screening/new"
                className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3.5 font-body text-label-lg shadow-sm hover:bg-light-secondary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change"
              >
                <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                  add
                </span>
                <span>Start New Screening</span>
              </Link>
            </div>
          </div>

          <div className="lg:col-span-5 flex justify-center">
            <div className="w-full max-w-sm aspect-square rounded-2xl overflow-hidden bg-light-primary-container border border-light-outline-variant">
              <img
                src={HERO_EYE_IMAGE}
                alt="3D anatomical eye and retinal neural-network illustration"
                className="w-full h-full object-cover"
              />
            </div>
          </div>
        </div>
      </section>

      {/* Screening Overview (3 Compact Meaningful Statistics) */}
      <section aria-labelledby="overview-heading" className="flex flex-col gap-gutter-md">
        <div className="flex items-center justify-between gap-gutter-md">
          <h2 id="overview-heading" className="font-headline text-headline-md text-light-on-surface">
            Screening overview
          </h2>
          <span className="font-body text-label-md text-light-on-surface-variant">
            {previewSample && screenings.length === 0 ? "Sample preview mode" : "Synced with screening backend"}
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-gutter-lg items-stretch">
          <article className="bg-pure-white rounded-xl border border-light-outline-variant p-gutter-lg shadow-sm flex items-center justify-between gap-gutter-md h-full">
            <div className="flex flex-col gap-gutter-xs">
              <span className="font-body text-label-md text-light-on-surface-variant">Total screenings</span>
              <p className="font-headline text-headline-lg text-light-on-surface tabular-nums">{totalCount}</p>
            </div>
            <span
              className="w-11 h-11 rounded-full bg-light-primary-container text-light-primary flex items-center justify-center shrink-0"
              aria-hidden="true"
            >
              <span className="material-symbols-outlined text-headline-sm">visibility</span>
            </span>
          </article>

          <article className="bg-pure-white rounded-xl border border-light-outline-variant p-gutter-lg shadow-sm flex items-center justify-between gap-gutter-md h-full">
            <div className="flex flex-col gap-gutter-xs">
              <span className="font-body text-label-md text-light-on-surface-variant">Referrals recommended</span>
              <p className="font-headline text-headline-lg text-light-on-surface tabular-nums">{referableCount}</p>
            </div>
            <span
              className="w-11 h-11 rounded-full bg-light-tertiary-container text-light-tertiary flex items-center justify-center shrink-0"
              aria-hidden="true"
            >
              <span className="material-symbols-outlined text-headline-sm">clinical_notes</span>
            </span>
          </article>

          <article className="bg-pure-white rounded-xl border border-light-outline-variant p-gutter-lg shadow-sm flex items-center justify-between gap-gutter-md h-full">
            <div className="flex flex-col gap-gutter-xs">
              <span className="font-body text-label-md text-light-on-surface-variant">Images requiring recapture</span>
              <p className="font-headline text-headline-lg text-light-on-surface tabular-nums">{recaptureCount}</p>
            </div>
            <span
              className="w-11 h-11 rounded-full bg-light-grade-1-container text-light-grade-1 flex items-center justify-center shrink-0"
              aria-hidden="true"
            >
              <span className="material-symbols-outlined text-headline-sm">photo_camera</span>
            </span>
          </article>
        </div>
      </section>

      {/* Quick Actions (2 Action Cards) */}
      <section aria-labelledby="actions-heading" className="flex flex-col gap-gutter-md">
        <h2 id="actions-heading" className="font-headline text-headline-md text-light-on-surface">
          Quick actions
        </h2>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-gutter-lg items-stretch">
          <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col justify-between gap-gutter-lg h-full">
            <div className="flex flex-col gap-gutter-md">
              <div className="flex items-center gap-gutter-md">
                <span
                  className="w-12 h-12 rounded-xl bg-light-primary-container text-light-primary flex items-center justify-center shrink-0"
                  aria-hidden="true"
                >
                  <span className="material-symbols-outlined text-headline-md">add_a_photo</span>
                </span>
                <h3 className="font-headline text-headline-sm text-light-on-surface">New Screening</h3>
              </div>
              <ul className="flex flex-col gap-gutter-sm font-body text-body-md text-light-on-surface-variant">
                <li className="flex items-center gap-gutter-sm">
                  <span className="material-symbols-outlined text-light-primary text-title-md" aria-hidden="true">
                    check_circle
                  </span>
                  <span>Upload retinal images</span>
                </li>
                <li className="flex items-center gap-gutter-sm">
                  <span className="material-symbols-outlined text-light-primary text-title-md" aria-hidden="true">
                    check_circle
                  </span>
                  <span>Assess image quality</span>
                </li>
                <li className="flex items-center gap-gutter-sm">
                  <span className="material-symbols-outlined text-light-primary text-title-md" aria-hidden="true">
                    check_circle
                  </span>
                  <span>Analyze diabetic retinopathy</span>
                </li>
              </ul>
            </div>
            <footer>
              <Link
                to="/screening/new"
                className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-6 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change"
              >
                <span>Start Screening</span>
                <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                  arrow_forward
                </span>
              </Link>
            </footer>
          </article>

          <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col justify-between gap-gutter-lg h-full">
            <div className="flex flex-col gap-gutter-md">
              <div className="flex items-center gap-gutter-md">
                <span
                  className="w-12 h-12 rounded-xl bg-light-surface-container-low text-light-primary flex items-center justify-center shrink-0"
                  aria-hidden="true"
                >
                  <span className="material-symbols-outlined text-headline-md">folder_open</span>
                </span>
                <h3 className="font-headline text-headline-sm text-light-on-surface">Screening History</h3>
              </div>
              <ul className="flex flex-col gap-gutter-sm font-body text-body-md text-light-on-surface-variant">
                <li className="flex items-center gap-gutter-sm">
                  <span className="material-symbols-outlined text-light-primary text-title-md" aria-hidden="true">
                    check_circle
                  </span>
                  <span>View previous cases</span>
                </li>
                <li className="flex items-center gap-gutter-sm">
                  <span className="material-symbols-outlined text-light-primary text-title-md" aria-hidden="true">
                    check_circle
                  </span>
                  <span>Review screening outcomes</span>
                </li>
                <li className="flex items-center gap-gutter-sm">
                  <span className="material-symbols-outlined text-light-primary text-title-md" aria-hidden="true">
                    check_circle
                  </span>
                  <span>Access available records</span>
                </li>
              </ul>
            </div>
            <footer>
              <Link
                to="/history"
                className="inline-flex items-center justify-center gap-2 rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-6 py-3 font-body text-label-lg hover:bg-light-primary-container focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change"
              >
                <span>Browse Records</span>
                <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                  arrow_forward
                </span>
              </Link>
            </footer>
          </article>
        </div>
      </section>

      {/* Recent Screenings */}
      <section aria-labelledby="recent-heading" className="flex flex-col gap-gutter-md">
        <div className="flex flex-wrap items-center justify-between gap-gutter-md">
          <h2 id="recent-heading" className="font-headline text-headline-md text-light-on-surface">
            Recent screenings
          </h2>
          <div className="flex items-center gap-gutter-md">
            {screenings.length === 0 && (
              <button
                type="button"
                onClick={() => setPreviewSample((prev) => !prev)}
                className="font-body text-label-md text-light-on-surface-variant hover:text-light-primary underline-offset-4 hover:underline"
              >
                {previewSample ? "Show empty state" : "Preview sample cases"}
              </button>
            )}
            <Link to="/history" className="font-body text-label-lg text-light-primary hover:underline">
              View all
            </Link>
          </div>
        </div>

        {loading ? (
          <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl text-center font-body text-body-md text-light-on-surface-variant">
            Loading recent screenings...
          </div>
        ) : error ? (
          <div className="bg-light-error-container text-light-on-error-container rounded-2xl border border-light-outline-variant p-gutter-lg font-body text-body-md">
            <strong>Backend Notice:</strong> {error}
          </div>
        ) : recentCases.length === 0 ? (
          <div
            id="recent-cases-empty"
            className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl sm:p-section text-center flex flex-col items-center gap-gutter-md shadow-sm"
          >
            <div className="w-28 h-28 rounded-2xl overflow-hidden bg-light-primary-container border border-light-outline-variant">
              <img src={EMPTY_STATE_IMAGE} alt="Minimal eye screening illustration" className="w-full h-full object-cover" />
            </div>
            <h3 className="font-headline text-headline-sm text-light-on-surface">No retinal screenings yet</h3>
            <p className="font-body text-body-md text-light-on-surface-variant max-w-md text-pretty">
              Upload a retinal fundus image to assess image quality and receive AI-assisted diabetic retinopathy
              screening support.
            </p>
            <Link
              to="/screening/new"
              className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-6 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change mt-gutter-xs"
            >
              <span>Start your first screening</span>
            </Link>
          </div>
        ) : (
          <div id="recent-cases-list" className="flex flex-col gap-gutter-sm">
            {recentCases.map((sc) => {
              const isRecapture = sc.status === "rejected_quality" || sc.quality_gradable === false;
              const gradePill = getGradeBadge(sc.predicted_grade, sc.grade_name, sc.status);
              const destination = isRecapture ? "/screening/new" : `/screening/${sc.case_id}`;
              const statusText = isRecapture ? "Recapture required" : "Completed";
              const referralText = isRecapture
                ? "Retake fundus image"
                : sc.referable
                  ? sc.urgency === "urgent"
                    ? "Urgent referral"
                    : "Referral recommended"
                  : "Routine follow-up";

              return (
                <Link
                  key={sc.case_id}
                  to={destination}
                  className="bg-pure-white rounded-xl border border-light-outline-variant px-gutter-lg py-gutter-md shadow-sm hover:border-light-primary focus-visible:outline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-light-primary transition-colors duration-state-change ease-state-change grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-gutter-md items-center"
                >
                  <div className="flex flex-col">
                    <span className="font-mono text-mono-md text-light-on-surface tabular-nums">{sc.case_id}</span>
                    <span className="font-body text-label-md text-light-on-surface-variant">
                      {sc.patient_label || `Quality ${sc.overall_quality_score != null ? `${(sc.overall_quality_score * 100).toFixed(0)}%` : "N/A"}`}
                    </span>
                  </div>
                  <div>
                    <span className="font-body text-body-md text-light-on-surface-variant tabular-nums">
                      {formatShortDate(sc.created_at)}
                    </span>
                  </div>
                  <div>
                    <span
                      className={`inline-flex items-center rounded-full px-3 py-1 font-body text-label-md ${gradePill.badgeClass}`}
                    >
                      <span>{gradePill.label}</span>
                    </span>
                  </div>
                  <div>
                    <span
                      className={`font-body text-body-md ${
                        isRecapture ? "text-light-grade-1" : "text-light-on-surface"
                      }`}
                    >
                      {statusText}
                    </span>
                  </div>
                  <div className="flex items-center justify-between lg:justify-end gap-gutter-sm">
                    <span
                      className={`font-body text-label-md ${
                        sc.referable ? "text-light-tertiary" : "text-light-on-surface-variant"
                      }`}
                    >
                      {referralText}
                    </span>
                    <span className="material-symbols-outlined text-light-on-surface-variant text-title-md" aria-hidden="true">
                      chevron_right
                    </span>
                  </div>
                </Link>
              );
            })}
          </div>
        )}
      </section>
    </main>
  );
}
