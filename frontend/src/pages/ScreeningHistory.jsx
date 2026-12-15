import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { listScreenings } from "../services/api";
import {
  EMPTY_STATE_IMAGE,
  SAMPLE_CASES,
  formatShortDate,
  getGradeBadge,
} from "../utils/screeningHelpers";

export default function ScreeningHistory() {
  const [screenings, setScreenings] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [previewSample, setPreviewSample] = useState(false);

  const [searchTerm, setSearchTerm] = useState("");
  const [dateFilter, setDateFilter] = useState("all");
  const [severityFilter, setSeverityFilter] = useState("all");
  const [referralFilter, setReferralFilter] = useState("all");

  useEffect(() => {
    async function loadHistory() {
      try {
        setLoading(true);
        setError(null);
        const data = await listScreenings(100, 0);
        setScreenings(Array.isArray(data) ? data : []);
      } catch (err) {
        setError(err.message || "Failed to load screening history.");
      } finally {
        setLoading(false);
      }
    }
    loadHistory();
  }, []);

  const activeRecords = previewSample && screenings.length === 0 ? SAMPLE_CASES : screenings;

  const filteredScreenings = activeRecords.filter((sc) => {
    const q = searchTerm.trim().toLowerCase();
    const searchable = [sc.case_id, sc.patient_label, sc.grade_name, sc.status]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    const matchesSearch = !q || searchable.includes(q);

    const isRecapture = sc.status === "rejected_quality" || sc.quality_gradable === false;
    const rowReferral = isRecapture ? "recapture" : sc.referable ? "recommended" : "routine";
    const rowSeverity = isRecapture || sc.predicted_grade == null ? "ungraded" : String(sc.predicted_grade);

    const matchesSeverity = severityFilter === "all" || rowSeverity === severityFilter;
    const matchesReferral = referralFilter === "all" || rowReferral === referralFilter;

    let matchesDate = true;
    if (dateFilter !== "all" && sc.created_at) {
      const days = dateFilter === "7d" ? 7 : 30;
      const cutoff = Date.now() - days * 24 * 60 * 60 * 1000;
      matchesDate = new Date(sc.created_at).getTime() >= cutoff;
    }

    return matchesSearch && matchesSeverity && matchesReferral && matchesDate;
  });

  return (
    <main className="flex-1 w-full max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl flex flex-col gap-gutter-xl">
      {/* Page Header */}
      <div className="flex flex-wrap items-center justify-between gap-gutter-md">
        <div className="flex flex-col gap-gutter-xs">
          <h1 className="font-headline text-headline-lg text-light-on-surface">Screening History</h1>
          <p className="font-body text-body-lg text-light-on-surface-variant">
            Review past retinal screenings, severity grades, and referral outcomes.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-gutter-md">
          {screenings.length === 0 && (
            <button
              type="button"
              onClick={() => setPreviewSample((prev) => !prev)}
              className="font-body text-label-md text-light-on-surface-variant hover:text-light-primary underline-offset-4 hover:underline"
            >
              {previewSample ? "Show live records" : "Preview sample records"}
            </button>
          )}
          <Link
            to="/screening/new"
            className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-6 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              add
            </span>
            <span>Start New Screening</span>
          </Link>
        </div>
      </div>

      {/* Search & Filters Bar */}
      <section
        aria-label="Filter screening history"
        className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-sm"
      >
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-gutter-md">
          <label className="flex flex-col gap-1.5">
            <span className="font-body text-label-md text-light-on-surface-variant">Search</span>
            <div className="relative flex items-center">
              <span
                className="material-symbols-outlined absolute left-4 text-light-on-surface-variant text-title-md pointer-events-none"
                aria-hidden="true"
              >
                search
              </span>
              <input
                type="search"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="Case ID or Patient ID..."
                className="w-full rounded-full border border-light-outline-variant bg-light-surface-container-low pl-11 pr-4 py-2.5 font-body text-body-md text-light-on-surface placeholder:text-light-on-surface-variant focus:border-light-primary focus:bg-pure-white focus:ring-2 focus:ring-light-primary-container focus-visible:ring-2 focus-visible:ring-light-primary focus:outline-none"
              />
            </div>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-body text-label-md text-light-on-surface-variant">Date Range</span>
            <select
              value={dateFilter}
              onChange={(e) => setDateFilter(e.target.value)}
              className="w-full rounded-full border border-light-outline-variant bg-light-surface-container-low px-4 py-2.5 font-body text-body-md text-light-on-surface focus:border-light-primary focus:bg-pure-white focus:ring-2 focus:ring-light-primary-container focus-visible:ring-2 focus-visible:ring-light-primary focus:outline-none"
            >
              <option value="all">All dates</option>
              <option value="7d">Last 7 days</option>
              <option value="30d">Last 30 days</option>
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-body text-label-md text-light-on-surface-variant">DR Severity</span>
            <select
              value={severityFilter}
              onChange={(e) => setSeverityFilter(e.target.value)}
              className="w-full rounded-full border border-light-outline-variant bg-light-surface-container-low px-4 py-2.5 font-body text-body-md text-light-on-surface focus:border-light-primary focus:bg-pure-white focus:ring-2 focus:ring-light-primary-container focus-visible:ring-2 focus-visible:ring-light-primary focus:outline-none"
            >
              <option value="all">All grades</option>
              <option value="0">Grade 0 · No DR</option>
              <option value="1">Grade 1 · Mild</option>
              <option value="2">Grade 2 · Moderate</option>
              <option value="3">Grade 3 · Severe</option>
              <option value="4">Grade 4 · Proliferative</option>
            </select>
          </label>

          <label className="flex flex-col gap-1.5">
            <span className="font-body text-label-md text-light-on-surface-variant">Referral Status</span>
            <select
              value={referralFilter}
              onChange={(e) => setReferralFilter(e.target.value)}
              className="w-full rounded-full border border-light-outline-variant bg-light-surface-container-low px-4 py-2.5 font-body text-body-md text-light-on-surface focus:border-light-primary focus:bg-pure-white focus:ring-2 focus:ring-light-primary-container focus-visible:ring-2 focus-visible:ring-light-primary focus:outline-none"
            >
              <option value="all">All statuses</option>
              <option value="recommended">Referral recommended</option>
              <option value="routine">Routine follow-up</option>
              <option value="recapture">Recapture required</option>
            </select>
          </label>
        </div>
      </section>

      {/* Case List */}
      {loading ? (
        <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl text-center font-body text-body-md text-light-on-surface-variant">
          Retrieving screening records from database...
        </div>
      ) : error ? (
        <div className="bg-light-error-container text-light-on-error-container rounded-2xl border border-light-outline-variant p-gutter-lg font-body text-body-md">
          <strong>Error Loading Records:</strong> {error}
        </div>
      ) : filteredScreenings.length === 0 ? (
        <div
          id="history-empty"
          className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl text-center flex flex-col items-center gap-gutter-md shadow-sm"
        >
          <div className="w-24 h-24 rounded-2xl overflow-hidden bg-light-primary-container border border-light-outline-variant">
            <img src={EMPTY_STATE_IMAGE} alt="No matching records" className="w-full h-full object-cover" />
          </div>
          <h2 className="font-headline text-headline-sm text-light-on-surface">
            {activeRecords.length === 0 ? "No screening records yet" : "No matching screening records"}
          </h2>
          <p className="font-body text-body-md text-light-on-surface-variant">
            {activeRecords.length === 0
              ? "Start a new screening to evaluate a retinal fundus photograph."
              : "Try clearing your search or adjusting the severity and referral filters."}
          </p>
          {activeRecords.length === 0 && (
            <Link
              to="/screening/new"
              className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-6 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
            >
              <span>Start New Screening</span>
            </Link>
          )}
        </div>
      ) : (
        <section aria-label="Screening records" className="flex flex-col gap-gutter-sm" id="history-list">
          {filteredScreenings.map((sc) => {
            const isRecapture = sc.status === "rejected_quality" || sc.quality_gradable === false;
            const gradePill = getGradeBadge(sc.predicted_grade, sc.grade_name, sc.status);
            const destination = isRecapture ? "/screening/new" : `/screening/${sc.case_id}`;

            return (
              <Link
                key={sc.case_id}
                to={destination}
                className="history-row bg-pure-white rounded-xl border border-light-outline-variant px-gutter-lg py-gutter-md shadow-sm hover:border-light-primary transition-colors duration-state-change ease-state-change grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-6 gap-gutter-md items-center"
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
                    {gradePill.label}
                  </span>
                </div>
                <div>
                  <span className={`font-body text-body-md ${isRecapture ? "text-light-grade-1" : "text-light-grade-0"}`}>
                    {isRecapture ? "Recapture required" : "Quality Acceptable"}
                  </span>
                </div>
                <div>
                  <span
                    className={`font-body text-label-md ${
                      isRecapture
                        ? "text-light-on-surface-variant"
                        : sc.referable
                          ? "text-light-tertiary"
                          : "text-light-on-surface-variant"
                    }`}
                  >
                    {isRecapture
                      ? "Retake fundus image"
                      : sc.referable
                        ? "Referral recommended"
                        : "Routine follow-up"}
                  </span>
                </div>
                <div className="flex items-center justify-end gap-1 text-light-primary font-body text-label-md">
                  <span>{isRecapture ? "Rescreen" : "View details"}</span>
                  <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                    chevron_right
                  </span>
                </div>
              </Link>
            );
          })}
        </section>
      )}
    </main>
  );
}
