import React, { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { getReport } from "../services/api";
import { useParams } from "react-router-dom";

function handleDownloadMarkdown(report) {
  if (!report) return;
  const blob = new Blob([report.summary_markdown || ""], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `${report.case_id || "eyeris-report"}.md`;
  a.click();
  URL.revokeObjectURL(url);
}

export default function Reports() {
  const { caseId } = useParams();
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    async function loadReport() {
      try {
        setLoading(true);
        setError(null);
        const data = await getReport(caseId);
        setReport(data);
      } catch (err) {
        setError(err.message || `Failed to generate screening report for case ${caseId}`);
      } finally {
        setLoading(false);
      }
    }
    loadReport();
  }, [caseId]);

  if (loading) {
    return (
      <main className="flex-1 w-full max-w-5xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl">
        <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl text-center font-body text-body-md text-light-on-surface-variant">
          Compiling clinical report for case {caseId}...
        </div>
      </main>
    );
  }

  if (error || !report) {
    return (
      <main className="flex-1 w-full max-w-5xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl">
        <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl flex flex-col items-start gap-gutter-md shadow-sm">
          <h1 className="font-headline text-headline-md text-light-on-surface">Report Generation Error</h1>
          <p className="font-body text-body-md text-light-on-surface-variant">
            {error || "Unable to compile report."}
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

  const result = report.screening_result || {};
  const decision = result.clinical_decision || {};
  const quality = result.quality || {};
  const classification = result.classification || {};

  return (
    <main className="flex-1 w-full max-w-5xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl flex flex-col gap-gutter-lg">
      <div className="no-print flex flex-wrap items-center justify-between gap-gutter-md">
        <div className="flex flex-col gap-gutter-xs">
          <Link to={`/screening/${caseId}`} className="font-body text-label-md text-light-primary hover:underline">
            ← Back to Case Analysis
          </Link>
          <h1 className="font-headline text-headline-lg text-light-on-surface">Screening Summary Report</h1>
          <p className="font-body text-body-md text-light-on-surface-variant">
            Standardized clinical summary for patient record integration and referral handoff.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-gutter-sm">
          <button
            type="button"
            onClick={() => handleDownloadMarkdown(report)}
            className="inline-flex items-center justify-center gap-2 rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-5 py-3 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
          >
            <span>Download Markdown</span>
          </button>
          <button
            type="button"
            onClick={() => window.print()}
            className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-6 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
          >
            <span className="material-symbols-outlined text-title-md" aria-hidden="true">
              print
            </span>
            <span>Print / Export PDF</span>
          </button>
        </div>
      </div>

      <article className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col gap-gutter-lg">
        <header className="flex flex-wrap items-start justify-between gap-gutter-md pb-gutter-md border-b border-light-outline-variant">
          <div className="flex flex-col gap-gutter-xs">
            <h2 className="font-headline text-headline-md text-light-on-surface">EYERIS Screening Decision Support</h2>
            <p className="font-body text-body-md text-light-on-surface-variant">
              Automated Diabetic Retinopathy Triage System
            </p>
          </div>
          <div className="flex flex-col gap-1 font-body text-body-md text-light-on-surface-variant">
            <div>
              <strong className="text-light-on-surface">Report ID:</strong>{" "}
              <span className="font-mono text-mono-sm">{report.report_id}</span>
            </div>
            <div>
              <strong className="text-light-on-surface">Case ID:</strong>{" "}
              <span className="font-mono text-mono-sm">{report.case_id}</span>
            </div>
            <div>
              <strong className="text-light-on-surface">Generated:</strong>{" "}
              {new Date(report.generated_at).toLocaleString()}
            </div>
          </div>
        </header>

        <section className="flex flex-col gap-gutter-md">
          <h3 className="font-headline text-title-lg text-light-on-surface">1. Clinical Triage Summary</h3>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-gutter-md">
            <div className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-gutter-md flex flex-col gap-1">
              <span className="font-body text-label-md text-light-on-surface-variant">Referral Recommendation</span>
              <span
                className={`font-body text-title-md ${
                  decision.referral_recommended ? "text-light-tertiary" : "text-light-grade-0"
                }`}
              >
                {decision.referral_recommended
                  ? "REFERRAL TO OPHTHALMOLOGIST RECOMMENDED"
                  : decision.urgency === "manual_review" || decision.urgency === "recapture_required"
                  ? "MANUAL REVIEW / RECAPTURE REQUIRED"
                  : "ROUTINE ANNUAL RESCREENING"}
              </span>
            </div>
            <div className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-gutter-md flex flex-col gap-1">
              <span className="font-body text-label-md text-light-on-surface-variant">Urgency Timeframe</span>
              <span className="font-body text-title-md text-light-on-surface">
                {decision.urgency ? decision.urgency.replace("_", " ").toUpperCase() : "ROUTINE"}
              </span>
            </div>
            <div className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-gutter-md flex flex-col gap-1">
              <span className="font-body text-label-md text-light-on-surface-variant">DR Severity Grade</span>
              <span className="font-body text-body-md text-light-on-surface">
                {classification.grade_name ||
                  (classification.predicted_grade != null
                    ? `Grade ${classification.predicted_grade}`
                    : "Model Unavailable — Manual Review")}
              </span>
            </div>
            <div className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-gutter-md flex flex-col gap-1">
              <span className="font-body text-label-md text-light-on-surface-variant">Overall Quality Assessment</span>
              <span className="font-body text-body-md text-light-on-surface">
                {quality.overall_quality_score == null && !quality.is_gradable
                  ? "UNAVAILABLE"
                  : quality.is_gradable
                  ? "GRADABLE"
                  : "UNGRADABLE"}{" "}
                ({quality.overall_quality_score != null ? `${(quality.overall_quality_score * 100).toFixed(0)}%` : "N/A"})
              </span>
            </div>
          </div>
        </section>

        <section className="flex flex-col gap-gutter-sm">
          <h3 className="font-headline text-title-lg text-light-on-surface">2. Decision Rationale &amp; Next Steps</h3>
          <div className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-gutter-md flex flex-col gap-gutter-xs font-body text-body-md text-light-on-surface">
            <p>
              <strong>Rationale:</strong> {decision.rationale || "Automated rule evaluation completed."}
            </p>
            <p>
              <strong>Recommended Action:</strong> {decision.action_required || "Routine clinical follow-up."}
            </p>
          </div>
        </section>

        <section className="flex flex-col gap-gutter-sm">
          <h3 className="font-headline text-title-lg text-light-on-surface">3. Complete Screening Manifest</h3>
          <pre className="rounded-xl bg-light-surface-container-low border border-light-outline-variant p-gutter-md font-mono text-mono-sm text-light-on-surface whitespace-pre-wrap overflow-x-auto">
            {report.summary_markdown}
          </pre>
        </section>

        <footer className="pt-gutter-md border-t border-light-outline-variant flex flex-col gap-gutter-md">
          <div className="flex flex-wrap items-center justify-between gap-gutter-md font-body text-body-md text-light-on-surface">
            <span>
              <strong>Reviewing Clinician Signature:</strong> ___________________________
            </span>
            <span>
              <strong>Date:</strong> _______________
            </span>
          </div>
          <p className="font-body text-body-md text-light-on-surface-variant">
            AI-generated screening support. Results require review and confirmation by a qualified clinician prior to
            medical intervention.
          </p>
        </footer>
      </article>
    </main>
  );
}
