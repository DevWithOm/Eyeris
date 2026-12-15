import React, { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { resolveAssetUrl, submitScreening } from "../services/api";
import {
  GRADE_META,
  SAMPLE_FUNDUS_IMAGE,
  SAMPLE_GRADCAM_IMAGE,
  formatUncertaintyLabel,
} from "../utils/screeningHelpers";

const MAX_UPLOAD_MB = 15;
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/jpg"];

const WORKFLOW_STEPS = [
  { num: 1, label: "Patient Info" },
  { num: 2, label: "Upload Image" },
  { num: 3, label: "Quality Check" },
  { num: 4, label: "AI Screening" },
];

export default function NewScreening() {
  const fileInputRef = useRef(null);

  const [step, setStep] = useState(1);
  const [patientId, setPatientId] = useState("PT-2026-0904");
  const [patientAge, setPatientAge] = useState("54");
  const [eyeLaterality, setEyeLaterality] = useState("OS");
  const [diabetesDuration, setDiabetesDuration] = useState("8 years");

  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(SAMPLE_FUNDUS_IMAGE);
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);

  const [screeningResult, setScreeningResult] = useState(null);
  const [previewRecapture, setPreviewRecapture] = useState(false);
  const [step4View, setStep4View] = useState("cam");

  function handleFileSelection(file) {
    setErrorMessage(null);
    if (!file) return;

    if (!ACCEPTED_TYPES.includes(file.type)) {
      setErrorMessage("Invalid file format. Please upload a JPEG or PNG retinal fundus photograph.");
      return;
    }

    const fileSizeMB = file.size / (1024 * 1024);
    if (fileSizeMB > MAX_UPLOAD_MB) {
      setErrorMessage(
        `File size (${fileSizeMB.toFixed(1)} MB) exceeds maximum allowed limit of ${MAX_UPLOAD_MB} MB.`
      );
      return;
    }

    setSelectedFile(file);
    setScreeningResult(null);
    const reader = new FileReader();
    reader.onload = (ev) => {
      if (ev.target?.result) {
        setPreviewUrl(ev.target.result);
      }
    };
    reader.readAsDataURL(file);
  }

  function handleDrop(e) {
    e.preventDefault();
    e.stopPropagation();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelection(e.dataTransfer.files[0]);
    }
  }

  async function handleAssessQuality() {
    setErrorMessage(null);
    if (!selectedFile) {
      setErrorMessage("Please select a JPEG or PNG fundus photograph before running quality assessment.");
      return;
    }

    setIsSubmitting(true);
    try {
      const response = await submitScreening(selectedFile);
      setScreeningResult(response);
      setPreviewRecapture(false);
      setStep(3);
    } catch (err) {
      setErrorMessage(err.message || "Failed to process retinal screening. Ensure backend is running.");
    } finally {
      setIsSubmitting(false);
    }
  }

  function handleResetWorkflow() {
    setSelectedFile(null);
    setPreviewUrl(SAMPLE_FUNDUS_IMAGE);
    setScreeningResult(null);
    setErrorMessage(null);
    setPreviewRecapture(false);
    setStep4View("cam");
    setStep(1);
  }

  const quality = screeningResult?.quality;
  const classification = screeningResult?.classification;
  const explainability = screeningResult?.explainability;
  const decision = screeningResult?.clinical_decision;

  const isGradable = previewRecapture
    ? false
    : quality
      ? Boolean(quality.is_gradable)
      : true;

  const predictedGrade = classification?.predicted_grade ?? 2;
  const gradeInfo = GRADE_META[predictedGrade] || GRADE_META[2];

  const overlayAssetUrl = resolveAssetUrl(
    explainability?.overlay_image_path || explainability?.gradcam_heatmap_path
  );
  const step4ImageSrc =
    step4View === "orig"
      ? previewUrl
      : overlayAssetUrl || (screeningResult ? previewUrl : SAMPLE_GRADCAM_IMAGE);

  const displayFilename = selectedFile?.name || "fundus_os_pt0904.jpg";

  return (
    <main className="flex-1 w-full max-w-5xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl flex flex-col gap-gutter-xl">
      {/* Page Header */}
      <div className="flex flex-col gap-gutter-xs">
        <h1 className="font-headline text-headline-lg text-light-on-surface">New Retinal Screening</h1>
        <p className="font-body text-body-lg text-light-on-surface-variant">
          Follow the four-step workflow to enter patient details, upload a fundus image, verify quality, and review AI
          screening results.
        </p>
      </div>

      {/* Stepper Navigation */}
      <nav
        aria-label="Screening workflow steps"
        className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-md shadow-sm"
      >
        <ol className="grid grid-cols-2 lg:grid-cols-4 gap-gutter-sm">
          {WORKFLOW_STEPS.map((item) => {
            const isCurrent = step === item.num;
            return (
              <li key={item.num}>
                <button
                  type="button"
                  onClick={() => setStep(item.num)}
                  className={`w-full flex items-center gap-gutter-sm rounded-xl px-3 sm:px-4 py-3 text-left transition-colors duration-state-change ease-state-change ${
                    isCurrent
                      ? "bg-light-primary-container text-light-on-primary-container"
                      : "text-light-on-surface-variant hover:bg-light-surface-container-low"
                  }`}
                >
                  <span
                    className={`w-7 h-7 rounded-full font-mono text-mono-sm flex items-center justify-center shrink-0 tabular-nums ${
                      isCurrent
                        ? "bg-light-primary text-light-on-primary"
                        : "bg-light-surface-container-high text-light-on-surface"
                    }`}
                  >
                    {item.num}
                  </span>
                  <span className="font-body text-label-md">{item.label}</span>
                </button>
              </li>
            );
          })}
        </ol>
      </nav>

      {/* STEP 1: Patient Information */}
      {step === 1 && (
        <section className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col gap-gutter-lg">
          <div className="flex flex-col gap-gutter-xs">
            <span className="font-body text-label-md text-light-primary">STEP 1 — PATIENT INFORMATION</span>
            <h2 className="font-headline text-headline-md text-light-on-surface">Enter patient details</h2>
            <p className="font-body text-body-md text-light-on-surface-variant">
              Provide the patient identifier and relevant clinical metadata required for the screening record.
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-gutter-lg">
            <label className="flex flex-col gap-2">
              <span className="font-body text-label-md text-light-on-surface">Patient ID</span>
              <input
                type="text"
                value={patientId}
                onChange={(e) => setPatientId(e.target.value)}
                placeholder="e.g. PT-2026-0904"
                className="w-full rounded-md border border-light-outline-variant bg-pure-white px-4 py-3 font-mono text-mono-md text-light-on-surface placeholder:text-light-on-surface-variant focus:border-light-primary focus:ring-2 focus:ring-light-primary-container focus:outline-none"
              />
            </label>

            <label className="flex flex-col gap-2">
              <span className="font-body text-label-md text-light-on-surface">Age (years)</span>
              <input
                type="number"
                min="1"
                max="120"
                value={patientAge}
                onChange={(e) => setPatientAge(e.target.value)}
                placeholder="e.g. 54"
                className="w-full rounded-md border border-light-outline-variant bg-pure-white px-4 py-3 font-body text-body-md text-light-on-surface placeholder:text-light-on-surface-variant focus:border-light-primary focus:ring-2 focus:ring-light-primary-container focus:outline-none tabular-nums"
              />
            </label>

            <label className="flex flex-col gap-2">
              <span className="font-body text-label-md text-light-on-surface">Eye Laterality</span>
              <select
                value={eyeLaterality}
                onChange={(e) => setEyeLaterality(e.target.value)}
                className="w-full rounded-md border border-light-outline-variant bg-pure-white px-4 py-3 font-body text-body-md text-light-on-surface focus:border-light-primary focus:ring-2 focus:ring-light-primary-container focus:outline-none"
              >
                <option value="OS">Left Eye (OS)</option>
                <option value="OD">Right Eye (OD)</option>
              </select>
            </label>

            <label className="flex flex-col gap-2">
              <span className="font-body text-label-md text-light-on-surface">Diabetes Duration (optional)</span>
              <input
                type="text"
                value={diabetesDuration}
                onChange={(e) => setDiabetesDuration(e.target.value)}
                placeholder="e.g. 8 years"
                className="w-full rounded-md border border-light-outline-variant bg-pure-white px-4 py-3 font-body text-body-md text-light-on-surface placeholder:text-light-on-surface-variant focus:border-light-primary focus:ring-2 focus:ring-light-primary-container focus:outline-none"
              />
            </label>
          </div>

          <div className="flex items-center justify-end pt-gutter-md border-t border-light-outline-variant">
            <button
              type="button"
              onClick={() => setStep(2)}
              className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
            >
              <span>Continue to Image Upload</span>
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                arrow_forward
              </span>
            </button>
          </div>
        </section>
      )}

      {/* STEP 2: Upload Retinal Image */}
      {step === 2 && (
        <section className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col gap-gutter-lg">
          <div className="flex flex-col gap-gutter-xs">
            <span className="font-body text-label-md text-light-primary">STEP 2 — UPLOAD RETINAL IMAGE</span>
            <h2 className="font-headline text-headline-md text-light-on-surface">Upload fundus photograph</h2>
            <p className="font-body text-body-md text-light-on-surface-variant">
              Supports JPEG and PNG retinal fundus images. Ensure the macula and optic disc are centered.
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-stretch">
            <label
              htmlFor="fundus-file-input"
              onDragOver={(e) => {
                e.preventDefault();
                e.stopPropagation();
              }}
              onDrop={handleDrop}
              className="lg:col-span-7 rounded-2xl border-2 border-dashed border-light-outline-variant bg-light-surface-container-low hover:border-light-primary p-gutter-xl flex flex-col items-center justify-center text-center gap-gutter-md cursor-pointer transition-colors duration-state-change ease-state-change"
            >
              <span
                className="w-14 h-14 rounded-full bg-light-primary-container text-light-primary flex items-center justify-center"
                aria-hidden="true"
              >
                <span className="material-symbols-outlined text-headline-md">cloud_upload</span>
              </span>
              <div className="flex flex-col gap-gutter-xs">
                <span className="font-body text-title-md text-light-on-surface">Drag and drop retinal image here</span>
                <span className="font-body text-body-md text-light-on-surface-variant">
                  or click to browse JPEG / PNG files from your workstation
                </span>
              </div>
              <span className="inline-flex items-center rounded-full bg-pure-white border border-light-outline-variant px-4 py-1.5 font-body text-label-md text-light-primary">
                Select File
              </span>
              <input
                ref={fileInputRef}
                id="fundus-file-input"
                type="file"
                accept="image/jpeg,image/png"
                className="sr-only"
                onChange={(e) => e.target.files && handleFileSelection(e.target.files[0])}
              />
            </label>

            <div className="lg:col-span-5 rounded-2xl border border-light-outline-variant bg-light-surface-container-low p-gutter-lg flex flex-col justify-between gap-gutter-md">
              <div className="aspect-square w-full rounded-xl overflow-hidden bg-light-inverse-surface border border-light-outline-variant">
                <img src={previewUrl} alt="Uploaded retinal fundus preview" className="w-full h-full object-cover" />
              </div>
              <div className="flex items-center justify-between gap-gutter-sm">
                <div className="flex flex-col min-w-0">
                  <span className="font-mono text-mono-sm text-light-on-surface truncate">{displayFilename}</span>
                  <span className="font-body text-label-md text-light-grade-0">
                    {selectedFile ? "Ready for quality assessment" : "Select a fundus image to begin"}
                  </span>
                </div>
                <label
                  htmlFor="fundus-file-input"
                  className="cursor-pointer rounded-full bg-pure-white border border-light-outline-variant px-4 py-1.5 font-body text-label-md text-light-primary hover:bg-light-primary-container transition-colors duration-state-change ease-state-change shrink-0"
                >
                  Replace
                </label>
              </div>
            </div>
          </div>

          {errorMessage && (
            <div
              role="alert"
              className="rounded-xl bg-light-error-container text-light-on-error-container p-gutter-md font-body text-body-md flex items-center gap-gutter-sm"
            >
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                error
              </span>
              <span>{errorMessage}</span>
            </div>
          )}

          <div className="flex items-center justify-between pt-gutter-md border-t border-light-outline-variant">
            <button
              type="button"
              onClick={() => setStep(1)}
              className="rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-6 py-3 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
            >
              Back
            </button>
            <button
              type="button"
              disabled={isSubmitting}
              onClick={handleAssessQuality}
              className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary disabled:opacity-60 transition-colors duration-state-change ease-state-change"
            >
              <span>{isSubmitting ? "Assessing Fundus Quality..." : "Assess Image Quality"}</span>
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                arrow_forward
              </span>
            </button>
          </div>
        </section>
      )}

      {/* STEP 3: Image Quality Assessment */}
      {step === 3 && (
        <section className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col gap-gutter-lg">
          <div className="flex flex-wrap items-start justify-between gap-gutter-md">
            <div className="flex flex-col gap-gutter-xs">
              <span className="font-body text-label-md text-light-primary">STEP 3 — IMAGE QUALITY ASSESSMENT</span>
              <h2 className="font-headline text-headline-md text-light-on-surface">Fundus quality verification</h2>
            </div>
            <button
              type="button"
              onClick={() => setPreviewRecapture((prev) => !prev)}
              className="font-body text-label-md text-light-on-surface-variant hover:text-light-primary underline-offset-4 hover:underline"
            >
              {previewRecapture ? "Preview acceptable state" : "Preview recapture state"}
            </button>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-center">
            <div className="lg:col-span-5 aspect-square rounded-2xl overflow-hidden bg-light-inverse-surface border border-light-outline-variant">
              <img src={previewUrl} alt="Retinal image under quality check" className="w-full h-full object-cover" />
            </div>

            <div className="lg:col-span-7 flex flex-col gap-gutter-md">
              {isGradable ? (
                <div className="rounded-2xl bg-light-grade-0-container text-light-on-grade-0-container p-gutter-lg flex flex-col gap-gutter-sm">
                  <div className="flex items-center gap-gutter-sm">
                    <span className="material-symbols-outlined text-headline-sm" aria-hidden="true">
                      verified
                    </span>
                    <h3 className="font-headline text-title-lg">Acceptable for AI Screening</h3>
                  </div>
                  <p className="font-body text-body-md">
                    Optic disc, macula, and primary retinal vessels are clearly visible with adequate illumination and
                    focus
                    {quality?.overall_quality_score != null
                      ? ` (Quality score: ${(quality.overall_quality_score * 100).toFixed(0)}%).`
                      : "."}
                  </p>
                </div>
              ) : (
                <div className="rounded-2xl bg-light-tertiary-container text-light-on-tertiary-container p-gutter-lg flex flex-col gap-gutter-sm">
                  <div className="flex items-center gap-gutter-sm">
                    <span className="material-symbols-outlined text-headline-sm" aria-hidden="true">
                      warning
                    </span>
                    <h3 className="font-headline text-title-lg">Recapture Recommended</h3>
                  </div>
                  <p className="font-body text-body-md">
                    Reason:{" "}
                    {!previewRecapture && quality?.rejection_reasons?.length
                      ? quality.rejection_reasons.join(", ")
                      : "Uneven illumination and peripheral motion blur detected. Please recapture with the macula centered before running DR grading."}
                  </p>
                </div>
              )}

              <div className="rounded-xl border border-light-outline-variant bg-light-surface-container-low p-gutter-md flex items-center justify-between gap-gutter-md">
                <span className="font-body text-body-md text-light-on-surface-variant">Uploaded file</span>
                <span className="font-mono text-mono-sm text-light-on-surface">{displayFilename}</span>
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between pt-gutter-md border-t border-light-outline-variant">
            <button
              type="button"
              onClick={() => setStep(2)}
              className="rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-6 py-3 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
            >
              Replace Image
            </button>
            <button
              type="button"
              onClick={() => setStep(4)}
              className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
            >
              <span>Run AI Screening Analysis</span>
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                arrow_forward
              </span>
            </button>
          </div>
        </section>
      )}

      {/* STEP 4: AI Screening Results Display */}
      {step === 4 && (
        <section className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-xl shadow-sm flex flex-col gap-gutter-lg">
          <div className="flex flex-wrap items-center justify-between gap-gutter-sm">
            <div className="flex flex-col gap-gutter-xs">
              <span className="font-body text-label-md text-light-primary">STEP 4 — AI SCREENING RESULTS</span>
              <h2 className="font-headline text-headline-md text-light-on-surface">Screening summary</h2>
            </div>
            {screeningResult?.case_id && (
              <span className="font-mono text-mono-md text-light-on-primary-container bg-light-primary-container px-3 py-1 rounded-full tabular-nums">
                {screeningResult.case_id}
              </span>
            )}
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-lg items-start">
            {/* Grad-CAM / Fundus Switcher */}
            <div className="lg:col-span-5 flex flex-col gap-gutter-sm">
              <div className="aspect-square rounded-2xl overflow-hidden bg-light-inverse-surface border border-light-outline-variant">
                <img
                  src={step4ImageSrc}
                  alt="Grad-CAM attention visualization over retinal fundus"
                  className="w-full h-full object-cover"
                />
              </div>
              <div className="flex items-center justify-center gap-gutter-xs bg-light-surface-container-low p-1 rounded-full border border-light-outline-variant">
                <button
                  type="button"
                  onClick={() => setStep4View("orig")}
                  className={`rounded-full px-4 py-1.5 font-body text-label-md ${
                    step4View === "orig"
                      ? "bg-pure-white text-light-primary shadow-sm"
                      : "text-light-on-surface-variant hover:text-light-on-surface"
                  }`}
                >
                  Original Fundus
                </button>
                <button
                  type="button"
                  onClick={() => setStep4View("cam")}
                  className={`rounded-full px-4 py-1.5 font-body text-label-md ${
                    step4View === "cam"
                      ? "bg-pure-white text-light-primary shadow-sm"
                      : "text-light-on-surface-variant hover:text-light-on-surface"
                  }`}
                >
                  Grad-CAM Overlay
                </button>
              </div>
            </div>

            {/* Results Summary */}
            <div className="lg:col-span-7 flex flex-col gap-gutter-md">
              {screeningResult && !classification ? (
                <div className="rounded-2xl bg-light-surface-container text-light-on-surface p-gutter-lg flex flex-col gap-gutter-xs">
                  <span className="font-body text-label-md">Predicted DR Classification</span>
                  <h3 className="font-headline text-headline-md">
                    {screeningResult.status === "rejected_quality"
                      ? "Ungraded — Recapture Recommended"
                      : "Pending Clinical Review"}
                  </h3>
                  <p className="font-body text-body-md text-light-on-surface-variant">
                    {decision?.rationale ||
                      "Automated classification could not be finalized; routed for qualified clinician evaluation."}
                  </p>
                </div>
              ) : (
                <div className={`rounded-2xl p-gutter-lg flex flex-col gap-gutter-xs ${gradeInfo.badgeClass}`}>
                  <span className="font-body text-label-md">Predicted DR Classification</span>
                  <h3 className="font-headline text-headline-md">
                    Grade {predictedGrade} — {classification?.grade_name || gradeInfo.fullTitle}
                  </h3>
                  <p className="font-body text-body-md">{gradeInfo.description}</p>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-gutter-md">
                <div className="rounded-xl border border-light-outline-variant bg-light-surface-container-low p-gutter-md flex flex-col gap-gutter-xs">
                  <span className="font-body text-label-md text-light-on-surface-variant">Model Confidence</span>
                  <span className="font-headline text-headline-sm text-light-on-surface tabular-nums">
                    {explainability?.calibrated_confidence != null
                      ? `${(explainability.calibrated_confidence * 100).toFixed(1)}%`
                      : screeningResult
                        ? "N/A"
                        : "91.4%"}
                  </span>
                </div>
                <div className="rounded-xl border border-light-outline-variant bg-light-surface-container-low p-gutter-md flex flex-col gap-gutter-xs">
                  <span className="font-body text-label-md text-light-on-surface-variant">Model Uncertainty</span>
                  <span className="font-headline text-headline-sm text-light-on-surface tabular-nums">
                    {explainability?.uncertainty_score != null
                      ? formatUncertaintyLabel(explainability.uncertainty_score)
                      : screeningResult
                        ? "N/A"
                        : "Low (0.08)"}
                  </span>
                </div>
              </div>

              <div
                className={`rounded-xl border border-light-outline-variant p-gutter-md flex items-start gap-gutter-sm ${
                  decision?.referral_recommended === false
                    ? "bg-light-grade-0-container text-light-on-grade-0-container"
                    : "bg-light-tertiary-container text-light-on-tertiary-container"
                }`}
              >
                <span className="material-symbols-outlined text-title-lg shrink-0 mt-0.5" aria-hidden="true">
                  clinical_notes
                </span>
                <div className="flex flex-col gap-gutter-xs">
                  <span className="font-body text-title-md">
                    {decision?.referral_recommended === false
                      ? "Routine Follow-Up Recommended"
                      : "Referral Recommended"}
                  </span>
                  <span className="font-body text-body-md">
                    {decision?.action_required ||
                      "Schedule a comprehensive dilated eye exam with an ophthalmologist within 4 weeks."}
                  </span>
                </div>
              </div>

              <p className="font-body text-body-md text-light-on-surface-variant">
                AI-generated screening support. Results require review and confirmation by a qualified clinician.
              </p>
            </div>
          </div>

          <div className="flex items-center justify-between pt-gutter-md border-t border-light-outline-variant">
            <button
              type="button"
              onClick={handleResetWorkflow}
              className="rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-6 py-3 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
            >
              Start Another Screening
            </button>
            <Link
              to={`/screening/${screeningResult?.case_id || "EYE-2026-0418"}`}
              className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
            >
              <span>Open Full Analysis Workspace</span>
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                arrow_forward
              </span>
            </Link>
          </div>
        </section>
      )}
    </main>
  );
}
