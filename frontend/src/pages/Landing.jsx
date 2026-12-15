import React, { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { BrandLogo } from "../components/layout/Navbar";
import { Footer } from "../components/layout/AppLayout";
import { HERO_EYE_IMAGE, SAMPLE_GRADCAM_IMAGE } from "../utils/screeningHelpers";

const PIPELINE_STAGES = [
  {
    id: 0,
    tag: "STAGE 01",
    icon: "photo_camera",
    title: "Capture & Quality Verification",
    summary: "Verifies illumination, focus, and optic disc framing before any AI grading runs.",
    img: "/images/landing_3d_clinic_device.svg",
    alt: "Modern AI retinal fundus camera workstation",
    label: "Stage 01 · Capture & Quality Gate",
    desc: "Flags blurry or underexposed scans for immediate recapture.",
  },
  {
    id: 1,
    tag: "STAGE 02",
    icon: "layers",
    title: "Retinal Vascular & Lesion Analysis",
    summary: "Evaluates microaneurysms, hemorrhages, and exudates across the 0–4 DR scale.",
    img: "/images/landing_3d_retinal_layers.svg",
    alt: "3D cutaway of retinal tissue layers and micro-vessels",
    label: "Stage 02 · Retinal Layer Analysis",
    desc: "Detects vascular lesions across diabetic retinopathy grades 0–4.",
  },
  {
    id: 2,
    tag: "STAGE 03",
    icon: "clinical_notes",
    title: "Grad-CAM & Referral Guidance",
    summary: "Surfaces visual attention maps, model uncertainty, and clear clinician review notes.",
    img: SAMPLE_GRADCAM_IMAGE,
    alt: "Grad-CAM attention heatmap over retinal fundus",
    label: "Stage 03 · Grad-CAM & Referral",
    desc: "Highlights contributing regions alongside uncertainty and referral guidance.",
  },
];

export default function Landing() {
  const [activeStage, setActiveStage] = useState(0);
  const [scrollPct, setScrollPct] = useState(0.15);
  const [heroTransform, setHeroTransform] = useState("rotateY(0deg) rotateX(0deg)");
  const [pipelineTransform, setPipelineTransform] = useState("");
  const pipelineCardRef = useRef(null);

  useEffect(() => {
    function handleScroll() {
      const docH = document.documentElement.scrollHeight - window.innerHeight;
      const pct = docH > 0 ? Math.min(1, Math.max(0.08, window.scrollY / docH)) : 0.15;
      setScrollPct(pct);

      if (pipelineCardRef.current && window.innerWidth >= 1024) {
        const rect = pipelineCardRef.current.getBoundingClientRect();
        const centerOffset = (rect.top + rect.height / 2 - window.innerHeight / 2) / window.innerHeight;
        const rx = Math.max(-6, Math.min(6, centerOffset * 8));
        setPipelineTransform(`rotateX(${rx.toFixed(2)}deg) rotateY(-2deg)`);
      } else {
        setPipelineTransform("");
      }
    }

    window.addEventListener("scroll", handleScroll, { passive: true });
    return () => window.removeEventListener("scroll", handleScroll);
  }, []);

  function handleHeroMouseMove(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width - 0.5;
    const y = (e.clientY - rect.top) / rect.height - 0.5;
    setHeroTransform(`rotateY(${(x * 10).toFixed(2)}deg) rotateX(${(-y * 10).toFixed(2)}deg)`);
  }

  function handleHeroMouseLeave() {
    setHeroTransform("rotateY(0deg) rotateX(0deg)");
  }

  const stageData = PIPELINE_STAGES[activeStage];

  return (
    <div className="bg-light-surface text-light-on-surface font-body min-h-screen flex flex-col">
      {/* Scroll Progress Bar */}
      <div className="fixed top-0 left-0 right-0 z-40 h-1 bg-light-surface-container">
        <div
          id="scroll-progress"
          className="h-full bg-light-primary transition-transform duration-state-change ease-state-change origin-left"
          style={{ transform: `scaleX(${scrollPct.toFixed(3)})` }}
        />
      </div>

      {/* Top Site Navigation */}
      <header className="sticky top-0 z-30 bg-pure-white border-b border-light-outline-variant">
        <div className="max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin h-20 flex items-center justify-between gap-gutter-md">
          <BrandLogo to="/" />

          <nav aria-label="Landing navigation" className="hidden md:flex items-center gap-gutter-lg">
            <a
              href="#clinical-ai"
              className="font-body text-label-lg text-light-on-surface-variant hover:text-light-primary transition-colors duration-state-change ease-state-change"
            >
              Clinical AI
            </a>
            <a
              href="#workflow"
              className="font-body text-label-lg text-light-on-surface-variant hover:text-light-primary transition-colors duration-state-change ease-state-change"
            >
              Screening Flow
            </a>
            <a
              href="#trust"
              className="font-body text-label-lg text-light-on-surface-variant hover:text-light-primary transition-colors duration-state-change ease-state-change"
            >
              Safety
            </a>
          </nav>

          <div className="flex items-center gap-gutter-sm">
            <Link
              to="/dashboard"
              className="hidden sm:inline-flex items-center justify-center rounded-full bg-pure-white text-light-primary border border-light-outline-variant px-5 py-2.5 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
            >
              <span>Open Dashboard</span>
            </Link>
            <Link
              to="/screening/new"
              className="inline-flex items-center justify-center gap-1.5 rounded-full bg-light-primary text-light-on-primary px-5 py-2.5 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
            >
              <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                add
              </span>
              <span>Start Screening</span>
            </Link>
          </div>
        </div>
      </header>

      <main id="top" className="flex-1 w-full">
        {/* Section 1: 3D Interactive Hero */}
        <section className="max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl lg:py-section">
          <div className="bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg sm:p-gutter-xl lg:p-section shadow-sm">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-xl items-center">
              {/* Hero Copy */}
              <div className="lg:col-span-6 flex flex-col items-start gap-gutter-lg">
                <span className="inline-flex items-center gap-2 rounded-full bg-light-primary-container text-light-on-primary-container px-4 py-1.5 font-body text-label-md">
                  <span className="w-2 h-2 rounded-full bg-light-primary" aria-hidden="true" />
                  AI-Assisted Diabetic Retinopathy Screening
                </span>

                <h1 className="font-headline text-display-lg-mobile sm:text-display-lg text-light-on-surface text-balance">
                  Your vision. Our intelligence.
                </h1>

                <p className="font-body text-body-lg text-light-on-surface-variant max-w-prose text-pretty">
                  Screen retinal fundus images in seconds with built-in image quality verification, explainable Grad-CAM
                  heatmaps, and clear 0–4 severity grading.
                </p>

                <div className="flex flex-wrap items-center gap-gutter-md pt-gutter-xs">
                  <Link
                    to="/screening/new"
                    className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3.5 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
                  >
                    <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                      add
                    </span>
                    <span>Start New Screening</span>
                  </Link>
                  <a
                    href="#clinical-ai"
                    className="inline-flex items-center justify-center gap-2 rounded-full bg-light-surface-container-low text-light-on-surface border border-light-outline-variant px-6 py-3.5 font-body text-label-lg hover:bg-light-primary-container transition-colors duration-state-change ease-state-change"
                  >
                    <span>Explore 3D Pipeline</span>
                    <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                      arrow_downward
                    </span>
                  </a>
                </div>
              </div>

              {/* Interactive 3D Eye Stage */}
              <div className="lg:col-span-6 scene-3d flex justify-center">
                <div
                  id="hero-3d-stage"
                  onMouseMove={handleHeroMouseMove}
                  onMouseLeave={handleHeroMouseLeave}
                  style={{ transform: heroTransform }}
                  className="card-3d relative w-full max-w-md rounded-2xl bg-light-primary-container border border-light-outline-variant p-gutter-md shadow-md"
                >
                  <div className="aspect-square rounded-xl overflow-hidden bg-pure-white border border-light-outline-variant">
                    <img
                      src={HERO_EYE_IMAGE}
                      alt="Interactive 3D anatomical eye and retinal neural-network model"
                      className="w-full h-full object-cover"
                    />
                  </div>

                  {/* Floating 3D Diagnostic Chips */}
                  <div className="float-layer-front mt-gutter-md grid grid-cols-2 gap-gutter-sm">
                    <div className="rounded-xl bg-pure-white border border-light-outline-variant px-4 py-3 shadow-sm flex items-center gap-gutter-sm">
                      <span className="material-symbols-outlined text-light-primary text-title-lg" aria-hidden="true">
                        verified
                      </span>
                      <div className="flex flex-col">
                        <span className="font-body text-label-md text-light-on-surface">Quality Gate</span>
                        <span className="font-body text-body-md text-light-on-surface-variant">Macula check</span>
                      </div>
                    </div>
                    <div className="rounded-xl bg-pure-white border border-light-outline-variant px-4 py-3 shadow-sm flex items-center gap-gutter-sm">
                      <span className="material-symbols-outlined text-light-primary text-title-lg" aria-hidden="true">
                        layers
                      </span>
                      <div className="flex flex-col">
                        <span className="font-body text-label-md text-light-on-surface">Grad-CAM</span>
                        <span className="font-body text-body-md text-light-on-surface-variant">Visual attention</span>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 2: Scroll-Driven 3D Retinal Pipeline */}
        <section
          id="clinical-ai"
          className="max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl lg:py-section flex flex-col gap-gutter-xl"
        >
          <div id="workflow" className="flex flex-col gap-gutter-xs max-w-2xl">
            <span className="font-body text-label-md text-light-primary">INTERACTIVE 3D DIAGNOSTIC PIPELINE</span>
            <h2 className="font-headline text-headline-lg text-light-on-surface">
              From fundus capture to explainable referral
            </h2>
            <p className="font-body text-body-lg text-light-on-surface-variant">
              Select or scroll through each stage to inspect how EYERIS evaluates image quality, retinal layers, and
              clinical attention.
            </p>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-gutter-xl items-center">
            {/* Interactive Stage Selector */}
            <div className="lg:col-span-5 flex flex-col gap-gutter-md">
              {PIPELINE_STAGES.map((stage) => {
                const isActive = activeStage === stage.id;
                return (
                  <button
                    key={stage.id}
                    type="button"
                    onClick={() => setActiveStage(stage.id)}
                    className={`stage-btn text-left rounded-2xl bg-pure-white border p-gutter-lg shadow-sm transition-colors duration-state-change ease-state-change flex flex-col gap-gutter-xs ${
                      isActive ? "border-light-primary" : "border-light-outline-variant hover:border-light-primary"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-gutter-sm">
                      <span
                        className={`font-body text-label-md ${
                          isActive ? "text-light-primary" : "text-light-on-surface-variant"
                        }`}
                      >
                        {stage.tag}
                      </span>
                      <span
                        className={`material-symbols-outlined text-title-md ${
                          isActive ? "text-light-primary" : "text-light-on-surface-variant"
                        }`}
                        aria-hidden="true"
                      >
                        {stage.icon}
                      </span>
                    </div>
                    <h3 className="font-headline text-title-lg text-light-on-surface">{stage.title}</h3>
                    <p className="font-body text-body-md text-light-on-surface-variant">{stage.summary}</p>
                  </button>
                );
              })}
            </div>

            {/* 3D Depth Visual Frame */}
            <div className="lg:col-span-7 scene-3d">
              <div
                id="pipeline-3d-card"
                ref={pipelineCardRef}
                style={pipelineTransform ? { transform: pipelineTransform } : undefined}
                className="card-3d bg-pure-white rounded-2xl border border-light-outline-variant p-gutter-lg shadow-md flex flex-col gap-gutter-md"
              >
                <div className="aspect-[4/3] w-full rounded-xl overflow-hidden bg-light-surface-container-low border border-light-outline-variant">
                  <img
                    id="pipeline-stage-img"
                    src={stageData.img}
                    alt={stageData.alt}
                    className="w-full h-full object-cover"
                  />
                </div>
                <div className="float-layer-mid flex flex-wrap items-center justify-between gap-gutter-md bg-light-surface-container-low rounded-xl p-gutter-md border border-light-outline-variant">
                  <div className="flex flex-col">
                    <span id="pipeline-stage-label" className="font-body text-label-md text-light-primary">
                      {stageData.label}
                    </span>
                    <span id="pipeline-stage-desc" className="font-body text-body-md text-light-on-surface">
                      {stageData.desc}
                    </span>
                  </div>
                  <Link
                    to="/screening/new"
                    className="rounded-full bg-light-primary text-light-on-primary px-5 py-2 font-body text-label-md hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
                  >
                    Try Workflow
                  </Link>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 3: Clinical Trust & CTA */}
        <section id="trust" className="max-w-7xl mx-auto px-gutter-md sm:px-gutter-lg lg:px-page-margin py-gutter-xl lg:py-section">
          <div className="rounded-2xl bg-light-primary-container border border-light-outline-variant p-gutter-xl lg:p-section flex flex-col lg:flex-row items-start lg:items-center justify-between gap-gutter-xl">
            <div className="flex flex-col gap-gutter-sm max-w-2xl">
              <h2 className="font-headline text-headline-lg text-light-on-primary-container">
                Ready for clinical screening
              </h2>
              <p className="font-body text-body-lg text-light-on-primary-container">
                AI-generated screening support. Results require review and confirmation by a qualified clinician.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-gutter-md">
              <Link
                to="/dashboard"
                className="inline-flex items-center justify-center gap-2 rounded-full bg-light-primary text-light-on-primary px-7 py-3.5 font-body text-label-lg shadow-sm hover:bg-light-secondary transition-colors duration-state-change ease-state-change"
              >
                <span>Launch EYERIS Dashboard</span>
                <span className="material-symbols-outlined text-title-md" aria-hidden="true">
                  arrow_forward
                </span>
              </Link>
            </div>
          </div>
        </section>
      </main>

      <Footer />
    </div>
  );
}
