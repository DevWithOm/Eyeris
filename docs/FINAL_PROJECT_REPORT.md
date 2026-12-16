# EYERIS — Final Technical Project Report

**Project:** EYERIS (Explainable AI Ophthalmic Screening and Decision-Support System)
**Branch:** `eyeris-v2`
**Date:** 2026-12-16

---

## 1. Objectives & Problem Statement

Diabetic Retinopathy (DR) screening requires scalable, safe, and interpretable triage tools that never misrepresent uncalibrated scores, missing modules, or poor-quality fundus photographs as normal clinical findings. EYERIS integrates image quality assessment (IQA), 5-grade DR classification, Grad-CAM attribution, fail-closed lesion segmentation interfaces, FastAPI persistence, and a React clinical dashboard.

---

## 2. System Architecture

1. **Frontend (`frontend/`):** React 18 + Vite 5 SPA with `Dashboard`, `NewScreening`, `ScreeningDetails`, `ScreeningHistory`, and `Reports`.
2. **Backend (`backend/`):** FastAPI application with `/api/v1/screenings` CRUD + review endpoint (`PATCH /{case_id}/review`), `/storage` static asset mount, Pydantic v2 validation, and SQLAlchemy `ScreeningRecord` persistence.
3. **Orchestration (`integration/`):** Sequential fail-closed pipeline (`_run_quality_stage` -> `_run_classification_stage` -> `_run_segmentation_stage` -> `_run_explainability_stage` -> `evaluate_screening_decision`).

---

## 3. Research vs. Production-Integrated Functionality

| Component | Production Status | Research Status / Key Metrics |
| :--- | :--- | :--- |
| **DR Classification (EfficientNet-B0)** | **Integrated** (`artifacts/model_weights/best_model.pth`) | APTOS held-out test (`550` images): Accuracy `78.73%`, QWK `0.8620`, Referable DR Sensitivity `88.79%`, Specificity `94.50%`, Val Macro F1 `0.6528`. Raw softmax reported as uncalibrated when no fitted scaler exists. |
| **Image Quality Assessment (IQA)** | **Integrated** (OpenCV heuristic + fail-closed `UNAVAILABLE` / `IQA_ENGINE_UNAVAILABLE` after Task 4.1 removal of unsafe `0.90` PIL fallback) | DeepDRiD-trained `EfficientNet-B0` & `MobileNetV3-Large` evaluated zero-shot on `16,249` EyeQ images (`outputs/iqa_experiments/`); calibration drift and `REVIEW_REQUIRED` routing documented. |
| **Grad-CAM Explainability** | **Integrated** (uses exact classification tensor via `preprocess_fundus_with_metadata`, gated on non-mocked classification) | Visual attribution only; clearly distinguished from lesion segmentation. |
| **Lesion Segmentation (U-Net)** | **Fail-Closed `UNAVAILABLE`** (no compatible production checkpoint; random weights blocked) | IDRiD Part A (`81` images, `363` masks) restored & verified; `ResearchUNet` + native-resolution patch/sliding-window pipeline implemented; `research_unet_512` Epoch 12 checkpoint (`val_dice=0.3473`) preserved; `research_unet_256_run_001` dry-run verified (`DRY_RUN_READY`); training paused. |

---

## 4. Safety & Provenance Guarantees

- **No Synthetic Fallbacks:** `report_service.py` and `explanation_service.py` reconstruct strictly from persisted database values and existing files on disk.
- **IQA Fail-Closed Gate:** IQA engine failures return `status="UNAVAILABLE"`, `overall_quality_score=None`, `is_gradable=False`, and `IQA_ENGINE_UNAVAILABLE`, halting automated DR grading and routing to `manual_review`.
- **Clinician-Governed Decisions:** `PATCH /api/v1/screenings/{case_id}/review` allows clinicians to review and update status/urgency; the system never autonomously prescribes treatment.

---

## 5. Limitations & Future Work

- **Clinical Validation:** All model metrics are retrospective research evaluations; prospective multi-center clinical validation is required before clinical deployment.
- **Future Work:** Complete `research_unet_256_run_001` training, evaluate once on the held-out 27-image IDRiD test set, integrate learned EfficientNet-B0 IQA with domain recalibration, and support multi-user authentication/audit trails.
