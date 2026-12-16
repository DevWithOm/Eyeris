# EYERIS Task 4.1 — Unsafe PIL IQA Fallback Removal Report

**Date:** 2026-12-16
**Branch:** `eyeris-v2`
**Scope:** Removal of dimension-only PIL `0.90` quality fallback in `integration/model_orchestrator.py` and fail-closed downstream handling in `integration/decision_engine.py`.

---

## 1. Root Cause & Safety Fix

Previously, when `computer_vision.image_quality.assess_quality()` raised `ImportError`, `NotImplementedError`, or `AttributeError`, `_run_quality_stage()` in `integration/model_orchestrator.py` fell back to a PIL image-dimension check (`w >= 256 and h >= 256`), assigning `quality_score = 0.90`, `is_gradable = True`, and `status = "GRADABLE"` (`provenance.status = "FALLBACK_PIL"`). This allowed blank, severely blurred, or unassessable images to pass the quality gate whenever the CV engine failed.

### Changes Implemented
1. **[integration/model_orchestrator.py](file:///e:/Minor%20project%20redesign/Eyeris/integration/model_orchestrator.py):**
   - Removed the PIL dimension-only fallback and unused `from PIL import Image` import.
   - Updated `_run_quality_stage()` to catch `(ImportError, NotImplementedError, AttributeError)` and any unexpected `Exception` from `assess_quality()`, failing closed with:
     - `is_gradable = False`
     - `overall_quality_score = None`, `quality_score = None`
     - `blur_score = None`, `illumination_score = None`, `metrics = None`
     - `status = "UNAVAILABLE"`, `field_of_view_status = "UNAVAILABLE"`
     - `reason_codes = ["IQA_ENGINE_UNAVAILABLE"]`, `rejection_reasons = ["IQA_ENGINE_UNAVAILABLE"]`
     - `provenance = {"available": False, "status": "UNAVAILABLE", "engine": None, "quality_status": "UNAVAILABLE", "reason_codes": ["IQA_ENGINE_UNAVAILABLE"], "error": err_msg}`
   - Updated `orchestrate_screening()` to handle `status == "UNAVAILABLE"` and `overall_quality_score is None` safely (no `None < 0.6` `TypeError`), halting automated DR classification, segmentation, and explainability with `reason = "iqa_engine_unavailable"`.
2. **[integration/decision_engine.py](file:///e:/Minor%20project%20redesign/Eyeris/integration/decision_engine.py):**
   - Added explicit handling for `quality.get("status") == "UNAVAILABLE"` returning `referral_recommended=False`, `review_required=True`, `urgency="manual_review"`, and an `IQA_ENGINE_UNAVAILABLE` rationale — preserving the distinction between `UNGRADABLE` (recapture required), `REVIEW_REQUIRED`, and `UNAVAILABLE` (engine failure requiring manual review).
   - Guarded `overall_quality_score` against `None` before numeric threshold comparison.
3. **[tests/unit/test_iqa_fallback_removal.py](file:///e:/Minor%20project%20redesign/Eyeris/tests/unit/test_iqa_fallback_removal.py):**
   - Added 5 regression tests covering OpenCV IQA exceptions, missing IQA engine (`ImportError`), corrupt images, valid textured fundus images, and downstream `orchestrate_screening()` / `evaluate_screening_decision()` handling.

---

## 2. Contract & Compatibility Notes

- Existing nullable Pydantic schemas in `backend/app/schemas/prediction.py` (`QualityAssessmentResult.overall_quality_score: float | None`, `metrics: QualityMetrics | None`) and SQLAlchemy columns in `backend/app/db/models.py` already accept `None` without schema/migration changes.
- `orchestrate_screening()` still returns `"status": "rejected_quality"` when stopping at the quality gate so existing backend/API callers remain backward-compatible, while `quality["status"] == "UNAVAILABLE"` and `provenance["classification"]["reason"] == "iqa_engine_unavailable"` distinguish engine unavailability from image rejection.

---

## 3. Test Results

- **Targeted Regression Tests (`.\.venv\Scripts\python.exe -m pytest tests/unit/test_iqa_fallback_removal.py -v`):**
  - **`5 passed` in `3.84s`** (`0` failed, `0` skipped).
- **Full Python Regression Suite (`.\.venv\Scripts\python.exe -m pytest -q`):**
  - **`150 passed, 2 warnings` in `100.48s`** (`0` failed, `0` skipped).

---

## 4. Scope Verification

- DR classifier, segmentation research, IQA research models/checkpoints/datasets, database schemas, and frontend files remain untouched.
- No commits or pushes were performed.
