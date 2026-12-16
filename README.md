# EYERIS — Explainable AI Ophthalmic Screening & Decision-Support Prototype

EYERIS is a modular, research-oriented diabetic retinopathy (DR) screening and decision-support prototype combining retinal image quality assessment (IQA), 5-class DR grading, Grad-CAM visual attribution, FastAPI persistence, and a React/Vite clinical dashboard.

> **Disclaimer:** Research screening-support prototype only. Not clinically validated, not a diagnostic medical device, and not a replacement for an ophthalmologist.

---

## Architecture & Modules

- **`frontend/`:** React 18 + Vite 5 + React Router 6 UI (`Dashboard`, `NewScreening`, `ScreeningDetails`, `ScreeningHistory`, `Reports`) with Vitest component tests.
- **`backend/`:** FastAPI REST API (`/api/v1/screenings`, `/api/v1/health`, `/storage` static asset mount), Pydantic v2 schemas, SQLAlchemy persistence (`ScreeningRecord`), report and explanation services.
- **`integration/`:** Pipeline orchestrator (`orchestrate_screening`), fail-closed quality/classification/segmentation/Grad-CAM routing, and clinician-governed referral decision engine (`evaluate_screening_decision`).
- **`ai_models/`:**
  - **DR Classification (Production-Integrated):** EfficientNet-B0 (`artifacts/model_weights/best_model.pth`), 5 classes (Grades 0–4), `224x224` RGB ImageNet-normalized input, raw softmax confidence (explicitly labeled uncalibrated unless a fitted temperature-scaling artifact is present).
  - **Explainability (Production-Integrated):** Grad-CAM over the exact classification input tensor (`preprocess_fundus_with_metadata`), producing attention heatmaps and overlays (attribution only, not lesion segmentation).
  - **Lesion Segmentation (Optional / Fail-Closed):** U-Net (`MA`, `HE`, `EX`, `SE`). Returns `UNAVAILABLE` whenever no compatible production checkpoint exists; never fabricates masks or uses random weights.
- **`computer_vision/` & `src/vision/`:** OpenCV heuristic IQA (`GRADABLE`, `REVIEW_REQUIRED`, `UNGRADABLE`) with fail-closed `UNAVAILABLE` (`IQA_ENGINE_UNAVAILABLE`) on engine failure.
- **`research/`:** Isolated research pipelines for learned IQA (`MobileNetV3-Large` & `EfficientNet-B0` on DeepDRiD + zero-shot EyeQ external validation) and IDRiD Part A native-resolution U-Net segmentation.

---

## Local Setup & Execution

1. **Prerequisites:** Python 3.11+, Node.js LTS, optional PostgreSQL (`docker compose up -d db`) or SQLite for local dev/testing.
2. **Python Environment:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
   ```
3. **Start Backend API (`http://localhost:8000`):**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --reload
   ```
4. **Start Frontend UI (`http://localhost:5173`):**
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

---

## API Overview (`/api/v1`)

- `GET /api/v1/health` — Backend health check.
- `POST /api/v1/screenings` — Upload retinal fundus image (`JPEG`/`PNG`, max 15 MB), run orchestration pipeline, persist `ScreeningRecord`.
- `GET /api/v1/screenings` — List persisted screening records (`limit`, `offset`).
- `GET /api/v1/screenings/{case_id}` — Retrieve screening details, image URL, and triage decision.
- `PATCH /api/v1/screenings/{case_id}/review` — Clinician-governed review status and urgency update.
- `GET /api/v1/screenings/{case_id}/report` — Structured screening summary report + Markdown manifest.
- `GET /api/v1/screenings/{case_id}/explanation` — Grad-CAM heatmap/overlay URLs, calibration status, and segmentation availability.

---

## Testing

- **Python Regression & Research Suite:**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Frontend Vitest Suite & Production Build:**
  ```powershell
  cd frontend
  npm test
  npm run build
  ```

---

## Known Limitations

- **Not Clinically Validated:** APTOS, DeepDRiD, EyeQ, and IDRiD evaluations are retrospective research benchmarks, not prospective clinical trials.
- **Segmentation Production Status:** Production segmentation remains `UNAVAILABLE` until a full-image sliding-window `base_channels=32` checkpoint completes held-out validation and integration approval.
- **IQA Calibration Drift:** External zero-shot EyeQ validation demonstrated calibration drift relative to DeepDRiD; `REVIEW_REQUIRED` cases require human review.
