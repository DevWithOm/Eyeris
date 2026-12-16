# EyeQ External Dataset Pre-Acquisition Checklist

> **Gate Policy:** Do **NOT** run dataset downloads or extract raw EyePACS archives until every `[ ]` item in **Phase A** and **Phase B** is verified and signed off.

---

## Phase A — Metadata-Only Inspection (Zero Raw Images Downloaded)

- [ ] **A1. Inspect Official EyeQ Label Files (`hzfu/EyeQ`):**
  - Inspect `data/Label_EyeQ_train.csv`, `data/Label_EyeQ_test.csv`, and `LICENSE` / `README.md` directly from `https://github.com/hzfu/EyeQ`.
- [ ] **A2. Resolve Count & Schema Check:**
  - Verify exact row count of `Label_EyeQ_train.csv` (`12,543` expected after Table 1 `1,896 -> 1,876` errata) and `Label_EyeQ_test.csv` (`16,249` expected).
  - Verify exact column headers (`image`, `quality`, `DR_grade`) and unique `quality` values `{0, 1, 2}`.
- [ ] **A3. Verify Kaggle Archive Coverage (`train.zip` vs `test.zip`):**
  - Cross-check all `16,249` filenames in `Label_EyeQ_test.csv` against Kaggle `trainLabels.csv` (`35,126` IDs) vs Kaggle `test` filenames.
  - **Goal:** Confirm whether Kaggle `train.zip` (~35 GB) alone provides 100% of `Label_EyeQ_test.csv` images, or whether `test.zip` (~50–53 GB) is also required.
- [ ] **A4. Verify Patient-ID Parsing & Disjointness:**
  - Parse `<patient_id>` from `[patient_id]_[left|right]` across all rows of `Label_EyeQ_train.csv` and `Label_EyeQ_test.csv`.
  - Confirm `set(train_patient_ids).isdisjoint(set(test_patient_ids))` and verify expected images-per-patient count (`~2` images/patient or longitudinal exceptions).

---

## Phase B — Legal, Account & Storage Readiness

- [ ] **B1. User Kaggle Account & Competition Rules Acceptance:**
  - User personally signs into Kaggle and accepts the rules at `https://www.kaggle.com/competitions/diabetic-retinopathy-detection` (mandatory prior to Kaggle API/web download).
- [ ] **B2. Non-Commercial Research & Licensing Sign-Off:**
  - Confirm project alignment with **two separate licenses**:
    - `hzfu/EyeQ` labels/code: **CC BY-NC-SA 4.0** (Non-Commercial, ShareAlike).
    - Raw EyePACS images: **Kaggle Competition Rules / EyePACS Data Access Terms** (non-commercial research only; no public redistribution/re-hosting).
  - Confirm zero intention to redistribute EyePACS images or train commercial weights on Kaggle EyePACS data.
- [ ] **B3. Disk Space Check Before Raw Download:**
  - Current measured workspace free space: **`E:\` = `98.82 GB` free**, `C:\` = `50.82 GB` free.
  - If **only** `train.zip` (~35 GB) is needed: ~70 GB needed during extraction (fits on `E:\`; remove `.zip` parts after verifying SHA-256 to recover ~35 GB).
  - If **both** `train.zip` and `test.zip` (~88 GB combined) are needed: **insufficient free space on `E:\`** for simultaneous archive + extracted JPEGs (~176 GB) — require either freeing `>= 85 GB` on `E:\` / external drive, or selective zip extraction of EyeQ-listed filenames only.

---

## Phase C — Post-Acquisition Verification (Before Any Model Inference)

- [ ] **C1. Gitignore & Quarantine Check:**
  - Place files strictly under `data/external/eyeq/` and verify `git status --ignored` confirms zero tracked/staged retinal images or CSVs.
- [ ] **C2. Image–Label Pairing & Integrity Audit:**
  - Verify `16,249 / 16,249` (or record exact mismatch/missing count) files in `Label_EyeQ_test.csv` open cleanly via `PIL.Image.open(...).verify()` without truncation errors.
- [ ] **C3. Duplicate & Cross-Dataset Leakage Check:**
  - Run SHA-256 exact hash + central-ROI perceptual near-duplicate check (`pHash` + `r >= 0.96, MAE <= 5.0`) within EyeQ-test and **across `data/manifests/iqa/deepdrid_manifest.csv` (`2,000` images)** to confirm zero shared files with EYERIS training/validation/evaluation data.
- [ ] **C4. Freeze Confirmation Before Running Inference:**
  - Verify hashes of frozen Task 2.3.4 checkpoints remain unchanged:
    - `outputs/iqa_experiments/efficientnet_b0_224_b8/best_model.pt` (`T = 1.142054`, thresholds `(0.43, 0.71)` and `(0.43, 0.76)`).
    - `outputs/iqa_experiments/mobilenet_v3_large_224_b8/best_model.pt` (`T = 1.387711`, thresholds `(0.37, 0.67)` and `(0.37, 0.76)`).
  - Run evaluation strictly using **uncropped raw EyePACS frames** matching `crop_borders=False` (`build_eval_transforms`).
  - Report **`Good`**, **`Usable`**, and **`Reject`** separately first; report binary maps (`{Good, Usable} vs Reject` and `Good vs Reject`) explicitly as secondary evaluations.
