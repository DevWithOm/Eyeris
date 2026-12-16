# EYERIS IQA — Task 2.4.1: EyeQ Pre-Acquisition Verification Report

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Verification Mode:** Strictly read-only pre-acquisition audit (no dataset downloads, no credential prompts, no model/threshold edits).  
**Target Candidate Dataset:** EyeQ (Eye-Quality Assessment Dataset) for zero-shot external validation of frozen EfficientNet-B0 (`T=1.1421`) and MobileNetV3-Large (`T=1.3877`).

---

## Executive Verdict: **CONDITIONAL GO**

EyeQ (`Label_EyeQ_test.csv`, `n = 16,249`) remains the strongest first desktop-CFP external validation benchmark for EYERIS IQA, **subject to four mandatory pre-acquisition gates** being satisfied before downloading raw EyePACS archives:
1. User confirms Kaggle account eligibility and explicitly accepts the Kaggle *Diabetic Retinopathy Detection* competition/data-use rules under non-commercial research scope.
2. User/lead confirms local disk capacity before download (`98.82 GB` currently free on `E:` is sufficient **only** if `Label_EyeQ_test.csv` pairs solely inside Kaggle `train.zip` ~35 GB, OR if raw archives are cleaned/deleted after extraction; it is insufficient to hold both Kaggle `train.zip` + `test.zip` zipped + unzipped simultaneously ~176 GB).
3. Inspect the lightweight metadata CSVs (`Label_EyeQ_train.csv`, `Label_EyeQ_test.csv`) **first** (no raw images) to verify exact row counts (`12,543` / `16,249`), `100%` image pairing scope (`train.zip` vs `test.zip`), and patient-ID overlap across splits.
4. Preserve **`Good`**, **`Usable`**, and **`Reject`** as separate primary reporting strata, treating merged binary gradability (`{Good, Usable} -> 1`, `Reject -> 0`) strictly as secondary analysis backed by borderline expert spot-audit.

---

## 1. Official Repository, Schema & Count Discrepancy Verification

### Verified Facts & Sources
* **Authoritative Source:** Official GitHub repository `https://github.com/hzfu/EyeQ` accompanying Fu et al., *"Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces"* (MICCAI 2019; arXiv errata/manuscript).
* **Total Size & Splits:** Documented total of **28,792** fundus photographs split into two official label CSVs in `hzfu/EyeQ/data/`:
  * `Label_EyeQ_train.csv`: **12,543** images (`Good`: 8,347, `Usable`: 1,876*, `Reject`: 2,320).
  * `Label_EyeQ_test.csv`: **16,249** images (`Good`: 8,470, `Usable`: 4,559, `Reject`: 3,220).
* **Resolution of the `12,543` vs `12,563` Discrepancy:**
  * Secondary mirrors/early summaries report `8,347 + 1,896 + 2,320 = 12,563` while stating the training total as `12,543` (a 20-image mismatch).
  * Author errata tracked in the MICCAI/arXiv documentation note that **Table 1 contained a published typo listing training `Usable` as `1,896` instead of `1,876`** (making `8,347 + 1,876 + 2,320 = 12,543` exact, and `12,543 + 16,249 = 28,792` exact), alongside a testing table comma typo (`1,1362` corrected to `11,362` for total `DR-0`).
  * **Verification Requirement:** Because early mirrors carry inconsistent table figures, exact counts **must be measured programmatically** via `len(pd.read_csv(...))` on the actual downloaded `Label_EyeQ_train.csv` and `Label_EyeQ_test.csv` rather than relying on documentation tables.
* **CSV Schema (Verified from `hzfu/EyeQ` documentation):**
  * Columns: `image` (filename identifier inherited from EyePACS, e.g., `12543_left.jpeg`), `quality` (`0 = Good`, `1 = Usable`, `2 = Reject`), and `DR_grade` (`0–4` inherited EyePACS ICDR diabetic retinopathy grade).

### Unresolved Verification Items (Requires Direct CSV Inspection)
* Exact string formatting in `Label_EyeQ_test.csv` (`image` column suffix `.jpeg` vs `.jpg` or stem-only, presence of index column/headers) has not yet been inspected directly in local workspace because `hzfu/EyeQ` has not been cloned.

---

## 2. Image–Label Pairing Verification

### Verified Facts
* **Labels Alone Do Not Provide Images:** `hzfu/EyeQ` hosts **only CSV labels, preprocessing scripts (`EyeQ_preprocess/EyeQ_process_main.py`), and baseline MCF-Net code**. Zero raw retinal fundus images are hosted in `hzfu/EyeQ`.
* **Image Host & Archive Format:** Original fundus images originate from **EyePACS**, distributed publicly via the **Kaggle *Diabetic Retinopathy Detection*** competition (`https://www.kaggle.com/competitions/diabetic-retinopathy-detection`) as split archives (`train.zip.001..005` ≈ 35 GB containing `35,126` images; `test.zip.001..007` ≈ 50–53 GB containing `53,576` images; combined ≈ 82–88 GB).
* **Matching Rule:** Filenames follow EyePACS convention `[patient_id]_[left|right].jpeg`, paired by exact image ID/stem against `Label_EyeQ_*.csv`'s `image` column.

### Unresolved Blockers & Critical Questions
1. **Do all `16,249` `Label_EyeQ_test.csv` images reside inside Kaggle `train.zip` (35,126 images), or across Kaggle `test.zip` as well?**
   * Literature sources describe EyeQ's `28,792` images as a subset of EyePACS's `35,126`-image Kaggle training pool (`28,792 < 35,126`), whereas `hzfu/EyeQ` instructions refer broadly to Kaggle `train`/`test` EyePACS downloads.
   * **Impact:** This directly governs download bandwidth, Kaggle `test.zip` necessity, and local storage on drive `E:` (`98.82 GB` currently free). **Must be resolved by inspecting `Label_EyeQ_test.csv` IDs against Kaggle competition file manifest BEFORE downloading image archives.**
2. **Corrupted / Unreadable Images in Kaggle EyePACS:** Known EyePACS JPEG edge cases (truncated/zero-byte or corrupted files) must be logged cleanly as missing/unreadable pairing errors without silently dropping them.
3. **Preprocessing Parity Risk (`EyeQ_process_main.py` vs EYERIS):** `EyeQ_process_main.py` performs circular border detection and tight square cropping. However, EYERIS Task 2.3 models were trained with **`crop_borders = False`** so black bezel vignetting and peripheral clipping remain visible. Zero-shot external evaluation **must run on uncropped raw EyePACS images** resized cleanly (`224×224`, RGB, ImageNet normalization) rather than border-cropped `EyeQ_process_main.py` outputs.

---

## 3. Patient Independence Verification

### Verified Facts
* **Patient ID Extraction:** In raw EyePACS filenames (`<patient_id>_left.jpeg`, `<patient_id>_right.jpeg`), the numeric prefix before the `_left`/`_right` suffix identifies the EyePACS subject (`patient_id = Path(image_name).stem.rsplit('_', 1)[0]`).
* **Split Provenance:** `hzfu/EyeQ` documentation states `Label_EyeQ_train.csv` and `Label_EyeQ_test.csv` follow the EyePACS patient-level partition (keeping both eyes of the same patient in the same split).
* **Independence from EYERIS Development Data (`DeepDRiD`):**
  * EYERIS IQA checkpoints were developed exclusively on **DeepDRiD regular fundus** cohorts (`Nicheng`, `Shanghai`, `Nation`, and `Online-Challenge1&2-Evaluation` — Chinese diabetes screening studies; IDs `deepdrid_pt_1`..`deepdrid_pt_500`).
  * EyeQ is sourced from **US EyePACS** primary-care clinics. Patient string IDs are non-overlapping by institutional origin, **and** exact SHA-256 + central-ROI pHash cross-checks against [deepdrid_manifest.csv](file:///e:/Minor%20project%20redesign/Eyeris/data/manifests/iqa/deepdrid_manifest.csv) (`2,000` images) will be mandatory post-acquisition to prove zero shared images mathematically.

### Unresolved Questions (Requires Local Verification After CSV / Image Access)
* Whether `Label_EyeQ_train.csv` and `Label_EyeQ_test.csv` have **zero patient-ID overlap** across all `28,792` rows cannot be assumed until both CSVs are inspected locally.
* Whether any single EyePACS `patient_id` appears with repeated longitudinal visits beyond one `_left`/`_right` pair, or visual near-duplicates inside `Label_EyeQ_test.csv`, must be audited via patient-ID grouping + SHA-256/pHash before computing 2,000-resample patient-clustered 95% CIs.
* Zero-shot external protocol restricts testing exclusively to `Label_EyeQ_test.csv` (`n=16,249`) while never fitting weights/thresholds on `Label_EyeQ_train.csv` — eliminating cross-split training contamination even if any upstream overlap existed.

---

## 4. Licensing & Access Separation

| Component | Authoritative Owner / Host | License / Terms | Permitted Scope | Key Restriction / Risk |
| :--- | :--- | :--- | :--- | :--- |
| **EyeQ Annotations & Code** (`Label_EyeQ_*.csv`, `MCFNet`) | Huazhu Fu et al. (`github.com/hzfu/EyeQ`) | **CC BY-NC-SA 4.0** | Non-commercial research & ShareAlike attribution | No commercial use without prior permission; derivative works must retain NC-SA terms |
| **Raw EyePACS Fundus Images** | EyePACS / Kaggle *Diabetic Retinopathy Detection* | **Kaggle Competition Rules & EyePACS Data Access Terms** | Competition, academic research, educational study | **No public redistribution/re-hosting**; **not cleared for commercial clinical deployment** without separate EyePACS licensing |

### Legal & Institutional Uncertainty Requiring Review
1. **No Implicit Pass-Through License:** `hzfu/EyeQ`'s CC BY-NC-SA 4.0 license covers **only** Fu et al.'s labels and code — **not** the underlying Kaggle/EyePACS retinal images.
2. **Account & Rules Acceptance:** User must personally log into Kaggle and accept the *Diabetic Retinopathy Detection* competition terms before downloading. Automated agents must never accept terms or bypass authentication.
3. **Downstream Product Boundary:** Although Task 2.4 performs **zero-shot research evaluation only** (frozen weights trained on CC-BY-SA-4.0 DeepDRiD, never trained on EyeQ/EyePACS), if the EYERIS project later transitions toward commercial/institutional clinical deployment in India, institutional legal review should confirm strict separation between non-commercial EyePACS evaluation data and commercial clinical artifacts.

---

## 5. Clinical & Label Compatibility with DeepDRiD

### Mandatory Three-Tier Preservation
To prevent hiding threshold ambiguity, evaluation **must preserve EyeQ's three native labels separately as the primary result**:
* **`Good (0)`** (~`52.1%` of test = `8,470`): Clear disc, macula, vessels; zero significant blur/illumination/artifact defects.
* **`Usable (1)`** (~`28.1%` of test = `4,559`): Minor blur, uneven lighting, or minor artifacts, **but key diagnostic landmarks remain gradable**.
* **`Reject (2)`** (~`19.8%` of test = `3,220`): Severe degradation preventing clinical DR diagnosis.

Report the exact `3 × 3` routing table (`[Good, Usable, Reject]` × `[UNGRADABLE, REVIEW_REQUIRED, GRADABLE]`) showing what percentage of `Usable` images are sensibly captured by EYERIS's **`REVIEW_REQUIRED`** band (`0.43 <= p < 0.71` for EfficientNet-B0).

### Secondary Binary Mappings Only
1. **Clinical Gradability Binary Map (Secondary Analysis A):** `{Good, Usable} -> 1 (GRADABLE)` vs `{Reject} -> 0 (UNGRADABLE)`.
2. **Clear-Boundary Sensitivity Map (Secondary Analysis B):** `{Good} -> 1` vs `{Reject} -> 0` (excluding borderline `Usable`) to decouple model discrimination from inter-annotator borderline drift.

### Unresolved Label-Definition Differences vs DeepDRiD
* **No 1:1 Correspondence for `Usable`:** DeepDRiD uses a single binary `Overall quality` (`0/1`) alongside three 1–10/0–10 sub-scores (`clarity`, `artifact`, `field_definition`). EyeQ `Usable` (`28.1%` of test vs `15.0%` of train!) covers mild degradations that may be graded `0` or `1` inconsistently under DeepDRiD's Chinese clinician rubric.
* **Framing / Field Definition:** DeepDRiD explicitly scores `field_definition` (macula/disc centering). EyeQ annotators evaluate blur, uneven illumination, low contrast, and artifacts — framing mismatches on borderline off-center fields need expert spot-checking (~100–200 stratified frames).

---

## 6. Summary of Prerequisites Before Acquisition

Proceed to `eyeq_access_checklist.md` and satisfy ALL prerequisites before downloading raw images:
1. Pull/inspect **labels CSVs only** from `hzfu/EyeQ` first to resolve `12,543` vs `12,563`, check Kaggle `train.zip` vs `test.zip` coverage (`trainLabels.csv` cross-match), and verify train/test patient disjointness.
2. Verify Kaggle account acceptance of *Diabetic Retinopathy Detection* rules by the user.
3. Confirm sufficient local storage on `E:` (`98.82 GB` free today — adequate for `train.zip` ~35 GB + extracted subsets; **not enough** to keep both `train.zip` + `test.zip` ~88 GB and their extracted folders simultaneously).
4. Confirm non-commercial research governance boundary with team/advisors for EyeQ (`CC BY-NC-SA 4.0`) + EyePACS (Kaggle terms).
