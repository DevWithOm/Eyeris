# EYERIS IQA — Task 2.4: External Dataset Feasibility & Generalization Audit Report

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Owner:** Part A — AI/ML & Computer Vision Engineering  
**Audit Scope:** Read-only external dataset feasibility, label compatibility analysis, and external validation experimental design for frozen Task 2.3.4 checkpoints (**EfficientNet-B0 primary**, **MobileNetV3-Large comparator**).

> **Strict Separation:** No external datasets were downloaded, no checkpoints were modified or retrained, and no frozen thresholds or production modules were changed.

---

## 1. Reference Baseline Summary (Internal DeepDRiD Benchmark)

Both learned IQA candidates were trained and threshold-tuned strictly within `data/external/deepdrid/` (`DeepDRiD-regular_fundus`, pinned commit `56d8af71319803150d0e7b90533e0918c7bf85ee`, **45° desktop CFP**, `2,000` images / `500` patients: Train `1,200`, Val `400`, Eval `400`, patient-disjoint verified). DeepDRiD defines binary gradability (`Overall quality`: `0 = UNGRADABLE`, `1 = GRADABLE`) alongside three clinical sub-factors (`clarity`, `artifact`, `field_definition`).

At Task 2.3.4 frozen validation-selected 3-state thresholds (`UNGRADABLE`, `REVIEW_REQUIRED`, `GRADABLE`), held-out DeepDRiD evaluation (`n=400`) achieved:
* **EfficientNet-B0 (`best_model.pt`, `T=1.1421`):** `AUROC = 0.8061`, `AUPRC(Grad) = 0.7430`. Under `safety_far15_hfrr10` (`t=(0.43, 0.71)`): `FAR = 0.1727`, `Strict FRR = 0.3889`, `Hard FRR = 0.1167`, `Review Rate = 0.2775`, `Coverage = 0.7225`, `Acc(Auto) = 0.7958`.
* **MobileNetV3-Large (`best_model.pt`, `T=1.3877`):** `AUROC = 0.7946`, `AUPRC(Grad) = 0.7202`. Under `safety_far15_hfrr10` (`t=(0.37, 0.67)`): `FAR = 0.1545`, `Strict FRR = 0.4667`, `Hard FRR = 0.1278`, `Review Rate = 0.2825`, `Coverage = 0.7175`, `Acc(Auto) = 0.8014`.

External validation is now required to measure whether these learned quality boundaries generalize across **unseen populations, ethnicities, clinic workflows, and camera hardware** (including handheld mobile cameras used in rural screening).

---

## 2. Candidate Dataset Investigation (Task 1)

See [`dataset_comparison.csv`](./dataset_comparison.csv) and [`access_and_license_notes.md`](./access_and_license_notes.md) for full tabular fields and legal/access documentation.

### 2.1 EyeQ (Eye-Quality Assessment Dataset)
* **Source & Scale:** Fu et al. (MICCAI 2019), `https://github.com/hzfu/EyeQ` annotations over raw **EyePACS / Kaggle DR** imagery. Stated total: **28,792** images (`Label_EyeQ_train.csv` = `12,543` stated [`Good: 8,347`, `Usable: 1,896`, `Reject: 2,320`, noting a 20-image README subtotal sum discrepancy of `12,563`]; `Label_EyeQ_test.csv` = `16,249` [`Good: 8,470`, `Usable: 4,559`, `Reject: 3,220`]).
* **Modality & Cameras:** Multi-center desktop color fundus photographs (45° FOV across diverse US EyePACS primary-care screening sites and camera models). Same fundamental optical modality as DeepDRiD regular fundus.
* **Annotations & Annotators:** Graded by expert ophthalmologic annotators with cross-evaluation/arbitration into three tiers (**`Good`**, **`Usable`**, **`Reject`**) based on blur, uneven illumination, low contrast, and artifacts.
* **Patient IDs & Splits:** Inherited EyePACS partition (`Label_EyeQ_train.csv` vs `Label_EyeQ_test.csv`). Patient IDs are encoded as filename prefixes (`<patient_id>_left/right`), enabling programmatic patient-disjointness checks and patient-clustered confidence intervals locally upon acquisition.
* **Comparability with DeepDRiD:** **`Reject` vs `{Good, Usable}`** conceptually mirrors DeepDRiD `UNGRADABLE` vs `GRADABLE`, **but is not verbatim equivalent** because `Usable` contains borderline minor-degradation scans (`28.06%` of `Label_EyeQ_test.csv`) that may straddle DeepDRiD's binary cutoff. Requires subgroup breakdown (`Good`, `Usable`, `Reject`) and expert borderline review.

### 2.2 mBRSET (Mobile Brazilian Retinal Dataset)
* **Source & Scale:** PhysioNet Credentialed Health Data (`labels_mbrset.csv`), **5,164** images from **1,291** diabetic patients (Itabuna Diabetes Campaign, Bahia, Brazil). Zero overlap with DeepDRiD or EyePACS.
* **Modality & Cameras:** Entirely acquired with the **Phelcom Eyer** portable smartphone-based handheld fundus camera (Samsung Galaxy S10 optics), capturing dual fields (macula + optic disc) per eye. Directly models rural mobile screening hardware relevant to EYERIS.
* **Annotations & Annotators:** Graded by medical specialists/ophthalmologists with explicit **`patient_id`**, demographics, ICDR DR stage, `final_artifacts`, and binary overall quality **`final_quality`**: **`Yes = 4,872 (94.3%)`**, **`No = 292 (5.7%)`**.
* **Patient IDs & Splits:** Explicit `patient_id` column (`1,291` patient clusters); no pre-defined IQA split (appropriate since 100% is held out for zero-shot external validation).
* **Comparability with DeepDRiD:** **`final_quality` (`Yes`/`No`)** directly defines whether image quality permits DR assessment, making it structurally aligned with binary gradability (`1`/`0`), **subject to two domain caveats**: (a) extreme class imbalance (`5.7%` ungradable vs `55.0%` in DeepDRiD evaluation) shifts precision/AUPRC and widens FAR uncertainty (`N0=292`); (b) `82.7%` (`4,272/5,164`) carry minor `final_artifacts` while rated `final_quality=Yes`, requiring clinical criteria review against DeepDRiD's stricter artifact penalty.

### 2.3 BRSET (Brazilian Multilabel Ophthalmological Dataset)
* **Source & Scale:** PhysioNet Credentialed Health Data (`labels.csv`), **16,266** images from **8,524** patients in São Paulo outpatient centers.
* **Modality & Cameras:** Stationary desktop fundus cameras (**Canon CR2**, **Nikon NF5050**).
* **Annotations & Patient IDs:** Includes explicit `patient_id`, DR severity, and **four binary quality sub-factors** (`focus` inadequate: `542 / 3.3%`; `illuminance`: `84 / 0.5%`; `image_field`: `1,401 / 8.6%`; `artifacts`: `57 / 0.3%`), graded by retinal specialist(s).
* **Comparability with DeepDRiD:** **Does NOT provide an explicit overall binary `gradable/ungradable` ground-truth column.** Treating any single framing defect (`image_field` inadequate `8.6%`) as automatically `UNGRADABLE` without clinical verification risks conflating suboptimal field centering with ungradable images. Requires derived composite labeling + expert adjudication before primary IQA evaluation.

### 2.4 DRIMDB (Diabetic Retinopathy Images Database)
* **Source & Scale:** Sevik et al. (2014), distributed via Kaggle (`CDLA-Permissive-1.0` listed on mirror) and ResearchGate/Academic Torrents (`DRIMDB.rar`, ~16 MB). Total: **216** images (**`Good`: 125**, **`Bad`: 69**, **`Outlier`: 22**).
* **Modality & Cameras:** Single desktop camera (**Canon CF-60UVi**).
* **Critical Limitations:** (1) Public distribution lacks patient ID metadata (cannot check repeated eyes/patients or compute patient-clustered CIs); (2) `Outlier` (`22` images) includes malformed/non-retinal captures (out-of-distribution inputs distinct from borderline fundus degradation); (3) small `N=216` single-center archive with unverified canonical institutional hosting/licensing. Usable only as a secondary small-scale OOD sanity check.

### 2.5 MSHF v2.0 (Multi-Source Heterogeneous Fundus Dataset)
* **Source & Scale:** Figshare v2 (`10.6084/m9.figshare.21507564.v2`) / Jin et al. (*Scientific Data* 2023). Quarantined locally at `data/external/mshf/MSHF_dataset_2.0.zip` (**not extracted**). Paper reports **1,302** images across **904** patients: **500** desktop CFP + **302** portable camera + **500** Ultra-Widefield (UWF).
* **Verified Hard Blockers (From Local Metadata Audit):**
  1. Missing internal `LICENSE`/`README` and `license=null` in Figshare API v2 metadata (paper states `CC BY 4.0`, raw archive unverified).
  2. Complete omission of **`patient_id`** columns/keys despite ~1.44 images per patient; `AI-use/train` vs `test` cannot be verified patient-disjoint.
  3. Workbook corruption & conflicts: `DR-ZJU` sheet (187 rows) hardcoded `0/0/0/0` vs `146/187 Overall=1` in 3-grader votes; 38 `Overall` + 279 dimension mismatches outside `DR-ZJU` with no adjudication documentation.
  4. **500 UWF images** fall outside EYERIS's regular 45° fundus modality. Remains **ON HOLD / BLOCKED**.

### 2.6 Additional Public Datasets Investigated
* **OIA-DDR (`nkicsl/DDR-dataset`):** **13,673** 45° desktop CFP images (Topcon, Nikon, Canon) from **9,598** patients across 147 Chinese hospitals (`CC BY-NC-SA 4.0`). Contains **`1,151` explicitly labeled ungradable images (class 5, 8.4%)** alongside DR grades `0–4`. Binary map `Class 5 -> 0, DR 0-4 -> 1` is clinically coherent ("gradable enough for ICDR DR grading"), **however**: (a) it shares regional/clinical screening characteristics with DeepDRiD (China multi-hospital screening), making it a weaker domain-shift test than EyeQ or mBRSET; (b) official `6,835 / 2,733 / 4,105` splits are image-level and per-image `patient_id` preservation across filenames needs verification before clustered CIs.
* **AIROGS (`Rotterdam EyePACS AIROGS`):** **113,893** CFPs (`CC BY-NC-ND`), **UNSUITABLE** for local binary IQA evaluation because the public Zenodo training set (~`101,442` images) contains **0% ungradable images** (all ungradable samples reside in the restricted/challenge test split).

---

## 3. Compatibility Classification Matrix (Task 2)

| Classification | Datasets | Specific Explanation & Leakage / Metadata Risks |
| :--- | :--- | :--- |
| **1. Directly Compatible (Zero-Shot Reference)** | *DeepDRiD (Internal)* | Exact native `Overall quality` (`0/1`) benchmark; already used. |
| **2. Compatible With Mandatory Subgroup Reporting & Expert Spot-Review** | **EyeQ** (`Reject` vs `Good+Usable`)<br>**mBRSET** (`final_quality` `No` vs `Yes`)<br>**OIA-DDR** (`Ungradable [5]` vs `DR [0-4]`) | Core clinical construct matches ("gradable for DR screening vs insufficient"), **but**: EyeQ `Usable` (`28%` of test) spans a subjective minor-degradation zone; mBRSET has extreme class imbalance (`5.7%` ungradable) + handheld camera domain shift + `final_artifacts` nuance; DDR lacks multi-factor IQA breakdown and shares Chinese desktop domain with DeepDRiD. |
| **3. Requires Composite Rule Derivation + Expert Clinical Adjudication** | **BRSET**<br>**DRIMDB** (`Good/Bad/Outlier`) | BRSET only provides 4 isolated binary sub-factors without an overall gradability verdict (`image_field` 8.6% mismatch risk). DRIMDB mixes OOD non-retinal `Outlier`s with poor fundus `Bad` frames and lacks `patient_id`. |
| **4. Blocked / Currently Unsuitable** | **MSHF v2.0** (corrupted sheets, missing patient IDs, missing archive license, 38% UWF)<br>**AIROGS Public** (`0` ungradable samples in public split) | MSHF governance and `DR-ZJU` sheet corruption remain unresolved from Task 2.2; AIROGS public data cannot measure FAR or specificity. |

### Duplicate & Leakage Risk Assessment Across External Candidates
* **Intra-Domain Duplicates:** Must run SHA-256 + central-ROI visual near-duplicate checks (`pHash` + `r >= 0.96, MAE <= 5.0`) on every ingested dataset before finalizing metrics.
* **Cross-Dataset Source Contamination:** Never evaluate an EyeQ-tested model against AIROGS or Kaggle-EyePACS weights (shared EyePACS origin). Since both EYERIS CNNs were trained **exclusively on DeepDRiD (Chinese cohorts)**, **EyeQ (US EyePACS)**, **mBRSET/BRSET (Brazil)**, and **DRIMDB (Turkey)** have zero upstream dataset overlap with our training set — though **patient IDs must still be parsed and checked**, and **OIA-DDR (147 Chinese hospitals)** warrants an explicit visual near-duplicate check against DeepDRiD just in case any source hospital overlapped!

---

## 4. Recommendation (Task 5)

### 1. Best First External Dataset: **EyeQ (`Label_EyeQ_test.csv`, `n = 16,249`)**
* **Why EyeQ First:**
  1. **Matches Input Modality First (Separates Domain/Region Shift from Camera-Hardware Shift):** Both DeepDRiD and EyeQ consist of desktop 45° color fundus photographs. Testing on EyeQ isolates **multi-center, multi-camera, US demographic generalization** before introducing extreme portable smartphone optics.
  2. **Statistical Power & Class Balance:** `Label_EyeQ_test.csv` includes **`3,220` Rejects (`19.8%`)**, **`4,559` Usable (`28.1%`)**, and **`8,470` Good (`52.1%`)** images — providing orders-of-magnitude tighter confidence intervals for `FAR` and `Specificity` than mBRSET (`292` ungradables) or DRIMDB (`69` Bad).
  3. **Patient-Cluster & Sub-Tier Evaluation:** EyePACS filenames expose patient IDs for clustered CIs, and 3-class labels enable reporting both merged binary metrics and accuracy separately across **`Good`**, **`Usable`**, and **`Reject`**.
* **Co-Priority Second Dataset (Required Rural/Mobile Stress Test):** **`mBRSET` (`n = 5,164`, `1,291` patients)** immediately after PhysioNet CITI verification completes, specifically to quantify performance under **handheld portable camera (`Phelcom Eyer`) domain shift** relevant to rural India screening.

### 2. Do EyeQ Labels Support Direct Binary Comparison?
* **Partially — with mandatory 3-tier stratification (`Good` / `Usable` / `Reject`), NOT single-number silent pooling.**
* Merging `{Good, Usable} -> GRADABLE (1)` and `{Reject} -> UNGRADABLE (0)` aligns with automated screening acceptability ("can DR be graded?"), **however** EyeQ's large `Usable` tier (`28.1%` in test) contains borderline blur/illumination images where DeepDRiD clinicians and EyeQ clinicians may disagree. Therefore, external evaluation **must report**:
  1. Primary binary evaluation (`{Good, Usable}=1` vs `Reject=0`), **and**
  2. Sensitivity check excluding borderline `Usable` frames (`Good=1` vs `Reject=0`), **and**
  3. Breakdown of how the model's `GRADABLE / REVIEW_REQUIRED / UNGRADABLE` outputs distribute inside `Good`, `Usable`, and `Reject` individually (ideally verifying that EyeQ `Usable` images disproportionately route into `REVIEW_REQUIRED`!).

### 3. Additional Annotations / Expert Review Required Before Generalizing Claims
1. **Borderline Calibration Audit (~100–200 stratified sample):** Ophthalmologist review of a stratified subsample of EyeQ `Usable` vs DeepDRiD `GRADABLE/UNGRADABLE` (and mBRSET `final_quality=Yes` with `final_artifacts=Yes`) to quantify inter-dataset annotation-standard drift vs genuine model error.
2. **CSV Count & EyePACS Patient-Overlap Audit:** Reconcile the 20-image README subtotal discrepancy in `Label_EyeQ_train.csv` and verify zero patient leakage if comparing train vs test.
3. **Subgroup Device Tags (mBRSET / BRSET / EyeQ):** Track camera/modality tags where provided (`Phelcom Eyer` in mBRSET; `Canon`/`Nikon` in BRSET).

### 4. Exact Unresolved Blockers Before Execution
* **EyeQ:** Requires user/team acquisition of ~88 GB raw EyePACS imagery under Kaggle Diabetic Retinopathy competition rules + verifying disk space under `data/external/eyeq/` (plus matching filenames against `hzfu/EyeQ` manifests).
* **mBRSET / BRSET:** Blocked on PhysioNet **CITI human-subjects training certificate + Credentialed Access DUA approval**.
* **MSHF v2.0:** Blocked on missing archive `LICENSE`/`README`, missing `patient_id` metadata, `DR-ZJU` sheet corruption (`187` rows), and `38` Overall label discrepancies.
* **Clinical Scope Warning:** Even strong zero-shot EyeQ + mBRSET results remain **research generalization benchmarks**, not clinical validation or Indian rural field certification — a prospective Indian clinic dataset (`Eyeris` target deployment cameras/illumination) remains a downstream requirement before clinical rollout.
