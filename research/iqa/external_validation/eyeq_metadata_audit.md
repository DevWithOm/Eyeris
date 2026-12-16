# EYERIS IQA — Task 2.4.2: EyeQ Metadata & Patient-Split Audit

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Audit Type:** Strictly metadata-only inspection of `https://github.com/hzfu/EyeQ` public annotation files (`Label_EyeQ_train.csv`, `Label_EyeQ_test.csv`, `README.md`, `EyeQ_process_main.py`).  
**Prohibitions Honored:** Zero raw EyePACS image downloads, zero Kaggle account actions or rule acceptances, zero model/checkpoint modifications, zero production edits, zero commits/pushes.

---

## Executive Decision: **CONDITIONAL GO (Pending Lightweight Kaggle `trainLabels.csv` Match & Disk Provisioning)**

1. **Annotation CSV Quality & Schema:** Clean (`0` nulls, `0` duplicates, `12,543` train rows, `16,249` test rows = `28,792` images), though `hzfu/EyeQ/README.md` Table 1 contains minor printed count typos compared to the actual CSVs (documented transparently below without altering data).
2. **Patient Disjointness Between EyeQ Splits:** Verified `0` overlapping numeric patient IDs (`8,614` train + `12,048` test = `20,662` total disjoint IDs) and `0` repeated `(patient_id, eye_side)` observations in the CSVs; however, longitudinal re-visits assigned new EyePACS upload numbers cannot be ruled out solely from filenames.
3. **Kaggle `train.zip` Sufficiency Question (Major Finding):**
   * Kaggle `trainLabels.csv` is **unavailable locally** and **gated behind Kaggle login/rules acceptance** (`HTTP 404` unauthenticated check), so exact row-by-row matching (`0..16,249`) against `trainLabels.csv` remains **`UNVERIFIED`**.
   * However, **verified CSV counts prove mathematically** that Kaggle's `train.zip` (`35,126` images = `17,563` patients) **cannot supply all `20,662` EyeQ patients** (`8,614 + 12,048`, deficit `>= 3,099` patients). Furthermore, `README.md` explicitly states `Label_EyeQ_train.csv` and `Label_EyeQ_test.csv` are *“divided by EyePACS”* and both splits include `DR_grade 0–4`. Therefore, **`test.zip` (~50–53 GB) is very likely required** — making current `E:\` free space (**`98.82 GB`**) **insufficient** to hold both full Kaggle archives and extracted JPEGs simultaneously without storage expansion or selective archive streaming.

---

## 1. Task 1 — Annotation Metadata Inspection (Official `hzfu/EyeQ` Files)

Inspected public files retrieved directly from `https://raw.githubusercontent.com/hzfu/EyeQ/master/`:
* `README.md` (`3,301` bytes)
* `data/Label_EyeQ_train.csv` (`318,255` bytes)
* `data/Label_EyeQ_test.csv` (`415,901` bytes)
* `EyeQ_preprocess/EyeQ_process_main.py` (`1,028` bytes)
* `LICENSE` file in repo root: returned `404 Not Found` (licensing statement instead appears inside `README.md` lines 51–53 as `CC BY-NC-SA 4.0` for EyeQ code/materials).

### Schema, Missing Values & Duplicate Filenames
* **Columns (Both CSVs):** `['Unnamed: 0', 'image', 'quality', 'DR_grade']` (`Unnamed: 0` is 0-indexed row ID `0..12542` and `0..16248`).
* **Missing Values:** `0` across every column in both CSVs.
* **Duplicate Filenames:** `0` duplicates inside `Label_EyeQ_train.csv` (`12,543` unique), `0` duplicates inside `Label_EyeQ_test.csv` (`16,249` unique), and `0` filename overlap between train and test (`28,792` distinct filenames total).
* **Confirmed Label Mapping (`quality`):**
  * `0` = **Good**
  * `1` = **Usable**
  * `2` = **Reject**

### Exact CSV Class Distributions vs. `README.md` Table 1 Discrepancies

Direct pandas counts from the CSVs vs. `README.md` Table 1 (discrepancies reported verbatim, never silently altered):

#### `Label_EyeQ_train.csv` (`12,543` rows)
| `quality` | DR-0 | DR-1 | DR-2 | DR-3 | DR-4 | **Actual CSV Total** | `README.md` Printed Total | Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0` (Good)** | 6,342 | 699 | 1,100 | 167 | 39 | **8,347** | 8,347 | `0` |
| **`1` (Usable)** | 1,353 | 103 | 283 | 79 | 58 | **1,876** | 1,896 | **`-20`** *(README `All` cell typo)* |
| **`2` (Reject)** | 1,544 | 109 | 426 | 87 | 154 | **2,320** | 2,320 | `0` |
| **Total** | **9,239** | **911** | **1,809** | **333** | **251** | **12,543** | 12,543 | `0` |

#### `Label_EyeQ_test.csv` (`16,249` rows)
| `quality` | DR-0 | DR-1 | DR-2 | DR-3 | DR-4 | **Actual CSV Total** | `README.md` Printed Total | Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0` (Good)** | **5,967** | 886 | 1,354 | 199 | 65 | **8,471** | 8,470 | **`+1`** *(DR-0 Good: 5,967 vs 5,966)* |
| **`1` (Usable)** | **3,200** | 359 | 721 | 145 | 133 | **4,558** | 4,559 | **`-1`** *(DR-0 Usable: 3,200 vs 3,201)* |
| **`2` (Reject)** | 2,195 | 153 | 569 | 104 | 199 | **3,220** | 3,220 | `0` |
| **Total** | **11,362** | **1,398** | **2,644** | **448** | **397** | **16,249** | 16,249 | `0` *(README prints comma typo `1,1362`)* |

*(Note: Class counts in `Label_EyeQ_test.csv` remain well balanced for CI precision: `52.13%` Good, `28.05%` Usable, `19.82%` Reject.)*

---

## 2. Task 2 — Patient-Level Split Audit (`eyeq_patient_split_audit.csv`)

Extracted `patient_id` deterministically from filename prefix `<patient_id>_[left|right].jpeg`:
* **Format Uniformity:** `100%` (`28,792 / 28,792`) parse cleanly as pure integer numeric `patient_id` (`min=1`, `max=44,349`) paired with exact `left` or `right` eye suffix (`0` malformed names).
* **Train Split (`12,543` images):**
  * **Unique patients:** **`8,614`** (`4,685` patients with 1 eye image + `3,929` patients with 2 eye images).
  * Eye sides: `6,147` `left`, `6,396` `right`; `0` repeated `(patient_id, eye_side)` pairs; max `2` images per `patient_id`.
* **Test Split (`16,249` images):**
  * **Unique patients:** **`12,048`** (`7,847` patients with 1 eye image + `4,201` patients with 2 eye images).
  * Eye sides: `8,105` `left`, `8,144` `right`; `0` repeated `(patient_id, eye_side)` pairs; max `2` images per `patient_id`.
* **Train-vs-Test Overlap:**
  * Shared image filenames: **`0`**.
  * Shared numeric `patient_id`s: **`0`** (`8,614 + 12,048 = 20,662` mutually exclusive numeric patient IDs).
* **Longitudinal Visit Caution (Explicit Boundary):**
  * Within the released filename IDs, `0` patients have `> 2` images or repeated left/right observations, ruling out longitudinal repeat visits *under a single numeric ID*.
  * However, **EyePACS numeric IDs originate as Kaggle competition submission identifiers without external longitudinal clinic/EHR patient linkage keys**. If the same physical patient attended two separate screening visits under two separate numeric IDs in EyePACS, CSV metadata alone cannot rule that out. Post-acquisition perceptual hashing (`pHash` + central-ROI check) should be run on `Label_EyeQ_test.csv` prior to final CIs.

See [`eyeq_patient_split_audit.csv`](./eyeq_patient_split_audit.csv).

---

## 3. Task 3 — Kaggle `trainLabels.csv` Matching & Archive Requirement (`eyeq_image_pairing_audit.csv`)

* **`trainLabels.csv` Availability Status:**
  * Not present anywhere in the local workspace (`0` matches).
  * Unauthenticated HTTP check against Kaggle (`https://www.kaggle.com/api/v1/competitions/data/download/diabetic-retinopathy-detection/trainLabels.csv`) is blocked without authentication/rules acceptance.
  * Per Task 2.4.2 restrictions (*“No Kaggle terms acceptance or account actions”*), `trainLabels.csv` was **not** downloaded or bypassed; therefore **exact filename match counts (`matched_to_kaggle_trainLabels` and `unmatched`) are explicitly reported as `UNVERIFIED` (`UNAVAILABLE_WITHOUT_KAGGLE_TERMS`)**.
* **What Available Metadata Already Proves About Kaggle Archive Requirements:**
  1. Kaggle `diabetic-retinopathy-detection` `train.zip` contains **`35,126` images (`17,563` patients)**, while `test.zip` contains **`53,576` images (`26,788` patients)** (`patient_id` interleaved across `1..44,351`).
  2. Verified EyeQ CSVs span **`20,662` strictly disjoint patients** (`8,614` train + `12,048` test) with IDs spanning `1..44,349`. Because `20,662 > 17,563`, **at least `3,099` patients (and `>= 3,099` images) cannot exist inside Kaggle `train.zip`**!
  3. Moreover, `hzfu/EyeQ/README.md` explicitly states *“Label_EyeQ_train.csv and Label_EyeQ_test.csv are divided by EyePACS”* (matching Kaggle's `train` = `12,543 / 35,126` vs Kaggle's `test` = `16,249 / 53,576`!).
  * **Conclusion:** **Do NOT assume Kaggle `train.zip` (~35 GB) contains `Label_EyeQ_test.csv`!** Evidence strongly indicates **`test.zip` (~50–53 GB) is required** for `Label_EyeQ_test.csv` (to be confirmed deterministically against `trainLabels.csv` / `sampleSubmission.csv` immediately after user accepts Kaggle terms).

See [`eyeq_image_pairing_audit.csv`](./eyeq_image_pairing_audit.csv).

---

## 4. Task 4 — Storage Comparison (`98.82 GB` Free on `E:\`)

Detailed breakdown in [`eyeq_storage_estimate.md`](./eyeq_storage_estimate.md). Summary:
* **`test.zip` only (if 100% of `Label_EyeQ_test.csv` maps to Kaggle test):** `~50–53 GB` archive + `~52–56 GB` extracted JPEGs + temp extraction/20% margin ≈ **`125–135 GB`** peak simultaneous space (or **`~65–70 GB`** if extracting ONLY the `16,249` listed EyeQ-test JPEGs directly from the split archive without storing all `53,576` images!).
* **Both `train.zip` + `test.zip` (full EyeQ 28,792 acquisition):** `~85–88 GB` archives + `~88–93 GB` extracted JPEGs + safety margin ≈ **`200–215 GB`** peak simultaneous space.
* **Verdict vs `98.82 GB` free on `E:\`:** **Insufficient for simultaneous full archive + full extraction**, and tight even for sequential `test.zip` full extraction (**requires either freeing space on `E:\`/external storage OR selective zip-member extraction targeting only `Label_EyeQ_test.csv` filenames**).

---

## 5. Task 5 — Final Acquisition Recommendation

**Decision: `CONDITIONAL GO`** — **Do not download multi-GB EyePACS image archives yet.** Execute this low-risk sequence first:
1. User personally accepts Kaggle *Diabetic Retinopathy Detection* competition rules and downloads **metadata-only CSVs (`trainLabels.csv` + `sampleSubmission.csv` / `retinopathy_solution.csv`, ~1 MB total)** + checks exact part sizes via `kaggle competitions files -c diabetic-retinopathy-detection`.
2. Run a deterministic 1-second Python filename match between `Label_EyeQ_test.csv` (`16,249` rows) and Kaggle metadata to determine the exact archive source (`test.zip` vs `train.zip`).
3. Before downloading multi-GB `.zip.00x` parts onto `E:\` (`98.82 GB` free), either free `>= 60 GB` additional space (`>= 160 GB` free) OR use a selective extraction workflow keeping only the `16,249` raw uncropped `Label_EyeQ_test.csv` JPEGs (~`16–18 GB` estimated for 16,249 frames vs ~`55 GB` full `test.zip`!).
