# EYERIS IQA — Task 2.4.5: EyeQ Post-Extraction Dataset Audit

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Audited Dataset:** `data/external/eyeq/images/` (`16,249` extracted EyeQ test images)  
**Audit Script:** [`research/iqa/eyeq_post_audit.py`](../eyeq_post_audit.py) (reusing `scripts/iqa/audit_utils.py` perceptual-hash & central-ROI verification)  
**Restrictions Honored:** Strictly read-only audit; zero images deleted/modified; zero archive parts deleted; zero checkpoint, threshold, or production edits; zero commits/pushes.

---

## External Evaluation Readiness Recommendation: **`PASS`**

All `16,249` EyeQ test images are readable, complete, correctly formatted (`100%` RGB JPEG), free of exact duplicates within EyeQ (`0` SHA-256 duplicates), and **100% disjoint from DeepDRiD** (`0` exact SHA-256 matches and `0` verified perceptual near-duplicates across all `2,000` DeepDRiD development images).

*(Operational note for Task 2.5 evaluation: `106` within-EyeQ perceptual near-duplicate pairs involving `123` images [`0.76%` of cohort] were flagged in `eyeq_duplicate_audit.csv`; external evaluation should report both official `n = 16,249` and a perceptual-cluster deduplicated sensitivity check, without removing any images.)*

---

## 1. Completeness, Readability, Format & Manifest Parity

| Verification Check | Expected | Observed | Status |
| :--- | :---: | :---: | :---: |
| Rows in `eyeq_required_images_manifest.csv` | 16,249 | **16,249** | **PASS** |
| Rows in `eyeq_extracted_images_manifest.csv` | 16,249 | **16,249** | **PASS** |
| Files on disk in `data/external/eyeq/images/` | 16,249 | **16,249** | **PASS** |
| Missing files on disk | 0 | **0** | **PASS** |
| Unexpected files on disk | 0 | **0** | **PASS** |
| Manifest filename mismatches / duplicates | 0 | **0** | **PASS** |
| OpenCV (`pHash`/`dHash`) + `PIL.Image.verify()` errors | 0 | **0** | **PASS** |
| Non-RGB color modes | 0 | **0 (`16,249 RGB`)** | **PASS** |
| Non-JPEG formats | 0 | **0 (`16,249 JPEG`)** | **PASS** |

---

## 2. Quality-Label Distribution (`n = 16,249`)

| `quality_id` | `quality_label` | Count | Share (%) |
| :---: | :--- | :---: | :---: |
| `0` | **Good** | **8,471** | 52.13% |
| `1` | **Usable** | **4,558** | 28.05% |
| `2` | **Reject** | **3,220** | 19.82% |
| **Total** | — | **16,249** | **100.00%** |

---

## 3. Patient & Eye Grouping (From EyePACS Filename Identifiers)

Parsed `<patient_id>_[left|right].jpeg` across all `16,249` images:
* **Unique EyePACS numeric patient IDs:** **`12,048`** (`eyepacs_pt_*`)
* **Single-eye patients (`1` image):** **`7,847`**
* **Two-eye patients (`2` images):** **`4,201`**
* **Patients with `> 2` images or repeated `(patient_id, eye_side)`:** **`0`**
* **Eye side counts:** `right = 8,144`, `left = 8,105`
* **Clinical Independence Caveat:** Filename identifiers verify zero within-ID repeat visits, but cannot exclude the possibility that an anonymized patient returned at a later EyePACS screening visit under a different numeric EyePACS ID (addressed via the perceptual duplicate check below).

---

## 4. Image Dimensions & File-Size Distributions

* **Width (px):** min `320`, P25 `2,592`, median `3,888`, P75 `3,888`, max `5,184`
* **Height (px):** min `211`, P25 `1,944`, median `2,592`, P75 `2,592`, max `3,456`
* **File Size (bytes):** min `7,774` (~7.6 KiB), P25 `760,297`, median `1,130,657` (~1.08 MiB), P75 `1,418,562`, max `2,129,335` (~2.03 MiB)
* **Total Extracted Payload:** **`17,336,495,017` bytes (`16.1459 GiB`)**

---

## 5. Within-EyeQ Duplicate Audit ([`eyeq_duplicate_audit.csv`](./eyeq_duplicate_audit.csv))

* **Exact SHA-256 Duplicates:** **`0` groups / `0` pairs**.
* **Perceptual Near-Duplicates Method & Thresholds (Matching Task 2.2 Standard):**
  * Coarse candidate filter: 64-bit DCT `pHash` Hamming distance `<= 4` (`57,765` raw candidate pairs across dark circular fundus apertures).
  * Pixel-level verification: `128×128` grayscale `MAE <= 5.0` **AND** central `64×64` ROI Pearson correlation `r >= 0.96` (with `std > 2.0`).
* **Verified Perceptual Pairs:** **`106` pairs** spanning `123` unique images (`0.76%` of the cohort; `mae_128` range `0.346–4.959`, `center_corr` range `0.9600–0.9977`):
  * `5` pairs share `same_patient == True`.
  * `101` pairs have `same_patient == False` (`87` Good–Good, `9` Good–Usable, `5` Usable–Usable, `5` Reject–Reject; only `2` pairs have `mae_128 < 1.0`).
  * **Impact Assessment:** Represents `< 0.8%` of EyeQ test images; preserving full `16,249` as primary benchmark while reporting a secondary perceptual-cluster deduplicated check ensures complete transparency.

---

## 6. Cross-Dataset Leakage Audit vs. DeepDRiD ([`eyeq_deepdrid_cross_dataset_audit.csv`](./eyeq_deepdrid_cross_dataset_audit.csv))

Cross-checked all `16,249` EyeQ test images against all `2,000` DeepDRiD images (`train=1,200`, `validation=400`, `evaluation=400` in `data/manifests/iqa/deepdrid_manifest.csv`):
* **Exact SHA-256 Matches:** **`0`**
* **Perceptual Candidates (`pHash` Hamming `<= 6`):** `147` coarse aperture candidates
* **Verified Visual Near-Duplicates (`center_corr >= 0.96` & `MAE <= 5.0`):** **`0`**
* **Conclusion:** **Zero cross-dataset image leakage** between EyeQ test and EYERIS's DeepDRiD development dataset.
