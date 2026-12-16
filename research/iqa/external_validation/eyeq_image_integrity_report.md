# EYERIS IQA — Task 2.4.4: EyeQ Extracted Image Integrity Report

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Inspected Cohort:** `data/external/eyeq/images/` (`16,249` EyeQ Test Images)  
**Manifest Artifact:** [`eyeq_extracted_images_manifest.csv`](./eyeq_extracted_images_manifest.csv)

---

## Final Integrity Decision: **`PASS`**

Every extracted file passed ZIP CRC-32 verification, `PIL.Image.verify()`, dimension/format parsing, SHA-256 hashing, and 1:1 manifest completeness checks with zero errors.

---

## 1. Completeness & Exactness Assertions

| Assertion | Expected | Observed | Result |
| :--- | :---: | :---: | :---: |
| Extracted image count | 16,249 | **16,249** | **PASS** |
| Missing target filenames | 0 | **0** | **PASS** |
| Unexpected / extra files in `images/` | 0 | **0** | **PASS** |
| Duplicate filenames | 0 | **0** | **PASS** |
| ZIP `CRC-32` failures | 0 | **0** (`16,249 / 16,249 PASS`) | **PASS** |
| `PIL.Image.verify()` failures / corrupt files | 0 | **0** (`16,249 / 16,249 PASS`) | **PASS** |
| Exact uncompressed byte sum vs CD | 17,336,495,017 B | **17,336,495,017 B (`16.1459 GiB`)** | **PASS** |
| Original 7 `.zip` archive parts preserved | 7 untouched | **7 untouched** (exact sizes) | **PASS** |

---

## 2. Extracted Image Format & Dimension Summary

* **Formats:** `JPEG` = `16,249 / 16,249` (`100%`)
* **Color Modes:** `RGB` = `16,249 / 16,249` (`100%`)
* **File Size Range:** `7,774` bytes to `2,129,335` bytes
* **Width Range (px):** `320` to `5,184` (median: `3,888`)
* **Height Range (px):** `211` to `3,456` (median: `2,592`)
* **Top 5 Resolutions:**
  1. `3888 × 2592`: `4,864` images
  2. `4752 × 3168`: `2,204` images
  3. `2592 × 1944`: `2,148` images
  4. `3504 × 2336`: `1,722` images
  5. `2560 × 1920`: `1,501` images
* **Quality Label Distribution Preserved:** `0 (Good) = 8,471`, `1 (Usable) = 4,558`, `2 (Reject) = 3,220` (`16,249` total).

---

## 3. Governance & Isolation Status

* Raw imagery resides strictly under gitignored `data/external/eyeq/images/`.
* Checkpoints (`best_model.pt`), temperature scalers, frozen thresholds, production code (`src/`, `ai_models/`, `integration/`, `backend/`, `frontend/`), and existing evaluation outputs remain completely unmodified.
* No model inference or evaluation was performed in Task 2.4.4. Ready for duplicate/cross-dataset leakage check and zero-shot external validation when approved.
