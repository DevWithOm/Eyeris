# EYERIS Task 3.1.1 — Phase 4: IDRiD Post-Extraction Verification Report

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Archive:** `data/raw/IDRiD/A. Segmentation.zip` (preserved intact)  
**Extraction Path:** `data/raw/IDRiD/A. Segmentation/`

---

## 1. Verdict: **PASS**

All **446** files from `A. Segmentation.zip` were extracted cleanly into `data/raw/IDRiD/` with **0** hash mismatches, **0** corrupt files, **0** duplicate image hashes, exact **54 / 27** train/test split preservation, and **20/20** passing unit tests in `tests/unit/test_idrid_dataset.py` and `tests/unit/test_segmentation.py`.

---

## 2. Extraction & Integrity Summary

| Check | Result |
| :--- | :--- |
| **Total Files Extracted** | `446` (`81` `.jpg` images, `363` `.tif` masks, `2` license files: `CC-BY-4.0.txt`, `LICENSE.txt`) |
| **SHA-256 Parity (Disk vs ZIP Entry)** | `446 / 446` exact match (`0` mismatches) |
| **Corrupt / Unreadable Files** | `0` (`[]`) |
| **Duplicate Image SHA-256 Hashes** | `0` |
| **Source ZIP Archive Status** | Preserved intact (`584,315,841` bytes; SHA-256 `f9a7fc0f7d228e326ca8ba61cfc99d54de689c52e44f52bde9917c78b07a1eaf`) |
| **Gitignore Status (`git status --short`)** | Verified Git-ignored (no raw images or masks tracked/staged) |

---

## 3. Image & Mask Dimensions, Formats, and Counts

### 3.1 Original Retinal Images (`81` total)
- **Training Set (`a. Training Set/`):** `54` images (`IDRiD_01.jpg`–`IDRiD_54.jpg`)
- **Testing Set (`b. Testing Set/`):** `27` images (`IDRiD_55.jpg`–`IDRiD_81.jpg`, untouched)
- **Format / Mode / Dimensions:** `81/81` `JPEG`, `RGB`, `4288 x 2848` (`W x H`)

### 3.2 Ground-Truth Masks (`363` total)
- **Format / Dimensions:** `363/363` `TIFF`, `4288 x 2848` (`W x H`) — exact 1:1 spatial match with original images.
- **Counts by Class:**
  - `MA` (Microaneurysms): `81` (`54` train / `27` test)
  - `HE` (Haemorrhages): `80` (`53` train / `27` test)
  - `EX` (Hard Exudates): `81` (`54` train / `27` test)
  - `SE` (Soft Exudates): `40` (`26` train / `14` test)
  - `OD` (Optic Disc, auxiliary): `81` (`54` train / `27` test)

### 3.3 Missing-Mask Explanation (Clinical Absence)
- **`HE` absent (1 train):** `IDRiD_43` has no haemorrhages in the fundus image (`mask_valid=False`).
- **`SE` absent (28 train, 13 test):** `IDRiD_01, 02, 04, 05, 06, 07, 09, 10, 11, 12, 15, 16, 20, 21, 24, 26, 27, 28, 29, 34, 36, 37, 40, 41, 42, 43, 44, 45` (train) and `IDRiD_57, 58, 62, 63, 65, 66, 69, 76, 77, 78, 79, 80, 81` (test) contain no soft exudates.
- These absences match the official IDRiD dataset specification and `docs/idrid_dataset_audit.md`.

### 3.4 Mask Mode & Encoding Finding (Important for Research Loader)
- `362 / 363` masks are single-channel palette TIFFs (`mode='P'`, shape `(2848, 4288)`) with binary values `[0, 1]`.
- `1 / 363` mask (`b. Testing Set/3. Hard Exudates/IDRiD_81_EX.tif`) is `mode='RGBA'`, shape `(2848, 4288, 4)`, with values `[0, 255]`.
- **Actionable Note:** Future research segmentation loaders and evaluators MUST convert masks to 2D binary `(arr > 0)` (or `im.convert("L")` / channel reduction) rather than assuming uniform 2D `{0, 1}` arrays.

---

## 4. Unit Test Verification

Executed:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/unit/test_idrid_dataset.py tests/unit/test_segmentation.py -v
```
- **Result:** **`20 passed, 0 skipped, 0 failed`** in `7.12s` (`9/9` in `test_idrid_dataset.py`, `11/11` in `test_segmentation.py`).

---

## 5. Readiness Decision

**PASS — IDRiD Part A Dataset Restored & Verified.**  
The dataset is ready for isolated segmentation research validation under `research/vision/segmentation/` upon user approval.
