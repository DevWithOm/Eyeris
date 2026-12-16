# EYERIS IQA — Task 2.4.4: EyeQ Test Image Acquisition Report

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Acquisition Method:** Single-pass streaming selective extraction directly from `data/external/eyeq/archives/test.zip.001.zip` through `test.zip.007.zip` (`research/iqa/eyeq_extract.py`), without creating an intermediate `49.63 GiB` unwrapped archive on disk.  
**Target Directory:** `data/external/eyeq/images/` (confirmed gitignored under `!! data/external/eyeq/`).

---

## 1. Mandatory Pre-Extraction Checks (All Passed)

1. **Archive Presence & Integrity:** All 7 Zip64 wrapper archives (`test.zip.001.zip`–`test.zip.007.zip`) verified present with exact byte sizes and SHA-256 hashes matching `eyeq_archive_parts_manifest.csv`.
2. **Target Manifest Verification:** `research/iqa/external_validation/eyeq_required_images_manifest.csv` confirmed `16,249` unique filenames (`0` nulls, `12,048` unique EyePACS patient IDs, `100%` mapped to `test.zip`).
3. **Streaming Implementation Validation:** Pre-validated via unit tests (`tests/research/iqa/test_eyeq_extract.py`: `2 passed`) covering cross-part split boundaries, Store + Deflate compression, CRC-32 checks, `PIL.Image.verify()`, path-traversal rejection, and non-overwrite enforcement.
4. **Disk Space Check (`E:\`):** `49.1795 GiB` free before extraction (`>= 20.0 GiB` safety floor passed).

---

## 2. Single-Pass Streaming Extraction Execution Log

* **Command:** `.\.venv\Scripts\python.exe -m research.iqa.eyeq_extract`
* **Exit Code:** `0` (`Duration: 240.92 s` extraction time; `0` errors or warnings)
* **Archive Stream Scanned:** `53,577` entries (`1` directory entry `test/` + `37,327` skipped non-EyeQ entries + **`16,249` extracted EyeQ test images**).
* **Total Extracted Payload:** **`17,336,495,017` bytes (`16.1459 GiB`)** — matching the Central Directory uncompressed sum to the exact byte.
* **Disk Space Measurements (`E:\`):**
  * Before extraction: **`49.1795 GiB` free**
  * After extraction: **`32.9794 GiB` free** (`16.2001 GiB` net disk delta including NTFS allocation and manifest overhead)
* **Source Preservation:**
  * All 7 original `.zip.001.zip`–`.007.zip` archives remain untouched in `data/external/eyeq/archives/` (sizes verified unchanged).
  * `trainLabels.csv`, `sampleSubmission.csv`, and `eyeq_required_images_manifest.csv` remain unmodified.
  * `train.zip` was never downloaded; non-target `37,327` images in `test.zip` were skipped in-stream without writing to disk.

---

## 3. Output Artifacts

* Extracted images (`16,249` `.jpeg` files): `data/external/eyeq/images/` (gitignored)
* Per-image manifest with SHA-256, CRC-32, dimensions, and PIL status: [`eyeq_extracted_images_manifest.csv`](./eyeq_extracted_images_manifest.csv)
* Image integrity verification report: [`eyeq_image_integrity_report.md`](./eyeq_image_integrity_report.md)
