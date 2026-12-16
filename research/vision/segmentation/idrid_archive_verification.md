# EYERIS Task 3.1.1 — Phase 3: IDRiD Archive Verification Report

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Archive Verified:** `data/raw/IDRiD/A. Segmentation.zip`  
**Mode:** Strictly read-only inspection (no extraction, no modification of archive or codebase)

---

## 1. Verdict: **PASS**

`data/raw/IDRiD/A. Segmentation.zip` passed full ZIP CRC-32 integrity verification (`testzip() -> None`), contains zero duplicate or suspicious entries, preserves the exact official **54 training / 27 testing** split, and matches all expected IDRiD Part A image and lesion mask counts.

---

## 2. Archive Metadata & Integrity

| Property | Value |
| :--- | :--- |
| **File Path** | `data/raw/IDRiD/A. Segmentation.zip` |
| **Compressed Size** | `584,315,841` bytes (`557.25 MiB`) |
| **Uncompressed Size** | `584,181,727` bytes (`557.12 MiB`) |
| **SHA-256** | `f9a7fc0f7d228e326ca8ba61cfc99d54de689c52e44f52bde9917c78b07a1eaf` |
| **ZIP CRC Integrity (`zipfile.ZipFile.testzip`)** | `None` (0 corrupted entries across 463 archive entries / 446 files) |
| **Duplicate Entries** | `0` (`[]`) |
| **Path Traversal / Suspicious Paths** | `0` (`[]`) |
| **License (`A. Segmentation/LICENSE.txt`)** | Creative Commons Attribution 4.0 International (`CC-BY-4.0`) — Prasanna Porwal, Samiksha Pachade, and Manesh Kokare |

---

## 3. Internal Directory Structure

```text
A. Segmentation/
├── CC-BY-4.0.txt
├── LICENSE.txt
├── 1. Original Images/
│   ├── a. Training Set/                     (54 files: IDRiD_01.jpg – IDRiD_54.jpg)
│   └── b. Testing Set/                      (27 files: IDRiD_55.jpg – IDRiD_81.jpg)
└── 2. All Segmentation Groundtruths/
    ├── a. Training Set/
    │   ├── 1. Microaneurysms/               (54 files: *_MA.tif)
    │   ├── 2. Haemorrhages/                 (53 files: *_HE.tif)
    │   ├── 3. Hard Exudates/                (54 files: *_EX.tif)
    │   ├── 4. Soft Exudates/                (26 files: *_SE.tif)
    │   └── 5. Optic Disc/                   (54 files: *_OD.tif)
    └── b. Testing Set/
        ├── 1. Microaneurysms/               (27 files: *_MA.tif)
        ├── 2. Haemorrhages/                 (27 files: *_HE.tif)
        ├── 3. Hard Exudates/                (27 files: *_EX.tif)
        ├── 4. Soft Exudates/                (14 files: *_SE.tif)
        └── 5. Optic Disc/                   (27 files: *_OD.tif)
```

Total files: `81` original `.jpg` images + `363` `.tif` masks (`282` lesion masks across `MA/HE/EX/SE` + `81` optic disc masks = `363` masks total) + `2` license text files = `446` files.

---

## 4. Image & Mask Pairing Verification

### 4.1 Original Images
- **Training Set (`a. Training Set`):** `54 / 54` expected images present (`IDRiD_01.jpg` to `IDRiD_54.jpg`), `0` missing.
- **Testing Set (`b. Testing Set`):** `27 / 27` expected images present (`IDRiD_55.jpg` to `IDRiD_81.jpg`), `0` missing.
- **Unexpected filenames:** `0` (`[]`).

### 4.2 Ground-Truth Masks by Split & Class

| Class | Train Present | Train Absent | Test Present | Test Absent | Total Present |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MA (Microaneurysms)** | 54 | 0 | 27 | 0 | **81** |
| **HE (Haemorrhages)** | 53 | 1 (`IDRiD_43`) | 27 | 0 | **80** |
| **EX (Hard Exudates)** | 54 | 0 | 27 | 0 | **81** |
| **SE (Soft Exudates)** | 26 | 28 | 14 | 13 | **40** |
| **OD (Optic Disc, auxiliary)** | 54 | 0 | 27 | 0 | **81** |

### 4.3 Absent-Mask Verification (Expected Clinical Absence)
- **Train `HE` absent (1):** `IDRiD_43` — matches `docs/idrid_dataset_audit.md` (no Haemorrhages present in this image).
- **Train `SE` absent (28):** `IDRiD_01, 02, 04, 05, 06, 07, 09, 10, 11, 12, 15, 16, 20, 21, 24, 26, 27, 28, 29, 34, 36, 37, 40, 41, 42, 43, 44, 45` — exact match with `docs/idrid_dataset_audit.md`.
- **Test `SE` absent (13):** `IDRiD_57, 58, 62, 63, 65, 66, 69, 76, 77, 78, 79, 80, 81` — exact match with `docs/idrid_dataset_audit.md`.
- **Note:** All absent masks represent clinically absent lesions (`mask_valid = False` in `IDRiDDataset`), not corrupted or missing files.

---

## 5. Next Step

Archive verification is **PASS**. Awaiting explicit user approval before extracting `data/raw/IDRiD/A. Segmentation.zip` into `data/raw/IDRiD/` and running post-extraction image/mask integrity verification.
