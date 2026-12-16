# EYERIS — Task 3.1: Retinal Lesion Segmentation Dataset Feasibility

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Objective:** Assess local and external datasets with pixel-level retinal lesion annotations suitable for U-Net segmentation training and external validation.

---

## 1. Non-Segmentation Datasets Excluded

The following datasets currently present or previously audited in EYERIS **cannot** be used as segmentation ground truth:
- **APTOS 2019:** Contains image-level DR severity grades (0–4) only; zero pixel-level lesion masks.
- **DeepDRiD:** Contains image-level quality and DR grades only; zero pixel-level lesion masks.
- **EyeQ:** Contains image-level 3-tier quality labels (`Good`, `Usable`, `Reject`) only; zero pixel-level lesion masks.

---

## 2. Primary Internal Dataset: IDRiD (Part A — Segmentation)

Source: `docs/idrid_dataset_audit.md` (audited locally prior to removal/gitignoring of `data/raw/IDRiD/`).

| Property | Details |
| :--- | :--- |
| **Full Name** | Indian Diabetic Retinopathy Image Dataset (ISBI 2018) |
| **Total Images** | **81** color fundus images (`4288 x 2848` RGB `.jpg`) |
| **Official Splits** | **54** Training (`IDRiD_01`–`IDRiD_54`) / **27** Testing (`IDRiD_55`–`IDRiD_81`) |
| **Annotated Classes** | 4 lesion classes (`MA`, `HE`, `EX`, `SE`) + 1 anatomical landmark (`OD`) |
| **Mask Coverage (Train / Test)** | `MA`: 54/27; `HE`: 53/27 (`IDRiD_43` absent); `EX`: 54/27; `SE`: 26/14 (41 total absent) |
| **Patient-Level Split** | Official train/test split is fixed; internal validation split (`43` train / `11` val in `split_idrid_dataset`) is image-level (IDRiD Part A does not publish explicit patient IDs, so image-level independence is assumed within the 54 train images). |
| **License** | **CC-BY-4.0** (`CC-BY-4.0.txt`) — permits research and adaptation with attribution (Porwal et al., 2018). |
| **Local Availability** | **Currently absent** in `data/raw/IDRiD/` (7 dataset tests in `tests/unit/test_idrid_dataset.py` skipped). Must be re-placed locally before training. |
| **Task Compatibility** | **Direct 1:1 match** with EYERIS `UNet` 4-class schema (`MA`, `HE`, `EX`, `SE`). |

---

## 3. External Retinal Lesion Segmentation Candidates

To overcome IDRiD's small sample size (`81` images) and enable external generalization testing, public pixel-level lesion datasets were evaluated:

| Dataset | Images | Annotated Lesions | Resolution | Split / Patient Info | License & Access | Compatibility with EYERIS U-Net |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **DDR (OIA-DDR) Lesion Subset** | **757** (from 13,673 total) | `MA`, `HE`, `EX`, `SE` | Variable (high-res fundus) | Official train/val/test splits provided | **CC-BY-NC-SA 4.0** (academic/non-commercial, ShareAlike); GitHub (`nkicsl/DDR-dataset`) | **Direct 4-class match** (`MA`, `HE`, `EX`, `SE`). Best candidate for external validation & multi-center scaling. |
| **FGADR (Seg-set)** | **1,842** | `MA`, `HE`, `EX`, `SE`, `IRMA`, `NV` | `1280 x 1280` (typical) | Research-defined | **Restricted Non-Commercial**; requires signed IIAI user agreement via email to Dr. Yi Zhou | **Superset match** (map 4 core classes; ignore `IRMA`/`NV` initially). High value, gated access. |
| **e-ophtha (EX & MA)** | **82** (`EX`: 47 pos + 35 neg) / **381** (`MA`: 148 pos + 233 neg) | Separate subsets for `EX` and `MA` only | `1440x960` to `2544x1696` | Single-lesion subsets | **Restricted Academic** via ADCIS registration form (temporary download link) | **Partial match** (`EX` and `MA` only; `HE` and `SE` unannotated, compatible with EYERIS `mask_valid` masking). |
| **DIARETDB1** | **89** | `MA`, `HE`, `EX`, `SE` (confidence-level polygons/XML) | `1500 x 1152` | Official 28 train / 61 test | **Academic / Author Copyright** (LUT Finland); no redistribution | **Moderate** — annotations are soft/polygon-based rather than crisp pixel masks like IDRiD/DDR. |

---

## 4. Feasibility Assessment & Recommendations

1. **Immediate Research Baseline (IDRiD Part A):**
   - **Feasible** once `data/raw/IDRiD/` is restored locally (CC-BY-4.0, zero licensing barriers, exact 4-class schema match).
   - **Limitation:** 54 training images (`43` train / `11` val) is very small for deep segmentation from scratch (`UNet` has no pretrained ImageNet encoder). Patch extraction + strong augmentation + careful regularization are mandatory.
2. **Primary External Validation Target (DDR Lesion Subset — 757 images):**
   - **Recommended** as the first external benchmark because it shares the exact 4-class taxonomy (`MA`, `HE`, `EX`, `SE`) and has `~9.3x` more images than IDRiD.
   - **License Note:** CC-BY-NC-SA 4.0 restricts commercial use and applies ShareAlike to derivative works; suitable for EYERIS non-commercial research validation only.
3. **Secondary / Future Targets:**
   - **e-ophtha** (for targeted `MA`/`EX` sensitivity validation using `mask_valid`) and **FGADR** (if institutional/research agreement is executed).
