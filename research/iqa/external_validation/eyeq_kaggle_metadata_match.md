# EYERIS IQA — Task 2.4.3: Kaggle Metadata-Only Image Matching Report

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Audit Type:** Exact filename matching between official EyeQ annotation CSVs (`hzfu/EyeQ/master`) and user-supplied Kaggle *Diabetic Retinopathy Detection* metadata CSVs (`data/external/eyeq/`).  
**Constraints Verified:** Metadata-only; zero raw images downloaded (`train.zip` / `test.zip` not downloaded); source CSVs preserved unmodified (`data/external/eyeq/` remains gitignored).

---

## 1. Inspected Source Metadata Files (SHA-256 Verified)

| File | Location / Provenance | Rows | Unique Stems | Nulls / Duplicates | Size (Bytes) | SHA-256 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`trainLabels.csv`** | `data/external/eyeq/trainLabels.csv` (Kaggle `train.zip` manifest) | 35,126 | 35,126 | 0 / 0 | 465,317 | `1dd6600d01dd0ff1e42ce840ffa501ae32b346745ff4c4f9296e62a2e9632f88` |
| **`sampleSubmission.csv`** | `data/external/eyeq/sampleSubmission.csv` (Kaggle `test.zip` manifest) | 53,576 | 53,576 | 0 / 0 | 709,972 | `ea2595c9bd68cec7128aa06c93c47145f586900ed537e0b2d558eb0ee9a818d8` |
| **`Label_EyeQ_test.csv`** | `hzfu/EyeQ/data/Label_EyeQ_test.csv` | 16,249 | 16,249 | 0 / 0 | 415,901 | `209135bb0dff2d6203c445ee010cbdcb925edb5338a040dc6ae62c06649047b3` |
| **`Label_EyeQ_train.csv`** | `hzfu/EyeQ/data/Label_EyeQ_train.csv` | 12,543 | 12,543 | 0 / 0 | 318,255 | `34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480` |

* **Kaggle Train vs. Test Stem Overlap:** `0` shared image stems across `trainLabels.csv` (`35,126`) and `sampleSubmission.csv` (`53,576`) → total `88,702` mutually exclusive Kaggle image stems.

---

## 2. Filename Normalization Rules Used

1. Inspect raw `image` column in all four CSVs:
   * Kaggle CSVs store extensionless lowercase stems (`<patient_id>_[left|right]`, e.g., `1_right`, `10_left`) with `0` whitespace or uppercase deviations.
   * Both EyeQ CSVs store `<patient_id>_[left|right].jpeg` (`100%` end with lowercase `.jpeg`; `0` `.jpg`, `0` `.png`, `0` uppercase anomalies).
2. Deterministic normalization applied equally to both sides prior to set/key join:
   * Strip surrounding whitespace, remove trailing `.(jpeg|jpg|png)` extension (case-insensitive regex), and lowercase (`norm_stem`).
3. Both exact 1:1 normalized stem matching and uniqueness checks were enforced (`0` collisions, `0` duplicate keys).

---

## 3. Exact Filename Matching Results

### 3.1 Primary Target: `Label_EyeQ_test.csv` (`16,249` Entries)

| Metric | Count | Percentage (`16,249`) | Archive Source |
| :--- | :---: | :---: | :--- |
| **Matched Kaggle Training (`trainLabels.csv`)** | **0** | **0.0000%** | `train.zip` (NOT needed) |
| **Matched Kaggle Test (`sampleSubmission.csv`)** | **16,249** | **100.0000%** | **`test.zip` ONLY** |
| **Matched Both Archives** | 0 | 0.0000% | — |
| **Unmatched / Ambiguous** | 0 | 0.0000% | — |

**Per-Quality Tier Distribution in `test.zip` (`16,249` images / `12,048` unique patients):**
* `quality = 0 (Good)`: **8,471** (`52.13%`)
* `quality = 1 (Usable)`: **4,558** (`28.05%`)
* `quality = 2 (Reject)`: **3,220** (`19.82%`)

### 3.2 Supplementary Audit: `Label_EyeQ_train.csv` (`12,543` Entries)

| Metric | Count | Percentage (`12,543`) | Archive Source |
| :--- | :---: | :---: | :--- |
| **Matched Kaggle Training (`trainLabels.csv`)** | **12,543** | **100.0000%** | **`train.zip` ONLY** |
| **Matched Kaggle Test (`sampleSubmission.csv`)** | **0** | **0.0000%** | `test.zip` |
| **Matched Both Archives** | 0 | 0.0000% | — |
| **Unmatched / Ambiguous** | 0 | 0.0000% | — |
| **`DR_grade` vs `trainLabels.level` Mismatches** | **0** | **0.0000%** | Exact 100% DR grade match |

*(Note: Kaggle `sampleSubmission.csv` sets placeholder `level = 0` for all 53,576 test rows, whereas `Label_EyeQ_test.csv` preserves the true EyePACS `DR_grade` values `0–4`, so DR grade parity can be cross-verified directly against Kaggle metadata only on the 12,543 EyeQ training entries — where parity is exact `12,543 / 12,543`.)*

---

## 4. Definitive Resolution of Archive Coverage

1. **Single Archive Confirmed:** Every single one of the **`16,249` required EyeQ test images (`100.0000%`)** maps exclusively and uniquely to Kaggle **`test.zip`** (`sampleSubmission.csv`).
2. **Zero Need for `train.zip`:** Not a single `Label_EyeQ_test.csv` image lives inside `train.zip`, eliminating any need to download Kaggle's ~35 GB `train.zip.*` parts for zero-shot external evaluation.
3. **Deterministic Acquisition Manifest:** Saved to [`eyeq_required_images_manifest.csv`](./eyeq_required_images_manifest.csv) (`16,249` rows, `0` nulls, `12,048` unique EyePACS patient IDs, verified post-write).
