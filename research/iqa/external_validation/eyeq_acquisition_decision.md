# EYERIS IQA — Task 2.4.3: EyeQ Acquisition Decision

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Decision Basis:** Exact metadata match of all `16,249` `Label_EyeQ_test.csv` entries against `data/external/eyeq/trainLabels.csv` (`35,126` rows) and `data/external/eyeq/sampleSubmission.csv` (`53,576` rows), evaluated against measured workspace storage (`98.82 GB` free on `E:\`).

---

## Final Recommendation: **`CONDITIONAL GO` (Archive Verified: `test.zip` ONLY — Proceed Only With Selective Extraction Workflow)**

*(Upgraded cleanly from "unknown archive split" to **archive-resolved**, while preserving a single mandatory operational condition regarding `98.82 GB` disk capacity during extraction.)*

---

## 1. Evidence Supporting Acquisition (**GO** Factors)

1. **Exact `100%` Single-Archive Match:**
   * **`16,249 / 16,249` (`100.0000%`)** of `Label_EyeQ_test.csv` filenames match **`sampleSubmission.csv` (`test.zip`)** with **`0` unmatched**, **`0` duplicates**, and **`0` matches** in `trainLabels.csv` (`train.zip`).
   * Supplementary audit confirms **`12,543 / 12,543` (`100.0000%`)** of `Label_EyeQ_train.csv` matches `trainLabels.csv` (`train.zip`) with `0` DR-grade discrepancies.
2. **Zero Need for `train.zip` (~35 GB Saved):**
   * For zero-shot external validation (`Label_EyeQ_test.csv`), Kaggle `train.zip.*` does not need to be downloaded at all.
3. **Patient Independence Verified Across Splits:**
   * `Label_EyeQ_train.csv` (`8,614` patients) and `Label_EyeQ_test.csv` (`12,048` patients) share **`0` filenames**, **`0` numeric patient IDs**, and **`0` Kaggle archive overlap**.
4. **User Rules Prerequisite Cleared:**
   * Kaggle competition rules were accepted by the user to supply `trainLabels.csv` and `sampleSubmission.csv`.

---

## 2. Exact Condition Required Before Extracting `test.zip` (Why **CONDITIONAL GO**)

* **Storage Constraint on `E:\` (`98.82 GB` Free):**
  * **`test.zip` (`test.zip.001`..`.007`)** holds **`53,576` images (~50–53 GB compressed, ~52–56 GB uncompressed)**.
  * **Do NOT bulk-extract all `53,576` JPEGs onto `E:\`** while `test.zip.*` remains on `E:\` (~53 GB archive + ~55 GB extracted = **~108 GB**, exceeding `98.82 GB` free space and risking disk exhaustion!).
* **Approved Acquisition Procedure (`Fits Comfortably in 98.82 GB`):**
  1. Download **only `test.zip.001..007`** into a gitignored staging folder (e.g., `data/external/eyeq/archives/`), ~`53 GB` (`~45.8 GB` still free on `E:\`).
  2. Export the exact `16,249` required target filenames from [`eyeq_required_images_manifest.csv`](./eyeq_required_images_manifest.csv) (`normalized_stem` + `.jpeg`, verifying internal archive subfolder path prefix first with `7z l test.zip.001`).
  3. Run **selective extraction** (`7z x test.zip.001 ... @eyeq_test_file_list.txt -o data/external/eyeq/test_images`) extracting **only the `16,249` EyeQ-test frames** (~`16–18 GB` estimated), keeping peak disk usage at **~`71 GB`** (~`27.8 GB` buffer remaining on `E:\`).
  4. Verify `16,249 / 16,249` image readability (`PIL.Image.open().verify()`) + SHA-256 manifest + cross-check zero visual/SHA overlap with [deepdrid_manifest.csv](file:///e:/Minor%20project%20redesign/Eyeris/data/manifests/iqa/deepdrid_manifest.csv), then delete the temporary `test.zip.*` split parts (leaving **~`16–18 GB`** steady-state footprint on `E:\`).
  *(Alternative if keeping raw `test.zip.*` permanently: free `>= 30 GB` on `E:\` or stage `test.zip.*` on a separate external drive first.)*

---

## 3. Preserved Scientific & Governance Guardrails (Unchanged)

1. Retain **`Good` (8,471)**, **`Usable` (4,558)**, and **`Reject` (3,220)** as primary 3-tier categories; report `{Good, Usable} -> 1 vs Reject -> 0` and `Good -> 1 vs Reject -> 0` as secondary binary evaluations.
2. Run frozen Task 2.3.4 checkpoints **strictly zero-shot** on uncropped raw EyePACS JPEGs (`crop_borders = False`) — **do not run `EyeQ_process_main.py` cropping** for primary evaluation.
3. Compute **2,000-resample patient-clustered 95% CIs** over the `12,048` unique EyePACS patient clusters (`eyepacs_pt_*`) after post-extraction perceptual-hash deduplication.
4. Do not commit/push raw images or metadata under `data/external/eyeq/`, and keep Kaggle/EyePACS non-commercial competition restrictions separated from production deployment artifacts.
