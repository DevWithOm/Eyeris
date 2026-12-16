# EYERIS Task 3.1.2 — IDRiD Segmentation Validation Protocol

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Modules:**
- [idrid_dataset.py](file:///e:/Minor%20project%20redesign/Eyeris/research/vision/segmentation/idrid_dataset.py)
- [idrid_patch_dataset.py](file:///e:/Minor%20project%20redesign/Eyeris/research/vision/segmentation/idrid_patch_dataset.py)

---

## 1. Dataset Split & Leakage Controls

1. **Official Split Preservation:**
   - **Training + Validation Pool (`a. Training Set`):** 54 images (`IDRiD_01`–`IDRiD_54`), deterministically split (`seed=42`, `val_fraction=0.2`) into **43 training** and **11 validation** images.
   - **Held-Out Test Set (`b. Testing Set`):** 27 images (`IDRiD_55`–`IDRiD_81`), strictly reserved for final evaluation only.
2. **Patient/Image-Level Split Limitation:**
   - IDRiD Part A (`81` images) does not publish explicit patient identifiers. Splitting at the image level assumes each image represents an independent eye/patient within Part A; this limitation must be disclosed in all downstream reports.
3. **Patch-Level Leakage Prevention:**
   - `build_idrid_split()` partitions image IDs *before* any patch extraction.
   - `IDRiDPatchDataset` forbids `split="test"` by default (`allow_test_for_eval=False`), raising `ValueError` if test images are requested for training or validation.
   - Parent image IDs across `train`, `val`, and `test` are verified disjoint (`intersection == empty`).

---

## 2. Patch Extraction & Native-Resolution Strategy

- **Why Native Resolution:** Downscaling `4288 x 2848` fundus images to `256 x 256` (~`16.75x` linear reduction) erases small microaneurysms and exudates (previously resulting in `0.0133` Mean Dice).
- **Training Strategy (`mode="lesion_aware"` or `"grid"`):**
  - Native-resolution crops (`patch_size=512` or `256`, `overlap=256` / `50%`) extracted solely from the 43 training images.
- **Validation / Test Aggregation (`generate_tile_grid` + `reconstruct_from_tiles`):**
  - Full `4288 x 2848` images are tiled deterministically with `50%` overlap (`stride = patch_size - overlap`), evaluated per tile, and averaged back into a full `(4, 2848, 4288)` probability map before computing image-level metrics.

---

## 3. Mask Encoding & Empty-Mask Handling

1. **Mask Format Normalization (`load_binary_mask`):**
   - **Palette (`P`) TIFFs (`362/363` masks):** Thresholded as `arr > 0` -> `{0.0, 1.0}` `float32`.
   - **RGBA TIFF (`IDRiD_81_EX.tif`):** Uses `rgb_fg & alpha_fg` (with fallback to `alpha_fg` only if RGB is uniformly zero and alpha varies). This preserves lesion pixels in `R=255` without letting the uniformly opaque alpha channel (`A=255`) turn the entire mask into foreground.
2. **Missing vs. Empty Masks:**
   - **Clinically absent / unannotated files** (e.g., `IDRiD_43_HE.tif`, 28 train `SE`, 13 test `SE`) are marked `mask_valid[c] = False` and **excluded** from both loss and evaluation denominators. They are never treated as negative ground truth.
   - **Empty patch crops** where `mask_valid[c] == True` but `gt_sum == 0` in a specific tile: if evaluated at the **full-image reconstructed level**, all annotated classes in `IDRiD_55`–`IDRiD_81` have `gt_sum > 0` (`MA: 27/27`, `HE: 27/27`, `EX: 27/27`, `SE: 14/27`). At patch level, empty-target tiles (`gt_sum == 0` and `pred_sum == 0`) must use smoothed/guarded denominators or dataset-level accumulation so `0/0` does not produce `NaN`.

---

## 4. Required Evaluation Metrics

Compute on **full-image reconstructed masks** across the 27 held-out test images (and 11 validation images during tuning), strictly over `mask_valid == True`:
- **Per-lesion Dice (F1) and IoU (Jaccard)** for `MA`, `HE`, `EX`, `SE` (both dataset-level micro-averaged and mean per-image).
- **Per-lesion Pixel Precision and Sensitivity (Recall)** + **AUPRC**.
- **Reproducibility:** Fixed `seed=42` for dataset splitting, `lesion_aware` crop sampling, and PyTorch/NumPy RNGs.
