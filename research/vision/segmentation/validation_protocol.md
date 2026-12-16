# EYERIS — Task 3.1: Reproducible Segmentation Validation Protocol

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Status:** Proposed Protocol (No training or production code modifications executed)

---

## 1. Objective

Establish a strictly reproducible, leak-free research validation protocol in an isolated research namespace (`research/vision/segmentation/`) to:
1. Eliminate the training-inference scale mismatch via tiled/sliding-window full-image evaluation.
2. Benchmark a simple baseline against patch-trained U-Net models (`base_channels=32`).
3. Measure true held-out performance on the **27 official IDRiD test images** (`IDRiD_55`–`IDRiD_81`), plus optional zero-shot external validation on **DDR**.

---

## 2. Dataset Splits & Leakage Controls

- **Training / Validation Split (IDRiD Part A Training Set, 54 images):**
  - Deterministic image-level split (`seed=42`, `val_fraction=0.2`): **43 training images**, **11 validation images**.
  - **Patch Extraction Rule:** Patches (`256x256` or `512x512` native crops) MUST be extracted strictly *after* the image-level train/val split so patches from the same fundus image never cross splits.
- **Held-Out Test Split (IDRiD Part A Testing Set, 27 images):**
  - `IDRiD_55` through `IDRiD_81` MUST NEVER be used for training, patch tuning, early stopping, or threshold selection.
  - **Evaluation Mode:** Held-out test evaluation MUST be performed on **full-resolution images via sliding-window / tiled inference** (not cherry-picked lesion-centered patches), so metrics reflect real screening conditions.

---

## 3. Architecture & Checkpoint Requirements

- **Model:** `UNet(in_channels=3, num_classes=4, base_channels=32, bilinear=True)` for GPU training (`RTX 4050 6 GB VRAM` compatible).
- **Checkpoint Self-Description:** Every saved checkpoint MUST store `model_config` (`in_channels`, `num_classes`, `base_channels`, `bilinear`, `classes`, `patch_size`, `normalization`) alongside `model_state_dict`, `epoch`, `val_metrics`, and `training_seed`.
- **Strict Loading:** Evaluation and inference loaders MUST read `base_channels` from checkpoint metadata (or explicit config) and enforce `load_state_dict(..., strict=True)`, failing closed (`UNAVAILABLE`) on any mismatch.

---

## 4. Preprocessing & Sliding-Window Inference Protocol

- **Training Preprocessing:**
  - Native-resolution `256x256` (or `512x512`) patches extracted from `4288x2848` IDRiD images (lesion-centered + random fundus background crops).
  - Synchronized geometric augmentations (random H-flip, V-flip, 90-deg rotations) + mild photometric jitter (brightness/contrast only on image, never masks).
  - ImageNet normalization: `mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`.
- **Full-Image Evaluation / Inference Preprocessing:**
  - **Sliding-Window Tiling:** Tile the native-resolution fundus image into `256x256` (or `512x512`) windows with `50%` overlap (`stride=128` or `256`), apply ImageNet normalization per tile, run U-Net forward pass, and blend overlapping probability maps using Gaussian or Hann window weighting to avoid tile-boundary seams.
  - **Retinal Masking:** Zero out predictions outside the retinal field-of-view mask to prevent false positives on black image borders.

---

## 5. Evaluation Metrics & Baseline Comparator

All metrics MUST be computed strictly over `mask_valid == True` channels on the **full-image reconstructed masks** of the 27 held-out IDRiD test images:

1. **Primary Overlap Metrics (Dataset-level AND Mean Per-Image with 95% Bootstrap CIs):**
   - **Dice Coefficient (F1)** per class (`MA`, `HE`, `EX`, `SE`) and `Macro Mean Dice`.
   - **Intersection over Union (IoU / Jaccard)** per class and `Macro Mean IoU`.
2. **Detection / Pixel-Level Metrics:**
   - **Precision**, **Recall (Sensitivity)**, and **AUPRC** (Area Under Precision-Recall Curve — critical because retinal lesions occupy `<1%` of fundus pixels).
3. **Image-Level Lesion Presence Screening (Derived Secondary Metric):**
   - Image-level sensitivity/specificity for detecting whether a class is present (`predicted_area > min_pixel_threshold` vs `gt_area > 0`).
4. **Simple Baseline Comparator:**
   - Compare U-Net against a classical **morphological / matched-filter + thresholding baseline** (e.g., green-channel CLAHE + top-hat/bottom-hat morphological filtering for red/bright lesions) on the same 27 test images to quantify actual learned gain.
5. **Qualitative Visualization:**
   - Save side-by-side full-image overlays (`Original | Ground Truth | Predicted Prob Heatmap | Binary Mask Error Map [TP=Green, FP=Red, FN=Blue]`) for at least 5 representative test images across DR severities.

---

## 6. Go / No-Go Criteria for Production Integration

Production integration of a trained U-Net checkpoint into `src/vision/segmentation/predict.py` should ONLY be approved if:
1. Full-image sliding-window inference is implemented and parity-tested.
2. Checkpoint metadata (`base_channels`, `patch_size`, `normalization`) is validated on `strict=True` load.
3. Held-out IDRiD 27-image test evaluation shows clear superiority over the classical baseline across `MA`, `HE`, `EX`, and `SE` with documented AUPRC and qualitative error analysis.
4. Fail-closed `UNAVAILABLE` behavior remains intact for missing or incompatible checkpoints.
