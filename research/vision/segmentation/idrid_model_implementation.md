# EYERIS Task 3.1.3 — Research Segmentation Model Implementation

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Status:** Implemented & Unit-Tested (Training NOT started; held-out test set untouched)

---

## 1. Architecture & Loss Design

- **Model (`ResearchUNet` in [model.py](file:///e:/Minor%20project%20redesign/Eyeris/research/vision/segmentation/model.py)):**
  - Configurable 4-stage encoder-decoder U-Net (`in_channels=3`, `num_classes=4`, `base_channels=32`, `bilinear=True`, optional `dropout`) outputting 4 independent channels: `MA`, `HE`, `EX`, `SE`.
  - Self-describing checkpoints (`save_research_checkpoint` / `load_research_checkpoint`) enforce `strict=True` and verify `model_config` compatibility on load.
- **Loss (`ResearchSegmentationLoss`):**
  - **Primary Loss (`bce_dice`):** `MaskedBCELoss` + `MaskedSoftDiceLoss` (`alpha=1.0`, `beta=2.0`).
  - **Optional Experimental Loss (`focal_dice`):** `MaskedFocalLoss` + `MaskedSoftDiceLoss`.
  - **FP32 Precision & `pos_weight`:** All loss computations cast logits and targets to `float32` for AMP stability. Optional `pos_weight` is reshaped to `(1, C, 1, 1)` so PyTorch `binary_cross_entropy_with_logits` broadcasts across channels rather than width.

---

## 2. Missing Masks vs. Valid Empty Masks

- **Missing Masks (`mask_valid[b, c] == False`):** Excluded from both loss denominators and evaluation metrics (e.g., `IDRiD_43` `HE`, `28` train / `13` test `SE`). Gradients on missing channels are strictly `0.0`.
- **Valid Empty Masks (`mask_valid[b, c] == True` and `target.sum() == 0`):**
  - **Included** in both loss and evaluation metrics.
  - In `SoftDiceLoss` (`smooth=1.0`), empty targets with `p -> 0` yield `loss -> 0`, while false-positive predictions incur penalty.
  - In `compute_segmentation_metrics()` ([evaluate.py](file:///e:/Minor%20project%20redesign/Eyeris/research/vision/segmentation/evaluate.py)): if `target_sum == 0` and `pred_sum == 0` across valid samples, `Dice = IoU = Precision = Recall = 1.0`; if `pred_sum > 0` on an empty target, `Dice = IoU = Precision = 0.0`.

---

## 3. Baseline Reproducibility Audit

| Aspect | Original Baseline ([scripts/train_segmentation.py](file:///e:/Minor%20project%20redesign/Eyeris/scripts/train_segmentation.py)) | Research Pipeline Status |
| :--- | :--- | :--- |
| **Checkpoint** | `outputs/segmentation/checkpoints/best_model.pth` (`52.3 MB`, external machine) | **Absent** locally (not committed) |
| **Patch Cache** | `data/processed/IDRiD_patches/metadata.json` (`533` train / `135` val patches) | **Absent** locally |
| **Hyperparameters** | `UNet(base_channels=32)`, `256x256` lesion-aware patches, `batch_size=16`, `epochs=25`, `lr=3e-4`, `AdamW`, `BCE+2*Dice` | **Audited & preserved** in `reconstructed_baseline_256` ([config.yaml](file:///e:/Minor%20project%20redesign/Eyeris/research/vision/segmentation/config.yaml)) |
| **Classification** | **Reconstructed Baseline** (cannot bit-for-bit reload missing checkpoint; must be retrained and evaluated under the same 11-image sliding-window validation protocol) | Enforced in `config.yaml` & `train.py` |

---

## 4. Training Safeguards & Test-Set Isolation

- **Frozen 43/11 Split (`seed=42`):** Persisted with exact `train_image_ids` and `val_image_ids` in `outputs/research/segmentation/idrid/<experiment>/dataset_manifest.json`.
- **Test-Set Isolation:** `train.py` never opens `split="test"`; `evaluate.py` defaults to `split="val"` and blocks `split="test"` unless `--allow-test-eval` (`allow_test_eval=True`) is explicitly passed.
- **Output Isolation:** `_validate_output_root()` enforces all artifacts remain under `outputs/research/segmentation/idrid/`.
