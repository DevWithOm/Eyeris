# EYERIS — Task 3.1: U-Net Segmentation Audit

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Scope:** Strictly read-only audit of the existing U-Net retinal lesion segmentation pipeline (`src/vision/segmentation/`, `ai_models/segmentation/`, `scripts/train_segmentation.py`, `scripts/prepare_patches.py`, `integration/model_orchestrator.py`, `docs/segmentation_training_report.md`).

---

## 1. Executive Summary & Decision

**Overall Audit Verdict:** **CONDITIONAL GO (Research Validation Required Before Production Integration)**

The Task 1 safety hardening (`ae4d6eb`, `567bda3`) successfully eliminated the critical clinical hazard where missing weights caused `UNet` to run inference with random uninitialized weights. Production inference (`src/vision/segmentation/predict.py` and `integration/model_orchestrator.py`) now fails closed with `status="UNAVAILABLE"` when no valid checkpoint exists.

However, the existing segmentation pipeline is **not ready for production integration** and requires a dedicated, reproducible research validation cycle because:
1. **No trained checkpoint exists locally** (`outputs/segmentation/checkpoints/best_model.pth` is absent from the workspace and gitignored).
2. **Architecture configuration mismatch:** `SegmentationConfig` (`config.py` / `config.yaml`) defaults to `base_channels=16`, whereas the reported GPU model (`52.3 MB` in `docs/segmentation_training_report.md`) was trained with `base_channels=32`. Loading the 32-channel checkpoint with default config fails `strict=True` loading.
3. **Training-inference scale/domain mismatch:** The Phase 3 model was trained on `256x256` full-resolution lesion crops (`scripts/prepare_patches.py`), whereas `predict.py` downscales the entire fundus image (e.g., `4288x2848`) to `256x256` (`INTER_LINEAR`) instead of using tiled/sliding-window inference.
4. **Unverified held-out test performance:** The reported `0.4199` Mean Dice was measured on `135` lesion-centered validation patches, not on the `27` held-out IDRiD test images using full-image sliding-window reconstruction.

---

## 2. Architecture & Checkpoint Compatibility Audit

### 2.1 Model Architecture (`src/vision/segmentation/model.py`)
- **Class:** `UNet(in_channels=3, num_classes=4, base_channels=32, bilinear=True)`
- **Structure:** Standard 4-stage encoder-decoder U-Net (`DoubleConv`, `Down` with MaxPool2d(2), `Up` with `Bilinear` upsampling by default, `OutConv` 1x1 conv).
- **Channel Progression:**
  - `base_channels=16`: `16 -> 32 -> 64 -> 128 -> 128` (bottleneck with `bilinear=True`), ~`13.1 MB` checkpoint (`docs/segmentation_training_report.md`).
  - `base_channels=32`: `32 -> 64 -> 128 -> 256 -> 256` (bottleneck with `bilinear=True`), ~`52.3 MB` checkpoint (`docs/segmentation_training_report.md`).
- **Output Head:** Raw logits of shape `(B, 4, H, W)` corresponding to `("MA", "HE", "EX", "SE")`. Probabilities via `torch.sigmoid(logits)`.

### 2.2 `base_channels=32` vs `base_channels=16` Mismatch
- `src/vision/segmentation/model.py:91` sets the `UNet.__init__` default to `base_channels=32`.
- `src/vision/segmentation/config.py:29` and `src/vision/segmentation/config.yaml:12` set `base_channels: 16`.
- `scripts/train_segmentation.py:106-149` dynamically overrides `base_channels`:
  - When `torch.cuda.is_available()` is `True`: sets `base_channels=32`, `batch_size=16`, `epochs=25`.
  - When `torch.cuda.is_available()` is `False`: sets `base_channels=16`, `batch_size=8`, `epochs=12`.
- `src/vision/segmentation/predict.py:55-61` instantiates `UNet(..., base_channels=cfg.base_channels)` using `cfg = config or SegmentationConfig()` (`base_channels=16`) and loads with `strict=True`.
- **Impact:** Attempting to load a GPU-trained `32`-channel checkpoint with default `SegmentationConfig()` raises a `RuntimeError` inside `load_state_dict(..., strict=True)`, which `load_segmentation_model()` catches and converts to `status="unavailable (Checkpoint incompatible or corrupt: ...)"`.

### 2.3 Checkpoint Inventory
- **Expected default path:** `outputs/segmentation/checkpoints/best_model.pth` (`SegmentationConfig.checkpoint_dir`).
- **Workspace check:** Neither `outputs/segmentation/checkpoints/best_model.pth` nor any `.pth` segmentation weight file exists in the local repository (`outputs/` is gitignored; `artifacts/model_weights/` contains only the DR classifier `best_model.pth`).
- **Historical reference:** `docs/segmentation_training_report.md` references an external author machine path (`C:/Users/Sanmit/Desktop/eyeris/Eyeris/outputs/segmentation/checkpoints/best_model.pth`, `52.3 MB`).

---

## 3. Preprocessing, Scale, and Inference Audit

### 3.1 Training Preprocessing (`ai_models/segmentation/dataset.py`)
1. **Full-Image Mode (`IDRiDDataset` / `SynchronizedTransform`):**
   - Resizes entire image (`4288x2848`) to `img_size` (`256x256` in config, `512x512` default in class) using PIL `BILINEAR` and masks with `NEAREST`.
   - Applies random horizontal flip (`p=0.5`), vertical flip (`p=0.5`), 90-degree rotation (`p=0.5`).
   - Normalizes with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
2. **Patch Mode (`scripts/prepare_patches.py` + `IDRiDPatchDataset`):**
   - Extracts `256x256` crops directly from native `4288x2848` IDRiD images (up to 3 lesion-centered patches per present lesion class + 2 lesion-free fundus background patches per image).
   - Normalizes with ImageNet mean/std; applies random H-flip and V-flip during training.

### 3.2 Inference Preprocessing (`src/vision/segmentation/predict.py`)
- `preprocess_image_for_inference()` defaults `img_size=(512, 512)`, while `segment_lesions()` passes `cfg.img_size` (`(256, 256)`).
- Reads BGR image via OpenCV, converts to RGB, resizes the **entire image** directly to `(256, 256)` via `cv2.INTER_LINEAR`, scales to `[0, 1]`, and applies ImageNet normalization.
- **Critical Scale Mismatch:** A `4288x2848` fundus image resized to `256x256` undergoes a `~16.75x` linear downscale (`~280x` area reduction). Microaneurysms (typically 5–15 px in native resolution) shrink to sub-pixel size and vanish. Feeding downscaled full images into a model trained on native-resolution `256x256` patches guarantees severe scale/domain mismatch.

---

## 4. Investigation of Reported Dice = 0.0133 and Existing Metrics

### 4.1 Origin of `0.0133` Mean Dice
Per `docs/segmentation_training_report.md`:
- **Phase 1 (Full-Image Downscaled `256x256`, 16 ch, CPU, 6 epochs):** Achieved `Val Mean Dice = 0.0133` (`MA: 0.0001`, `EX: 0.0000`, `SE: 0.0128`, `HE: 0.0404`). This failure was directly caused by downscaling `4288x2848` images to `256x256`, destroying small lesions.
- **Phase 2 (Patch-Based `256x256`, 16 ch, CPU, 12 epochs):** Achieved `Val Mean Dice = 0.2476` on 135 validation patches.
- **Phase 3 (Patch-Based `256x256`, 32 ch, RTX 3050 GPU, 25 epochs):** Achieved `Val Mean Dice = 0.4199`, `Val Mean IoU = 0.2828` (`MA: 0.2649`, `HE: 0.4408`, `EX: 0.6776`, `SE: 0.2963`) on 135 validation patches.

### 4.2 Metric & Loss Implementation Audit (`losses.py`, `metrics.py`)
- **Masked Loss (`CombinedSegmentationLoss`):** Properly uses `mask_valid` `(B, C)` to zero out BCE and Soft Dice contributions for unannotated channels (e.g., `IDRiD_43` missing `HE`, 28/54 train images missing `SE`). Verified by `test_loss_masks_unannotated_channels`.
- **Metric Aggregation Caveat (`calculate_segmentation_metrics` in `metrics.py`):**
  - Accumulates `intersection`, `pred_sum`, and `target_sum` across all valid samples in the batch/dataset (dataset-level / micro-averaged Dice per class rather than mean of per-image Dice).
  - Divides `mean_dice` by `max(len(valid_class_dices), 1)` where classes with zero valid samples in an evaluation split are omitted from the mean.
  - Because `IDRiDPatchDataset` validation patches are lesion-centered (high foreground prevalence), patch-level Dice (`0.4199`) overestimates expected full-image Dice where background dominates.

---

## 5. Inference Failure Behavior & Test Verification

### 5.1 Fail-Closed Behavior (`src/vision/segmentation/predict.py` & `integration/model_orchestrator.py`)
- `load_segmentation_model()` checks `os.path.exists(ckpt_path)`, verifies checkpoint dict structure, loads `UNet` with `strict=True`, and catches all exceptions, returning `(None, "unavailable (...)")`.
- `segment_lesions()` immediately returns `status="UNAVAILABLE"`, `lesions_detected=None`, `lesion_detected=None`, `mask_path=None`, `overlay_path=None`, `lesion_areas=None`, `lesion_pixel_counts=None` when `model is None`.
- `integration/model_orchestrator.py:246-255` propagates `status="UNAVAILABLE"` and `None` fields cleanly.
- **Verified:** Random uninitialized weights **cannot** be used for inference through the public `segment_lesions()` or orchestrator paths.

### 5.2 Current Unit Test Execution
Executed `.\.venv\Scripts\python.exe -m pytest tests/unit/test_segmentation.py tests/unit/test_idrid_dataset.py -v`:
- **Result:** `13 passed, 7 skipped` (`test_segmentation.py`: 11/11 passed; `test_idrid_dataset.py`: 2 passed, 7 skipped because `data/raw/IDRiD` is not present locally).

---

## 6. Summary of Identified Gaps

| Issue | Severity | Status | Required Action |
| :--- | :--- | :--- | :--- |
| Missing segmentation checkpoint | High | Open (fails closed) | Re-acquire/train in isolated `research/vision/segmentation/` before integration |
| `base_channels` config (`16`) vs GPU training (`32`) | High | Open | Store `base_channels` in checkpoint metadata or align config explicitly |
| Full-image downscale inference vs patch training | Critical | Open | Implement tiled/sliding-window inference with overlap blending for full images |
| No held-out IDRiD test-set full-image evaluation | High | Open | Evaluate best checkpoint on all 27 held-out IDRiD test images (`IDRiD_55`–`81`) |
| Random-weight inference hazard | Critical | **Fixed (Task 1)** | Verified fail-closed in `predict.py` and `test_segmentation.py` |
