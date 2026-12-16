# EYERIS Task 3.1.4 — Stalled Training Recovery Report

**Date:** 2026-12-16  
**Branch:** `eyeris-v2`  
**Experiment:** `research_unet_512` (`outputs/research/segmentation/idrid/research_unet_512/`)

---

## 1. Preserved Artifacts & Epoch 12 Checkpoint Verification

All existing experiment outputs are intact and verified:

| Artifact | Status | Details |
| :--- | :--- | :--- |
| `best_model.pt` | **Verified & Preserved** | `40,308,116` bytes (`40.31 MB`), Epoch `12`, SHA-256: `f20b57bbf6aedd55d63d726d4ac3592bd830e30374ce6f1b9725fd01c0b3b0bd` |
| `dataset_manifest.json` | **Preserved** | Frozen `43` train / `11` val split (`seed=42`), `27` test images excluded |
| `experiment_config.yaml` | **Preserved** | Exact `research_unet_512` configuration |
| `stalled_run_epochs_01_13.log` | **Preserved** | Copied stdout log for Epochs 01–13 |

### Epoch 12 Best Validation Metrics (Full-Image Sliding Window, 11 Val Images)
- **`mean_dice`:** `0.3473` | **`mean_iou`:** `0.2231` | **`val_loss`:** `1.5609`
- **Per-class Dice:** `MA = 0.2927`, `HE = 0.1770`, `EX = 0.6158`, `SE = 0.3036` (`valid_count_SE = 5`, `missing_mask_count_SE = 6`)

---

## 2. Step 2 — Process Termination Status

- Initial graceful interrupt (`signal.CTRL_C_EVENT`) failed to terminate PID `23788` immediately.
- Prior to executing `Stop-Process -Id 23788 -Force`, the server restart terminated all background processes; `Get-CimInstance Win32_Process -Filter "ProcessId = 23788"` and `Get-Process -Name python` confirmed **PID `23788` has exited** and no Python training processes remain running.
- Post-exit `best_model.pt` SHA-256 re-verified unchanged: `f20b57bbf6aedd55d63d726d4ac3592bd830e30374ce6f1b9725fd01c0b3b0bd`.

---

## 3. Step 3 — Recovery & Resume Capability Inspection

Inspected `research/vision/segmentation/train.py` and `best_model.pt` keys (`['epoch', 'extra_metadata', 'model_config', 'model_state_dict', 'optimizer_state_dict', 'val_metrics']`):

| State Component | Saved in `best_model.pt`? | Notes |
| :--- | :---: | :--- |
| `epoch` | **Yes (`12`)** | Exact best epoch recorded |
| `model_state_dict` & `model_config` | **Yes** | Verified readable (`strict=True` compatible) |
| `optimizer_state_dict` | **Yes** | AdamW state preserved at Epoch 12 |
| LR Scheduler state | **N/A** | No LR scheduler used in `train.py` |
| AMP `GradScaler` state | **No** | Not saved in `best_model.pt` |
| `history` / `no_improve` counter | **No** | `training_history.json` is written only on loop completion; Epochs 01–13 stdout is preserved in `stalled_run_epochs_01_13.log` |

- **Current `train.py` Resume Support:** **Not supported** (`train.py` currently refuses to overwrite an existing `best_model.pt` and has no `--resume` flag).
- **Resumability Assessment:** Resuming from Epoch 12 (`best_val_dice = 0.3473`) is technically feasible by adding an explicit `--resume` flag to `train.py` (loading `model_state_dict`, `optimizer_state_dict`, and starting from Epoch 13 with a fresh `GradScaler`), without modifying the existing Epoch 12 `best_model.pt` unless improved.

---

## 4. Step 4 — GPU Diagnostics (RTX 4050)

### 4.1 Before PID 23788 Exited (Stalled State)
- **`nvidia-smi`:** Failed (`Unable to determine the device handle for GPU0000:01:00.0: Unknown Error`).
- **`.venv` PyTorch CUDA check:** `CUDA_AVAILABLE: False` (`cudaGetDeviceCount()` failed with `Error 1: invalid argument`).

### 4.2 After PID 23788 Exited (Recovered State)
- **`nvidia-smi`:** `NVIDIA GeForce RTX 4050 Laptop GPU, 0 %, 0 MiB, 6141 MiB, 56` (exit code 0).
- **`.venv` PyTorch CUDA check:**
  - `CUDA_AVAILABLE: True`
  - `DEVICE_NAME: NVIDIA GeForce RTX 4050 Laptop GPU`
  - `CUDA_VERSION: 12.4`
  - `CUDA_TENSOR_OP_OK: True` (`ALLOCATED_MB: 10.12` on `512x512` matmul)
- **Verdict:** **RTX 4050 has fully recovered** and is functioning normally.

---

## 5. Recommended Next Steps (Awaiting Approval)

1. Decide whether to add explicit `--resume` support to `research/vision/segmentation/train.py` so `research_unet_512` can continue from Epoch `12` (`best_val_dice = 0.3473`) without discarding Epochs 01–12.
2. Optionally cache decoded training/validation tensors or crop tiles once in memory/disk so each epoch runs faster and avoids 2+ hour total runtime.
