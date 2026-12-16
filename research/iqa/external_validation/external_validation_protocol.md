# EYERIS IQA — Task 2.4 External Validation Protocol (Frozen Checkpoints)

**Scope:** Zero-shot external generalization evaluation of the frozen Task 2.3.4 IQA candidates on approved external datasets (starting with **EyeQ Test Set**, followed by **mBRSET** once PhysioNet credentialed access clears).  
**Frozen Models Under Test:**
1. **Primary Candidate:** EfficientNet-B0 ([best_model.pt](file:///e:/Minor%20project%20redesign/Eyeris/outputs/iqa_experiments/efficientnet_b0_224_b8/best_model.pt), validation-fitted `T = 1.142054`).
2. **Secondary Comparator:** MobileNetV3-Large ([best_model.pt](file:///e:/Minor%20project%20redesign/Eyeris/outputs/iqa_experiments/mobilenet_v3_large_224_b8/best_model.pt), validation-fitted `T = 1.387711`).
3. **Legacy Production Reference (Baseline Only):** OpenCV Heuristic (`src.vision.quality.assess_quality`).

---

## 1. Non-Negotiable Protocol Rules

1. **Strict Zero-Shot Evaluation:** **Never** train, fine-tune, refit `TemperatureScaler`, or retune decision thresholds `(t_low, t_high)` on any external dataset.
2. **Strict Separation of Results:** Store all external outputs under dedicated directories (e.g., `outputs/iqa_external/<dataset_name>/`) and report internal DeepDRiD metrics (`evaluation n=400`, `n=399`) completely separate from external metrics.
3. **Dataset Governance:** Store raw datasets strictly under gitignored `data/external/<dataset_name>/`. Record exact dataset version, retrieval date, source URL, license, SHA-256 manifest, duplicate audit, and patient-disjoint checks before running inference.

---

## 2. Input Preprocessing (Identical to Training & Task 2.3.4)

Reused identically from `IQAResearchPredictor` (`research/iqa/inference.py` & `research/iqa/transforms.py`):
* Color conversion: `PIL.Image` `.convert("RGB")` (3 channels).
* **Retinal border cropping:** `crop_borders = False` (preserve bezel blackness and aperture clipping cues).
* Deterministic resize: `224 × 224` (`BILINEAR`). *(Note: if EyeQ's `EyeQ_process_main.py` applies destructive border cropping by default, test on original raw EyePACS frames resized cleanly via `build_eval_transforms` first — and optionally inspect EyeQ's preprocessed crop as an explicit ablation, never conflating the two.)*
* Normalization: ImageNet `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`.
* Batch evaluation: `torch.no_grad()`, deterministic inference, class index mapping `0 = UNGRADABLE`, `1 = GRADABLE`.
* Probabilities: compute raw softmax `P_raw(GRADABLE)` and frozen validation temperature-scaled `P_cal(GRADABLE) = softmax(logits / T_val)[1]`. Keep raw and calibrated metrics tracked separately.

---

## 3. Exact Label Mapping & Stratification Rules

### 3.1 EyeQ (`Label_EyeQ_test.csv` primary; audit `Label_EyeQ_train.csv` separately if needed)
* **Primary Binary Mapping (All Samples):**
  * `Reject (2)` → **`0 (UNGRADABLE)`**
  * `Good (0)` ∪ `Usable (1)` → **`1 (GRADABLE)`**
* **Mandatory Secondary Stratification (Required to Interpret `Usable` Shift):**
  * **Strict Clear-vs-Reject Subset:** Evaluate `Good (0) → 1` vs `Reject (2) → 0` (excluding borderline `Usable`) to isolate clean signal from inter-dataset borderline ambiguity.
  * **Per-Tier Outcome Table (`Good`, `Usable`, `Reject`):** Report the exact percentage of each EyeQ class routed into `UNGRADABLE`, `REVIEW_REQUIRED`, and `GRADABLE`. Specifically audit whether `Usable` frames primarily trigger `REVIEW_REQUIRED` rather than false `UNGRADABLE` rejections.

### 3.2 mBRSET (`labels_mbrset.csv`) — Co-Priority Mobile Camera Stress Test
* **Primary Binary Mapping:**
  * `final_quality == "No"` (0) → **`0 (UNGRADABLE)`**
  * `final_quality == "Yes"` (1) → **`1 (GRADABLE)`**
* **Mandatory Artifact & Severity Subgroups:**
  * Stratify performance across `final_artifacts == Yes` vs `No`, and ICDR DR grades (where available), to detect whether portable lens artifacts systematically elevate `FRR` or `FAR`.

### 3.3 BRSET / DRIMDB / OIA-DDR (If Subsequently Approved)
* **BRSET:** Only run after expert clinical verification of the composite rule `(focus == 1 AND illuminance == 1 AND image_field == 1 AND artifacts == 1) -> 1 else 0`, plus sensitivity analysis excluding framing-only flags (`image_field == 0` alone).
* **DRIMDB:** Report `Good (1)` vs `Bad (0)` separately from `Good (1)` vs `Bad + Outlier (0)` so non-retinal `Outlier` OOD rejection is not conflated with blur/illumination degradation.

---

## 4. Frozen Decision Thresholds (`P_cal(GRADABLE)` Primary Scale)

Evaluate every candidate external dataset using the exact **validation-frozen policies** selected on DeepDRiD validation (`n=400`) in Task 2.3.4 (`research/iqa/threshold_analysis.py`):

| Model | Frozen Policy | `(t_low, t_high)` Calibrated | Raw Equiv. | Policy Semantics (`p = P_cal(GRADABLE)`) |
| :--- | :--- | :---: | :---: | :--- |
| **EfficientNet-B0** (Primary) | `binary_default_050` | `(0.50, 0.50)` | `(0.5000, 0.5000)` | Untuned 2-state baseline comparator |
| **EfficientNet-B0** (Primary) | `binary_val_macro_f1` | `(0.55, 0.55)` | `(0.5570, 0.5570)` | Val-tuned binary cutoff comparator |
| **EfficientNet-B0** (Primary) | **`safety_far15_hfrr10`** | **`(0.43, 0.71)`** | `(0.4202, 0.7355)` | Primary 3-state balanced safety gate |
| **EfficientNet-B0** (Primary) | **`safety_far10_hfrr10`** | **`(0.43, 0.76)`** | `(0.4202, 0.7886)` | Strict 3-state safety gate |
| **MobileNetV3-Large** (Comp.) | `binary_default_050` | `(0.50, 0.50)` | `(0.5000, 0.5000)` | Untuned 2-state baseline comparator |
| **MobileNetV3-Large** (Comp.) | `binary_val_macro_f1` | `(0.42, 0.42)` | `(0.3899, 0.3899)` | Val-tuned binary cutoff comparator |
| **MobileNetV3-Large** (Comp.) | **`safety_far15_hfrr10`** | **`(0.37, 0.67)`** | `(0.3233, 0.7277)` | Primary 3-state balanced safety gate |
| **MobileNetV3-Large** (Comp.) | **`safety_far10_hfrr10`** | **`(0.37, 0.76)`** | `(0.3233, 0.8320)` | Strict 3-state safety gate |

*(Rule: `p < t_low` → `UNGRADABLE`; `t_low <= p < t_high` → `REVIEW_REQUIRED`; `p >= t_high` → `GRADABLE`.)*

---

## 5. Required Evaluation Metrics, Calibration, Confidence Intervals & Subgroup Analyses

Compute identically via `research.iqa.threshold_analysis.compute_three_state_metrics` and `compute_patient_clustered_bootstrap_cis`:

1. **Core 3-State Safety & Operational Rates (`2×3` Confusion Matrix `[GT0, GT1] × [UNGRADABLE, REVIEW_REQUIRED, GRADABLE]`):**
   * **FAR:** `count(GT=0 & Pred=GRADABLE) / count(GT=0)` (primary safety metric).
   * **Strict FRR:** `count(GT=1 & Pred in {UNGRADABLE, REVIEW_REQUIRED}) / count(GT=1)`.
   * **Hard-Reject FRR:** `count(GT=1 & Pred=UNGRADABLE) / count(GT=1)`.
   * **Sensitivity (Auto-Accept Gradable Recall):** `1 - Strict FRR = count(GT=1 & Pred=GRADABLE) / count(GT=1)`.
   * **Specificity (Auto-Reject & Automated-Stop):** Report both `Auto-Reject Ungradable Recall` (`count(GT=0 & Pred=UNGRADABLE) / count(GT=0)`) and `Automated-Stop Specificity` (`1 - FAR = count(GT=0 & Pred in {UNGRADABLE, REVIEW_REQUIRED}) / count(GT=0)`).
   * **Review Rate & Automatic Coverage:** `Review Rate = count(Pred=REVIEW_REQUIRED) / N` (plus GT0/GT1 breakdown); `Automatic Coverage = 1 - Review Rate`.
   * **Selective Accuracy & Macro F1:** Report both **Accuracy / Macro F1 on Automatically Classified Subset** (`UNGRADABLE ∪ GRADABLE`) and **Automated-Gate Accuracy / Macro F1** (`STOP` vs `GRADABLE`) across all `N`.
2. **Threshold-Independent Discrimination (Raw & Frozen Calibrated):**
   * **AUROC**, **AUPRC (`GRADABLE` positive + explicit chance prevalence baseline)**, and **AUPRC (`UNGRADABLE` positive + explicit chance prevalence)**.
3. **Out-of-Domain Calibration Diagnostics (No External Refitting!):**
   * Report **NLL**, **Brier Score**, and **10-bin ECE** for both `raw` probabilities and validation-fitted `temperature_scaled` probabilities to directly measure calibration drift under domain shift (e.g., if `T_val` degrades calibration under camera shift).
4. **Statistical Uncertainty:**
   * **Patient-Clustered Bootstrap 95% CIs (`n_bootstrap >= 2,000`):** Mandatory whenever `patient_id` is verified (EyeQ via EyePACS patient prefix; mBRSET via `patient_id`; BRSET via `patient_id`). If `patient_id` is absent (e.g. DRIMDB), explicitly flag CIs as unclustered / correlated-eye caution.
5. **Camera / Domain / Disease Subgroups (Metadata Permitting):**
   * EyeQ: `Good` vs `Usable` vs `Reject` breakdown + `DR_grade` strata (`0–4`) to confirm no systematic rejection bias on severe DR lesions (`DR 3–4`).
   * mBRSET: `Phelcom Eyer` handheld optics breakdown across `final_artifacts` (`Yes`/`No`) and ICDR `0–4`.
   * Duplicate check: run SHA-256 + central-ROI visual near-duplicate deduplication before final reporting (`official_full` vs `dedup`).

---

## 6. Success Criteria Before Any Future Production Integration Discussion

An external dataset experiment does **not** trigger automatic production integration; it informs a go/no-go decision on whether the `224×224` DeepDRiD-trained model is domain-robust or requires multi-dataset retraining / higher resolution (`>=384` / `512`). Key diagnostic checks:
1. Does **AUROC** remain consistent (`>= 0.78`) across unseen EyeQ desktop cameras and `Phelcom Eyer` portable mBRSET frames, or collapse under domain shift?
2. Does **Frozen `safety_far15_hfrr10` / `safety_far10_hfrr10`** keep **FAR well below the OpenCV baseline** while keeping **Hard-Reject FRR <= 0.15** and reasonable Review Rate (`<= 0.40`)?
3. Does **DR grade stratification** confirm that severe DR / proliferative lesions are **not** systematically misclassified as `UNGRADABLE`?
