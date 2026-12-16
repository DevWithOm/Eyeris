# EYERIS IQA — Task 2.4.6: Frozen Zero-Shot External Validation on EyeQ

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**External Dataset:** EyeQ Test Cohort (`data/external/eyeq/images/`, `n = 16,249` images, `12,048` unique EyePACS patient IDs; `Good = 8,471`, `Usable = 4,558`, `Reject = 3,220`).  
**Evaluation Mode:** Strictly zero-shot. Frozen checkpoints, validation-fitted temperature scalers, and DeepDRiD-selected threshold policies were **never** retrained, recalibrated, or adjusted on EyeQ.

---

## 1. Frozen Checkpoints & Preprocessing Parity Verified

* **Primary Candidate — `EfficientNet-B0`:**
  * Checkpoint: `outputs/iqa_experiments/efficientnet_b0_224_b8/best_model.pt` (`16,322,278` B, SHA-256 `d5bda7b235e406e23f63984a2307e5fd34b68aceae4025b39f59342a94593bcc`)
  * Frozen Temperature: `T = 1.142054` (fitted on DeepDRiD validation only)
  * Frozen Policies: `binary_050` `(0.50, 0.50)`, `safety_far15_hfrr10` **`(0.43, 0.71)`**, `safety_far10_hfrr10` **`(0.43, 0.76)`**
* **Comparator — `MobileNetV3-Large`:**
  * Checkpoint: `outputs/iqa_experiments/mobilenet_v3_large_224_b8/best_model.pt` (`17,012,214` B, SHA-256 `099bacbeabe5c764eec6bd52c37218a1fa83bab14f715e7d94bd8f59042cffe8`)
  * Frozen Temperature: `T = 1.387711` (fitted on DeepDRiD validation only)
  * Frozen Policies: `binary_050` `(0.50, 0.50)`, `safety_far15_hfrr10` **`(0.37, 0.67)`**, `safety_far10_hfrr10` **`(0.37, 0.76)`**
* **Preprocessing Parity:** `RGB` conversion, `crop_borders = False`, deterministic `224 × 224` bilinear resize, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). Both CNNs executed over identical decoded batch tensors on CUDA (`batch_size = 64`), yielding mean latency **`2.51 ms/img`** (`EfficientNet-B0`) and **`1.57 ms/img`** (`MobileNetV3-Large`), vs **`265.13 ms/img`** for CPU OpenCV `assess_quality`.

---

## 2. Primary Three-Class Routing Results (`Good`, `Usable`, `Reject` Preserved)

See [`outputs/iqa_external/eyeq/eyeq_3x3_routing_matrices.png`](../../../outputs/iqa_external/eyeq/eyeq_3x3_routing_matrices.png).

| Model & Frozen Policy | EyeQ True Tier (`N`) | → `UNGRADABLE` | → `REVIEW_REQUIRED` | → `GRADABLE` |
| :--- | :--- | :---: | :---: | :---: |
| **EfficientNet-B0** `safety_far15_hfrr10 (0.43, 0.71)` | `Good` (8,471) | 146 (1.7%) | 3,317 (39.2%) | **5,008 (59.1%)** |
| | `Usable` (4,558) | 1,352 (29.7%) | **2,579 (56.6%)** | 627 (13.8%) |
| | `Reject` (3,220) | **2,534 (78.7%)** | 628 (19.5%) | **58 (1.8%)** |
| **EfficientNet-B0** `safety_far10_hfrr10 (0.43, 0.76)` | `Good` (8,471) | 146 (1.7%) | 4,932 (58.2%) | 3,393 (40.1%) |
| | `Usable` (4,558) | 1,352 (29.7%) | 2,942 (64.5%) | 264 (5.8%) |
| | `Reject` (3,220) | 2,534 (78.7%) | 652 (20.2%) | **34 (1.1%)** |
| **MobileNetV3-Large** `safety_far15_hfrr10 (0.37, 0.67)` | `Good` (8,471) | 163 (1.9%) | 2,313 (27.3%) | **5,995 (70.8%)** |
| | `Usable` (4,558) | 1,783 (39.1%) | **1,991 (43.7%)** | 784 (17.2%) |
| | `Reject` (3,220) | **2,550 (79.2%)** | 534 (16.6%) | **136 (4.2%)** |
| **OpenCV Heuristic** (`assess_quality`) | `Good` (8,471) | 902 (10.6%) | **5,633 (66.5%)** | 1,936 (22.9%) |
| | `Usable` (4,558) | 693 (15.2%) | **3,513 (77.1%)** | 352 (7.7%) |
| | `Reject` (3,220) | 1,056 (32.8%) | **2,011 (62.5%)** | 153 (4.8%) |

### Label Interpretation & Boundary Caution
EyeQ's `Usable` tier (`4,558` images; `28.05%` of test) contains mild degradation frames that remain gradable by EyeQ annotators, whereas DeepDRiD's binary `Overall quality` labels lack an explicit intermediate tier. Notably, without any EyeQ tuning, **EfficientNet-B0 `safety_far15_hfrr10` routes `56.6%` of EyeQ `Usable` frames into `REVIEW_REQUIRED`** while accepting only **`1.8%`** of `Reject` images. However, three-class routing alone does not establish clinical label equivalence between EyeQ and DeepDRiD; both binary formulations below must be interpreted separately.

---

## 3. Binary Evaluations (`Good + Usable vs Reject` & `Good vs Reject`)

Complete CSV table: [`eyeq_external_validation_summary.csv`](./eyeq_external_validation_summary.csv) and JSON [`outputs/iqa_external/eyeq/eyeq_external_validation_report.json`](../../../outputs/iqa_external/eyeq/eyeq_external_validation_report.json).

### 3.1 Evaluation A: `Good + Usable` (`13,029`) vs `Reject` (`3,220`) — `n = 16,249` (Prevalence `0.8018`)

| Model & Policy | FAR [95% CI] | Strict FRR [95% CI] | Hard FRR [95% CI] | Spec (Reject / Stop) | Review Rate [95% CI] | Coverage | Sel Acc [95% CI] | Sel Macro F1 | Gate Macro F1 | AUROC | AUPRC (Chance `0.8018`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Heuristic** | 0.0475 | 0.8244 | 0.1224 | 0.3280 / 0.9525 | 0.6866 | 0.3134 | 0.6567 | 0.6354 | 0.3280 | 0.7347 | 0.8975 |
| **MobileNetV3** `binary_050` | 0.1056 [0.095–0.117] | 0.2578 [0.249–0.266] | 0.2578 | 0.8944 / 0.8944 | 0.0000 | 1.0000 | 0.7724 [0.766–0.779] | 0.7242 | 0.7242 | 0.8969 | 0.9656 |
| **MobileNetV3** `safety_far15` | 0.0422 [0.035–0.049] | 0.4797 [0.470–0.489] | 0.1494 [0.143–0.156] | 0.7919 / 0.9578 | 0.2977 [0.290–0.305] | 0.7023 | 0.8175 [0.810–0.825] | 0.7885 | 0.5856 | 0.8969 | 0.9656 |
| **MobileNetV3** `safety_far10` | 0.0270 [0.021–0.033] | 0.6661 [0.657–0.675] | 0.1494 [0.143–0.156] | 0.7919 / 0.9730 | 0.4502 [0.442–0.458] | 0.5498 | 0.7724 [0.764–0.782] | 0.7628 | 0.4575 | 0.8969 | 0.9656 |
| **EfficientNet-B0** `binary_050` | 0.1401 [0.127–0.153] | **0.1756** [0.169–0.183] | 0.1756 | 0.8599 / 0.8599 | 0.0000 | 1.0000 | 0.8314 [0.826–0.838] | 0.7780 | **0.7780** | **0.9138** | **0.9739** |
| **EfficientNet-B0** **`safety_far15`** | **0.0180** [0.013–0.023] | 0.5675 [0.558–0.577] | **0.1150** [0.109–0.121] | 0.7870 / **0.9820** | 0.4015 [0.394–0.410] | 0.5985 | **0.8400** [0.832–0.848] | **0.8219** | 0.5305 | **0.9138** | **0.9739** |
| **EfficientNet-B0** `safety_far10` | **0.0106** [0.007–0.014] | 0.7193 [0.710–0.728] | **0.1150** [0.109–0.121] | 0.7870 / **0.9894** | 0.5247 [0.516–0.533] | 0.4753 | 0.8016 [0.793–0.811] | 0.7973 | 0.4206 | **0.9138** | **0.9739** |

### 3.2 Evaluation B: `Good` (`8,471`) vs `Reject` (`3,220`), Excluding `Usable` — `n = 11,691` (Prevalence `0.7246`)

| Model & Policy | FAR [95% CI] | Strict FRR [95% CI] | Hard FRR [95% CI] | Review Rate [95% CI] | Coverage | Sel Acc [95% CI] | Sel Macro F1 | Gate Macro F1 | AUROC | AUPRC (Chance `0.7246`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **OpenCV Heuristic** | 0.0475 | 0.7715 | 0.1065 | 0.6538 | 0.3462 | 0.7393 | 0.7264 | 0.4225 | 0.7822 | 0.8785 |
| **MobileNetV3** `binary_050` | 0.1056 [0.094–0.117] | 0.0706 [0.065–0.076] | 0.0706 | 0.0000 | 1.0000 | 0.9198 [0.915–0.925] | 0.9019 | 0.9019 | 0.9578 | 0.9744 |
| **MobileNetV3** `safety_far15` | 0.0422 [0.035–0.050] | 0.2923 [0.282–0.303] | 0.0192 [0.016–0.022] | 0.2435 [0.236–0.252] | 0.7565 | 0.9662 [0.962–0.970] | 0.9601 | 0.7618 | 0.9578 | 0.9744 |
| **EfficientNet-B0** `binary_050` | 0.1401 [0.128–0.153] | **0.0431** [0.039–0.048] | 0.0431 | 0.0000 | 1.0000 | 0.9302 [0.925–0.935] | 0.9118 | **0.9118** | **0.9659** | **0.9826** |
| **EfficientNet-B0** **`safety_far15`** | **0.0180** [0.013–0.023] | 0.4088 [0.397–0.421] | **0.0172** [0.015–0.020] | 0.3374 [0.327–0.347] | 0.6626 | **0.9737** [0.970–0.977] | **0.9707** | 0.6911 | **0.9659** | **0.9826** |
| **EfficientNet-B0** `safety_far10` | **0.0106** [0.007–0.014] | 0.5995 [0.588–0.612] | **0.0172** [0.015–0.020] | 0.4776 [0.467–0.488] | 0.5224 | 0.9705 [0.966–0.975] | 0.9699 | 0.5626 | **0.9659** | **0.9826** |

### 3.3 Out-of-Domain Probability Calibration Drift
* **Evaluation A (`n=16,249`):** EfficientNet-B0 `NLL = 0.4614` (`0.4465` raw), `Brier = 0.1440`, **`ECE = 0.2237`** (`0.2145` raw); MobileNetV3 `NLL = 0.5033`, `Brier = 0.1644`, **`ECE = 0.2479`**.
* **Evaluation B (`n=11,691`):** EfficientNet-B0 `NLL = 0.3577`, `Brier = 0.0987`, **`ECE = 0.2031`**; MobileNetV3 `NLL = 0.3399`, `Brier = 0.0945`, **`ECE = 0.1851`**.
* **Interpretation:** DeepDRiD-fitted temperature scaling does **not** remain well-calibrated on EyeQ due to strong prior-prevalence shift (`80.18%` gradable vs `45.0%` in DeepDRiD) and conservative confidence compression, shifting operating points leftward (very low `1.8%` FAR alongside higher `REVIEW_REQUIRED` deferral).

---

## 4. Duplicate-Cluster Sensitivity Analysis (`n = 16,159` vs `16,249`)

Using Union-Find over the `106` perceptual pairs (`123` images) from `eyeq_duplicate_audit.csv` reduces Evaluation A from `16,249` to `16,159` clusters (Evaluation B from `11,691` to `11,610`). Metrics are invariant within `<= 0.001`:
* **EfficientNet-B0 `safety_far15_hfrr10` (Eval A):** `FAR = 0.0180` (vs `0.0180`), `Strict FRR = 0.5684` (vs `0.5675`), `Hard FRR = 0.1157` (vs `0.1150`), `Review Rate = 0.4014` (vs `0.4015`), `Selective Acc = 0.8392` (vs `0.8400`).
* **MobileNetV3 `safety_far15_hfrr10` (Eval A):** `FAR = 0.0423` (vs `0.0422`), `Strict FRR = 0.4784` (vs `0.4797`), `Review Rate = 0.2964` (vs `0.2977`), `Selective Acc = 0.8178` (vs `0.8175`).

---

## 5. Subgroup Analysis (`EfficientNet-B0` `safety_far15_hfrr10`, Eval A)

* **By DR Grade (`0–4`):**
  * `DR 0`: `FAR = 0.0173`, `Hard FRR = 0.1192`, `Review = 0.4156`, `Sel Acc = 0.8297`
  * `DR 1`: `FAR = 0.0458`, `Hard FRR = 0.0803`, `Review = 0.3784`, `Sel Acc = 0.8769`
  * `DR 2`: `FAR = 0.0158`, `Hard FRR = 0.1041`, `Review = 0.3786`, `Sel Acc = 0.8631`
  * `DR 3`: `FAR = 0.0192`, `Hard FRR = 0.1308`, `Review = 0.3438`, `Sel Acc = 0.8401`
  * **`DR 4` (Proliferative):** `FAR = 0.0101`, **`Hard FRR = 0.2222`**, `Review = 0.2972`, `Sel Acc = 0.8351` — *notable finding: proliferative/severe pathology (`DR 4`) incurs ~`2×` higher hard-rejection rate than `DR 0–2`, requiring attention in downstream multi-dataset training or clinical override handling.*
* **By Eye Side:** `left` (`FAR = 0.0127`, `Sel Acc = 0.8237`, `Hard FRR = 0.1311`) vs `right` (`FAR = 0.0249`, `Sel Acc = 0.8560`, `Hard FRR = 0.0999`).
* **By Resolution Group:** `width >= 3800` achieves highest selective accuracy (`0.8905`, `FAR = 0.0133`, `Hard FRR = 0.0780`), outperforming `width 2600–3799` (`0.7853`, `Hard FRR = 0.1490`) and `width < 2600` (`0.7660`, `Hard FRR = 0.1795`).
* **By Blur Characteristic (`opencv_blur_score`):** `< 0.45` (`FAR = 0.0128`, `Hard FRR = 0.1366`, `Sel Acc = 0.8309`) vs `>= 0.45` (`FAR = 0.0342`, `Hard FRR = 0.0814`, `Sel Acc = 0.8591`).

---

## 6. Conclusions

1. **Strong Cross-Domain Discrimination Without Retuning:** Frozen **EfficientNet-B0** generalizes robustly to unseen US EyePACS/EyeQ desktop cameras (**`AUROC = 0.9138`** overall, **`0.9659`** on `Good vs Reject`), decisively outperforming both **MobileNetV3-Large** (`0.8969 / 0.9578`) and **OpenCV Heuristic** (`0.7347 / 0.7822`).
2. **Safe Reject Rejection:** Frozen `safety_far15_hfrr10` cuts false acceptance of EyeQ `Reject` images to **`1.80%`** (EfficientNet-B0) and **`4.22%`** (MobileNetV3-Large), while achieving **`97.37%` selective accuracy** (`97.07%` Macro F1) on clear `Good vs Reject` decisions.
3. **Identified Gaps Before Production Consideration:** (a) Out-of-domain probability calibration (`ECE ~ 0.22`) causes conservative `REVIEW_REQUIRED` over-triggering (`40.15%` overall, `39.16%` on `Good` frames) for `EfficientNet-B0`; (b) elevated `Hard FRR` on proliferative `DR 4` (`22.22%`) and lower-resolution cameras (`< 2600 px`, `17.95%`); and (c) handheld portable camera generalization (`mBRSET`) remains untested.
