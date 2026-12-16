# EYERIS IQA — Task 2.4.7: DeepDRiD vs EyeQ Generalization Analysis

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Analysis Mode:** Strictly read-only comparative synthesis across internal DeepDRiD evaluation (`n = 400`, `100` patients) and frozen zero-shot EyeQ external validation (`n = 16,249`, `12,048` EyePACS patient IDs). Zero retraining, recalibration, threshold tuning, or checkpoint/production changes were performed.

---

## 1. Verified Source Artifacts

All metrics and tables in this report were computed directly from unmodified source artifacts via [`research/iqa/generalization_analysis.py`](../generalization_analysis.py):
* DeepDRiD Task 2.3.4 frozen policy analysis: `outputs/iqa_experiments/threshold_analysis/task_2_3_4_report.json`
* DeepDRiD per-model evaluations: `outputs/iqa_experiments/efficientnet_b0_224_b8/evaluation_metrics.json` & `mobilenet_v3_large_224_b8/evaluation_metrics.json`
* OpenCV DeepDRiD baseline: `artifacts/evaluation/iqa_baseline/metrics.json`
* EyeQ Task 2.4.5 audit & duplicate clusters: [`eyeq_post_extraction_audit.md`](./eyeq_post_extraction_audit.md), [`eyeq_duplicate_audit.csv`](./eyeq_duplicate_audit.csv)
* EyeQ Task 2.4.6 external validation report & per-image CSVs: [`eyeq_external_validation_report.md`](./eyeq_external_validation_report.md), `outputs/iqa_external/eyeq/eyeq_external_validation_report.json`
* Generated synthesis tables & figures: [`cross_dataset_comparison.csv`](./cross_dataset_comparison.csv), [`calibration_drift_analysis.csv`](./calibration_drift_analysis.csv), and [`generalization_figures/`](./generalization_figures/) (`fig1`–`fig4`).

---

## 2. Cross-Dataset Comparison (DeepDRiD Eval vs EyeQ Eval A & Eval B)

**Critical Distinction:** DeepDRiD (`45.00%` gradable prevalence) uses a binary `Overall quality` (`0/1`) rubric across Chinese cohorts, whereas EyeQ (`n=16,249`) uses three tiers (`Good = 8,471`, `Usable = 4,558`, `Reject = 3,220`). Consequently, EyeQ Eval A (`Good+Usable vs Reject`, `80.18%` gradable) and Eval B (`Good vs Reject`, `72.46%` gradable) are reported **separately** and are **not** clinically equivalent to DeepDRiD's binary label.

| Dataset & Variant | Model & Frozen Policy | `AUROC` | `AUPRC` (`Chance`) | `FAR` [95% CI] | `Strict FRR` [95% CI] | `Hard FRR` | `Review Rate` | `Coverage` | `Sel Acc` | `Sel Macro F1` | `ECE_cal` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DeepDRiD** (`n=400`, prev `0.45`) | OpenCV Heuristic | 0.5302 | 0.4585 (`0.45`) | 0.6591 | 0.1778 | 0.0056 | 0.2625 | 0.7375 | 0.5051 | 0.3416 | — |
| | MobileNetV3 `binary_050` | 0.7946 | 0.7202 (`0.45`) | 0.2773 [0.206–0.352] | 0.2722 [0.192–0.356] | 0.2722 | 0.0000 | 1.0000 | 0.7250 | 0.7236 | 0.0519 |
| | MobileNetV3 `safety_far15` `(0.37, 0.67)` | 0.7946 | 0.7202 (`0.45`) | 0.1545 [0.098–0.213] | 0.4667 [0.376–0.563] | 0.1278 | 0.2825 | 0.7175 | 0.8014 | 0.7978 | 0.0519 |
| | EfficientNet `binary_050` | **0.8061** | **0.7430** (`0.45`) | 0.3636 [0.288–0.442] | **0.1833** [0.125–0.250] | 0.1833 | 0.0000 | 1.0000 | 0.7175 | 0.7174 | 0.0782 |
| | EfficientNet **`safety_far15`** `(0.43, 0.71)` | **0.8061** | **0.7430** (`0.45`) | 0.1727 [0.117–0.233] | 0.3889 [0.301–0.488] | **0.1167** | 0.2775 | 0.7225 | 0.7958 | 0.7956 | 0.0782 |
| **EyeQ Eval A** (`n=16,249`, `G+U vs R`, prev `0.80`) | OpenCV Heuristic | 0.7347 | 0.8975 (`0.80`) | 0.0475 | 0.8244 | 0.1224 | 0.6866 | 0.3134 | 0.6567 | 0.6354 | 0.2241 |
| | MobileNetV3 `binary_050` | 0.8969 | 0.9656 (`0.80`) | 0.1056 [0.095–0.117] | 0.2578 [0.249–0.266] | 0.2578 | 0.0000 | 1.0000 | 0.7724 | 0.7242 | 0.2479 |
| | MobileNetV3 `safety_far15` `(0.37, 0.67)` | 0.8969 | 0.9656 (`0.80`) | 0.0422 [0.035–0.049] | 0.4797 [0.470–0.489] | 0.1494 | 0.2977 | 0.7023 | 0.8175 | 0.7885 | 0.2479 |
| | EfficientNet `binary_050` | **0.9138** | **0.9739** (`0.80`) | 0.1401 [0.127–0.153] | **0.1756** [0.169–0.183] | 0.1756 | 0.0000 | 1.0000 | 0.8314 | 0.7780 | 0.2237 |
| | EfficientNet **`safety_far15`** `(0.43, 0.71)` | **0.9138** | **0.9739** (`0.80`) | **0.0180** [0.013–0.023] | 0.5675 [0.558–0.577] | **0.1150** | 0.4015 | 0.5985 | **0.8400** | **0.8219** | 0.2237 |
| **EyeQ Eval B** (`n=11,691`, `G vs R`, prev `0.72`) | OpenCV Heuristic | 0.7822 | 0.8785 (`0.72`) | 0.0475 | 0.7715 | 0.1065 | 0.6538 | 0.3462 | 0.7393 | 0.7264 | 0.1617 |
| | MobileNetV3 `safety_far15` `(0.37, 0.67)` | 0.9578 | 0.9744 (`0.72`) | 0.0422 [0.035–0.050] | 0.2923 [0.282–0.303] | 0.0192 | 0.2435 | 0.7565 | 0.9662 | 0.9601 | 0.1851 |
| | EfficientNet **`safety_far15`** `(0.43, 0.71)` | **0.9659** | **0.9826** (`0.72`) | **0.0180** [0.013–0.023] | 0.4088 [0.397–0.421] | **0.0172** | 0.3374 | 0.6626 | **0.9737** | **0.9707** | 0.2031 |

*(Full 21-row table including `safety_far10_hfrr10`, raw NLL/ECE, and `2×3` matrices in [`cross_dataset_comparison.csv`](./cross_dataset_comparison.csv) and Figure 1 in [`generalization_figures/fig1_cross_dataset_auroc_and_operating_shift.png`](./generalization_figures/fig1_cross_dataset_auroc_and_operating_shift.png).)*

---

## 3. Calibration Drift Analysis (`calibration_drift_analysis.csv` & Fig. 2)

A striking divergence occurs between **ranking discrimination** (which *improved* sharply on EyeQ: EfficientNet-B0 `AUROC 0.8061 → 0.9138 / 0.9659`) and **probability calibration** (which *degraded*: `ECE_cal 0.0782 → 0.2237` on EyeQ Eval A):

1. **Base-Rate / Prevalence Shift (`0.4500 → 0.8018`):**
   * On DeepDRiD Eval (`45.0%` gradable), EfficientNet-B0's mean `P_cal(GRADABLE)` is `0.5278` (bias `-0.0778`).
   * On EyeQ Eval A (`80.18%` gradable), EfficientNet-B0's mean `P_cal(GRADABLE)` rises only to `0.5781` (MobileNetV3: `0.5539`), leaving an empirical-minus-predicted gap of **`+0.2237`** (MobileNetV3: **`+0.2479`**). Every single reliability bin on EyeQ Eval A lies above the diagonal (`empirical_pos > mean_pred`), so `ECE == mean_bias` to 10 decimal places (`0.2237` / `0.2479`).
   * By Bayes' rule, shifting class prior from `0.45` to `0.8018` increases log-odds by `logit(0.8018) - logit(0.45) ≈ +1.60` logits; a frozen classifier trained at `~0.48` prior without prior-odds adjustment necessarily under-predicts `P(GRADABLE)` even while ranking `Good` above `Reject` cleanly!
2. **Effect of Frozen DeepDRiD Temperature (`T > 1`):**
   * `T = 1.1421` (EfficientNet) and `T = 1.3877` (MobileNetV3) were fitted on DeepDRiD validation to soften overconfident logits toward `0.50`. On EyeQ, pulling high-confidence `Good` probabilities down toward `0.50` worsens under-confidence (`ECE_cal = 0.2237 > ECE_raw = 0.2145` for EfficientNet; `0.2479 > 0.2329` for MobileNetV3).
3. **Operating-Point Consequence:** Because probabilities sit systematically lower than the `0.80` EyeQ base rate, frozen `t_high = 0.71` behaves much more conservatively on EyeQ (`FAR` drops `0.1727 → 0.0180`), while `REVIEW_REQUIRED` expands (`27.75% → 40.15%`).

---

## 4. EyeQ Three-Tier Analysis (`Good`, `Usable`, `Reject`, Fig. 3)

Evaluating EyeQ without collapsing `Usable` reveals how the 3-state policy behaves on borderline quality:
* **EfficientNet-B0 `safety_far15` `(0.43, 0.71)`:** Routes `59.1%` of `Good` to `GRADABLE` (`39.2%` `REVIEW`, only `1.7%` `UNGRADABLE`), routes **`56.6%` (`2,579/4,558`) of `Usable` into `REVIEW_REQUIRED`** (`29.7%` `UNGRADABLE`, `13.8%` `GRADABLE`), and catches `98.2%` of `Reject` (`78.7%` `UNGRADABLE` + `19.5%` `REVIEW`, only `1.8%` `GRADABLE`).
* **Why `Usable` Drives Binary A vs Binary B Gap:** Including `Usable` (`28.05%` of EyeQ) lowers EfficientNet `AUROC` from `0.9659` (`Good vs Reject`) to `0.9138` (`Good+Usable vs Reject`), raises `Hard FRR` from `1.72%` (`146/8,471`) to `11.50%` (`1,498/13,029`), and drops `Selective Acc` from `97.37%` to `84.00%`. Clearly, DeepDRiD's binary `0/1` training boundary classifies roughly `~30%` of EyeQ `Usable` frames as `UNGRADABLE` and `~57%` as uncertain (`REVIEW_REQUIRED`).

---

## 5. Subgroup & Duplicate Sensitivity Analysis (Figs. 3–4)

* **Investigating Elevated `Hard FRR` (`22.22%`) in `DR Grade 4`:**
  * Direct inspection of `predictions_efficientnet_b0.csv` on `DR = 4` (`397` images: `Good = 65`, `Usable = 133`, `Reject = 199`) shows **`0 / 65` (`0.00%`) of `Good` `DR 4` images were hard-rejected** (`< 0.43`).
  * All `44` hard rejections in `DR 4` occurred strictly inside **`Usable` `DR 4`** (`44 / 133 = 33.1%`), which constitutes **`67.2%` (`133/198`) of gradable `DR 4`** (vs `34.9%` in `DR 0`). Severe proliferative hemorrhage/scarring appears visually similar to blur/artifact degradation in EyeQ `Usable` frames.
* **Image Resolution (`width`):** `width >= 3800` achieves `89.05%` selective accuracy (`Hard FRR = 7.80%`, `FAR = 1.33%`), outperforming `2600–3799` (`78.53%`, `Hard FRR = 14.90%`) and `< 2600 px` (`76.60%`, `Hard FRR = 17.95%`).
* **Eye Laterality:** Minor asymmetry (`right` `Sel Acc = 85.60%`, `Hard FRR = 9.99%` vs `left` `82.37%`, `13.11%`).
* **Perceptual Duplicate Sensitivity (`106` pairs → `16,159` clusters vs `16,249`):** Every metric matches within `<= 0.001` (`FAR = 0.0180 vs 0.0180`, `Sel Acc = 0.8392 vs 0.8400`), confirming the `106` visual near-duplicate pairs do not distort results.

---

## 6. Statistical Interpretation & Generalization Limitations

* **Confidence Intervals Across Datasets:** On DeepDRiD (`n=400`, 100 patients), 95% CIs between EfficientNet-B0 and MobileNetV3 overlapped broadly (`AUROC 0.753–0.853` vs `0.740–0.846`; `safety_far15` `FAR 0.117–0.233` vs `0.098–0.213`). On EyeQ (`n=16,249`, 12,048 patient clusters), 95% CIs narrow to `±0.005–0.012`, cleanly separating EfficientNet-B0's lower `FAR` (`0.0180` [`0.013–0.023`] vs MobileNetV3 `0.0422` [`0.035–0.049`]) and higher `Selective Macro F1` (`0.8219` vs `0.7885`), while MobileNetV3 maintains higher `Coverage` (`0.7023` vs `0.5985`) under frozen thresholds.
* **Key Study Limitations:**
  1. **EyePACS Longitudinal Linkage:** Numeric prefixes verify max 2 eyes per ID, but repeat screening visits assigned separate upload IDs in EyePACS cannot be ruled out beyond the `106` perceptual pairs audited.
  2. **Dataset & Label Shift:** DeepDRiD (Chinese 45° desktop, `45%` gradable, binary) vs EyeQ (US EyePACS desktop, `80.2%` gradable, 3-tier `Good/Usable/Reject`) introduces prior shift and borderline `Usable` label mismatch.
  3. **Absence of Portable/Rural Indian Validation:** Both DeepDRiD and EyeQ use desktop CFP cameras; **neither tests handheld/smartphone optics (`mBRSET`) or prospective Indian rural clinic lighting/patient demographics**.
  4. **Retrospective Design:** Retrospective static benchmarks do not establish prospective workflow safety or clinical utility.

---

## 7. Evidence-Based Research Conclusions

1. **Does EfficientNet-B0 generalize better than MobileNetV3-Large?** Yes in discrimination (`AUROC 0.9138 vs 0.8969` Eval A; `0.9659 vs 0.9578` Eval B), `FAR` safety (`1.80% vs 4.22%` at `safety_far15`), `Hard FRR` (`11.50% vs 14.94%`), and `Selective Macro F1` (`0.8219 vs 0.7885`), at the trade-off of higher `REVIEW_REQUIRED` deferral (`40.15% vs 29.77%`).
2. **Does the OpenCV baseline remain competitive?** **No.** OpenCV falls far behind on discrimination (`AUROC 0.7347 vs 0.9138`), defers `68.66%` of all images (`66.5%` of `Good` frames!) to review, leaves only `31.34%` automated coverage with `65.67%` selective accuracy (`Gate Macro F1 = 0.3280`), and runs ~`105×` slower (`265.13 ms` CPU vs `2.51 ms` GPU batch).
3. **Which metrics deteriorate most on EyeQ?** **Probability calibration (`ECE_cal 0.0782 → 0.2237`) and `Strict FRR` / `Review Rate` (`27.75% → 40.15%`)**, driven by prior-prevalence shift (`0.45 → 0.80`) and `T > 1` under-confidence compression.
4. **Does the review pathway help manage uncertain cases?** **Yes** in research triage: `56.6%` of EyeQ's borderline `Usable` frames are captured inside `REVIEW_REQUIRED` rather than forced into binary mistakes, enabling `97.37%` accuracy on `Good vs Reject` automated calls and `1.80%` `FAR`.
5. **Which model should remain the primary research candidate, and why?** **EfficientNet-B0** remains the primary research candidate due to superior cross-domain ranking (`0.9138 / 0.9659` AUROC) and lowest ungradable false-acceptance (`1.80%` FAR) & gradable hard-rejection (`11.50%` / `1.72%` Hard FRR), while **MobileNetV3-Large** remains a useful lightweight comparator if review-rate budgets (`<= 30%`) are tight.
6. **What additional validation is necessary?**
   * **Handheld / LMIC Domain-Shift Validation:** External evaluation on **mBRSET** (`Phelcom Eyer` portable camera) once PhysioNet credentialing completes.
   * **Prospective Indian Rural Validation:** Clinic-collected prospective testing under real deployment lighting, operators, and cameras before any clinical readiness claim.
   * **Multi-Domain Calibration / Higher-Resolution Exploration:** Investigating prior-adjusted calibration and `>= 384 px` input resolution if `Usable` / `DR 4` deferral must be reduced.
