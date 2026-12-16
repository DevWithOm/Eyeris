"""
Validation-only two-threshold abstention and operating-point analysis for Task 2.3.4.

Strict governance:
- Thresholds (`ungradable_upper_prob`, `gradable_lower_prob`) are selected strictly on
  `split == "validation"` predictions and frozen prior to one-time evaluation on the
  held-out `evaluation` split.
- Checkpoints (`best_model.pt`), dataset labels, production IQA (`src/vision/quality.py`),
  and DR screening/referral pipelines are never modified.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from research.iqa.dataset import IQA_CLASS_NAMES
from research.iqa.inference import IQAResearchPredictor
from research.iqa.metrics import _prf, _safe_div, compute_brier_score, compute_ece


THREE_STATE_LABELS = ("UNGRADABLE", "REVIEW_REQUIRED", "GRADABLE")


@dataclass(frozen=True)
class ThresholdPolicySpec:
    """Explicit named threshold policy selected exclusively on validation data."""

    policy_name: str
    description: str
    objective_type: str  # "fixed" | "single_threshold_macro_f1" | "constrained_max_coverage" | "cost_weighted_risk"
    ungradable_upper_prob: float | None = None
    gradable_lower_prob: float | None = None
    max_far: float | None = None
    max_hard_reject_frr: float | None = None
    min_coverage: float = 0.40
    cost_weights: tuple[float, float, float] | None = None  # (w_far_fp, w_hard_fn, w_review)


def verify_experiment_bundle(
    experiment_dir: str | Path,
    manifest_path: str | Path = "data/manifests/iqa/deepdrid_manifest.csv",
    device: str = "cpu",
    checkpoint_spot_check_n: int = 10,
) -> dict[str, Any]:
    """
    Load `best_model.pt`, verify class ordering, strict state dict loading, validation-only
    calibration metadata, and cross-check saved `validation_predictions.csv` /
    `evaluation_predictions.csv` probabilities against live checkpoint inference.
    """
    exp_dir = Path(experiment_dir)
    ckpt_path = exp_dir / "best_model.pt"
    val_csv = exp_dir / "validation_predictions.csv"
    eval_csv = exp_dir / "evaluation_predictions.csv"
    for req in (ckpt_path, val_csv, eval_csv):
        if not req.is_file():
            raise FileNotFoundError(f"Required experiment artifact missing: {req}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = payload.get("class_names")
    if class_names != IQA_CLASS_NAMES and class_names != {str(k): v for k, v in IQA_CLASS_NAMES.items()}:
        raise ValueError(f"Unexpected class ordering in {ckpt_path}: {class_names!r}")

    cal = payload.get("calibration") or {}
    if not cal.get("is_fitted") or cal.get("fitted_split") != "validation":
        raise ValueError(
            f"Checkpoint {ckpt_path} calibration must be fitted strictly on validation, got: {cal!r}"
        )
    temp = float(cal["temperature"])
    if temp <= 0.0:
        raise ValueError(f"Invalid positive temperature required, got {temp}")

    # Load predictor (strict=True inside IQAResearchPredictor) to verify state_dict compatibility
    predictor = IQAResearchPredictor(ckpt_path, device=device)

    val_df = pd.read_csv(val_csv)
    eval_df = pd.read_csv(eval_csv)
    if not (val_df["split"] == "validation").all():
        raise ValueError(f"{val_csv} contains non-validation records")
    if not (eval_df["split"] == "evaluation").all():
        raise ValueError(f"{eval_csv} contains non-evaluation records")

    # Verify softmax probability normalization
    raw_sum_err = float(
        max(
            np.max(np.abs(val_df["prob_ungradable_raw"] + val_df["prob_gradable_raw"] - 1.0)),
            np.max(np.abs(eval_df["prob_ungradable_raw"] + eval_df["prob_gradable_raw"] - 1.0)),
        )
    )
    cal_sum_err = float(
        max(
            np.max(np.abs(val_df["prob_ungradable_calibrated"] + val_df["prob_gradable_calibrated"] - 1.0)),
            np.max(np.abs(eval_df["prob_ungradable_calibrated"] + eval_df["prob_gradable_calibrated"] - 1.0)),
        )
    )

    # Verify exact mathematical mapping between prob_gradable_raw and prob_gradable_calibrated via temperature T
    eps = 1e-7
    p_raw_all = np.clip(
        np.concatenate([val_df["prob_gradable_raw"].to_numpy(), eval_df["prob_gradable_raw"].to_numpy()]),
        eps,
        1.0 - eps,
    )
    p_cal_all = np.concatenate(
        [val_df["prob_gradable_calibrated"].to_numpy(), eval_df["prob_gradable_calibrated"].to_numpy()]
    )
    logit_raw = np.log(p_raw_all / (1.0 - p_raw_all))
    recomputed_cal = 1.0 / (1.0 + np.exp(-logit_raw / temp))
    max_temp_formula_diff = float(np.max(np.abs(recomputed_cal - p_cal_all)))

    # Spot-check live checkpoint inference against saved CSV rows
    max_live_spot_diff: float | None = None
    spot_checked = 0
    manifest_p = Path(manifest_path)
    if checkpoint_spot_check_n > 0 and manifest_p.is_file():
        m_df = pd.read_csv(manifest_p)
        path_map = dict(zip(m_df["sample_id"], m_df["image_path"]))
        combined = pd.concat([val_df.head(checkpoint_spot_check_n // 2), eval_df.head(checkpoint_spot_check_n - checkpoint_spot_check_n // 2)])
        diffs: list[float] = []
        for _, row in combined.iterrows():
            img_p = path_map.get(row["sample_id"])
            if img_p and Path(img_p).is_file():
                out = predictor.predict_image(img_p)
                diffs.append(abs(float(out["calibrated_probabilities"]["GRADABLE"]) - float(row["prob_gradable_calibrated"])))
                spot_checked += 1
        if diffs:
            max_live_spot_diff = float(max(diffs))

    val_auroc_raw = float(roc_auc_score(val_df["gt_overall_quality"], val_df["prob_gradable_raw"]))
    val_auroc_cal = float(roc_auc_score(val_df["gt_overall_quality"], val_df["prob_gradable_calibrated"]))
    eval_auroc_raw = float(roc_auc_score(eval_df["gt_overall_quality"], eval_df["prob_gradable_raw"]))
    eval_auroc_cal = float(roc_auc_score(eval_df["gt_overall_quality"], eval_df["prob_gradable_calibrated"]))

    return {
        "experiment_dir": str(exp_dir),
        "checkpoint_path": str(ckpt_path),
        "architecture": str(payload.get("architecture")),
        "best_epoch": int(payload.get("best_epoch", -1)),
        "class_names_verified": {int(k): str(v) for k, v in IQA_CLASS_NAMES.items()},
        "calibration": {
            "method": str(cal.get("method")),
            "is_fitted": bool(cal.get("is_fitted")),
            "fitted_split": str(cal.get("fitted_split")),
            "temperature": temp,
            "val_nll_before": float(cal.get("val_nll_before", 0.0)),
            "val_nll_after": float(cal.get("val_nll_after", 0.0)),
            "max_prob_sum_error": max(raw_sum_err, cal_sum_err),
            "max_temperature_formula_diff": max_temp_formula_diff,
            "spot_checked_samples": spot_checked,
            "max_live_checkpoint_vs_csv_diff": max_live_spot_diff,
            "validation_nll_from_csv": float(
                compute_nll(val_df["gt_overall_quality"].to_numpy(), val_df["prob_gradable_calibrated"].to_numpy())
            ),
            "validation_ece_raw": float(
                compute_ece(val_df["gt_overall_quality"].to_numpy(), val_df["prob_gradable_raw"].to_numpy())
            ),
            "validation_ece_cal": float(
                compute_ece(val_df["gt_overall_quality"].to_numpy(), val_df["prob_gradable_calibrated"].to_numpy())
            ),
            "evaluation_ece_raw": float(
                compute_ece(eval_df["gt_overall_quality"].to_numpy(), eval_df["prob_gradable_raw"].to_numpy())
            ),
            "evaluation_ece_cal": float(
                compute_ece(eval_df["gt_overall_quality"].to_numpy(), eval_df["prob_gradable_calibrated"].to_numpy())
            ),
            "auroc_rank_preserved_val": abs(val_auroc_raw - val_auroc_cal) < 1e-6,
            "auroc_rank_preserved_eval": abs(eval_auroc_raw - eval_auroc_cal) < 1e-6,
        },
        "validation_counts": {
            "n_images": int(len(val_df)),
            "n_patients": int(val_df["patient_id"].nunique()),
            "gt_0": int((val_df["gt_overall_quality"] == 0).sum()),
            "gt_1": int((val_df["gt_overall_quality"] == 1).sum()),
        },
        "evaluation_counts": {
            "n_images": int(len(eval_df)),
            "n_patients": int(eval_df["patient_id"].nunique()),
            "gt_0": int((eval_df["gt_overall_quality"] == 0).sum()),
            "gt_1": int((eval_df["gt_overall_quality"] == 1).sum()),
        },
        "_val_df": val_df,
        "_eval_df": eval_df,
    }


def compute_nll(y_true: np.ndarray, probs: np.ndarray) -> float:
    clipped = np.clip(probs, 1e-7, 1.0 - 1e-7)
    return float(-np.mean(y_true * np.log(clipped) + (1 - y_true) * np.log(1.0 - clipped)))


def calibrated_to_raw_threshold(prob_cal: float, temperature: float) -> float:
    """Convert calibrated threshold back to monotonic raw softmax probability equivalent."""
    p = float(np.clip(prob_cal, 1e-7, 1.0 - 1e-7))
    logit_cal = float(np.log(p / (1.0 - p)))
    logit_raw = temperature * logit_cal
    return float(1.0 / (1.0 + np.exp(-logit_raw)))


def classify_three_state(
    probs_gradable: np.ndarray,
    ungradable_upper_prob: float,
    gradable_lower_prob: float,
) -> np.ndarray:
    """
    Map continuous `P(GRADABLE)` into integer codes:
    - 0 (`UNGRADABLE`): `p < ungradable_upper_prob`
    - 1 (`REVIEW_REQUIRED`): `ungradable_upper_prob <= p < gradable_lower_prob`
    - 2 (`GRADABLE`): `p >= gradable_lower_prob`
    """
    if not (0.0 <= ungradable_upper_prob <= gradable_lower_prob <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0 <= {ungradable_upper_prob} <= {gradable_lower_prob} <= 1"
        )
    out = np.ones(len(probs_gradable), dtype=np.int64)
    out[probs_gradable < ungradable_upper_prob] = 0
    out[probs_gradable >= gradable_lower_prob] = 2
    return out


def compute_three_state_metrics(
    y_true: Sequence[int] | np.ndarray,
    probs_gradable: Sequence[float] | np.ndarray,
    ungradable_upper_prob: float,
    gradable_lower_prob: float,
    include_ranking: bool = True,
) -> dict[str, Any]:
    """
    Compute complete 3-state abstention and automated-gate metrics.

    Note on the two complementary F1 / Accuracy summaries reported:
    1. Automated-subset metrics (`accuracy_on_automated`, `automated_subset_macro_f1`):
       Evaluated strictly on the non-abstained samples (`UNGRADABLE` and `GRADABLE`),
       i.e. images on which the system issues an automated decision without human review.
    2. Automated-gate metrics (`accuracy_automated_gate`, `automated_gate_macro_f1`):
       Evaluated over all N images by grouping `STOP = UNGRADABLE union REVIEW_REQUIRED`
       vs `ACCEPT = GRADABLE`, directly comparable to the Task 2.2 OpenCV baseline gate.
    """
    ys = np.asarray(y_true, dtype=np.int64)
    ps = np.asarray(probs_gradable, dtype=np.float64)
    n = int(len(ys))
    if n == 0:
        raise ValueError("Cannot compute metrics on empty array")
    if len(ps) != n:
        raise ValueError(f"Length mismatch: y_true={n} vs probs={len(ps)}")

    states = classify_three_state(ps, ungradable_upper_prob, gradable_lower_prob)

    n0_ungrad = int(np.sum((ys == 0) & (states == 0)))
    n0_rev = int(np.sum((ys == 0) & (states == 1)))
    n0_grad = int(np.sum((ys == 0) & (states == 2)))

    n1_ungrad = int(np.sum((ys == 1) & (states == 0)))
    n1_rev = int(np.sum((ys == 1) & (states == 1)))
    n1_grad = int(np.sum((ys == 1) & (states == 2)))

    n0 = n0_ungrad + n0_rev + n0_grad
    n1 = n1_ungrad + n1_rev + n1_grad
    rev_total = n0_rev + n1_rev
    auto_total = n - rev_total

    far = _safe_div(n0_grad, n0)
    strict_frr = _safe_div(n1_ungrad + n1_rev, n1)
    hard_reject_frr = _safe_div(n1_ungrad, n1)
    gradable_auto_sens = _safe_div(n1_grad, n1)
    ungradable_auto_spec = _safe_div(n0_ungrad, n0)
    ungradable_stop_spec = _safe_div(n0_ungrad + n0_rev, n0)

    review_rate = _safe_div(rev_total, n)
    review_rate_gt0 = _safe_div(n0_rev, n0)
    review_rate_gt1 = _safe_div(n1_rev, n1)
    automatic_coverage = _safe_div(auto_total, n)

    # Selective performance on automatically classified images (UNGRADABLE or GRADABLE only)
    sel_acc = _safe_div(n0_ungrad + n1_grad, auto_total)
    _, _, sel_f1_0 = _prf(tp=n0_ungrad, fp=n1_ungrad, fn=n0_grad)
    _, _, sel_f1_1 = _prf(tp=n1_grad, fp=n0_grad, fn=n1_ungrad)
    if sel_f1_0 is not None and sel_f1_1 is not None:
        sel_macro_f1: float | None = 0.5 * (sel_f1_0 + sel_f1_1)
    else:
        sel_macro_f1 = None

    # Full-cohort automated gate (STOP = UNGRADABLE U REVIEW_REQUIRED vs ACCEPT = GRADABLE)
    gate_acc = _safe_div(n0_ungrad + n0_rev + n1_grad, n)
    gate_prec_0, gate_rec_0, gate_f1_0 = _prf(tp=n0_ungrad + n0_rev, fp=n1_ungrad + n1_rev, fn=n0_grad)
    gate_prec_1, gate_rec_1, gate_f1_1 = _prf(tp=n1_grad, fp=n0_grad, fn=n1_ungrad + n1_rev)
    gate_macro_f1 = (
        0.5 * (gate_f1_0 + gate_f1_1) if (gate_f1_0 is not None and gate_f1_1 is not None) else None
    )

    out: dict[str, Any] = {
        "n_samples": n,
        "gt_distribution": {"gt_0_ungradable": n0, "gt_1_gradable": n1},
        "thresholds": {
            "ungradable_upper_prob": float(ungradable_upper_prob),
            "gradable_lower_prob": float(gradable_lower_prob),
            "review_band_width": round(float(gradable_lower_prob - ungradable_upper_prob), 4),
        },
        "counts_2x3": {
            "rows": ["GT_0_UNGRADABLE", "GT_1_GRADABLE"],
            "cols": ["UNGRADABLE", "REVIEW_REQUIRED", "GRADABLE"],
            "matrix": [
                [n0_ungrad, n0_rev, n0_grad],
                [n1_ungrad, n1_rev, n1_grad],
            ],
        },
        "rates": {
            "far": far,
            "strict_frr": strict_frr,
            "hard_reject_frr": hard_reject_frr,
            "gradable_auto_accept_sensitivity": gradable_auto_sens,
            "ungradable_auto_reject_specificity": ungradable_auto_spec,
            "ungradable_stop_specificity": ungradable_stop_spec,
            "review_rate": review_rate,
            "review_rate_gt0": review_rate_gt0,
            "review_rate_gt1": review_rate_gt1,
            "automatic_coverage": automatic_coverage,
            "accuracy_on_automated": sel_acc,
            "automated_subset_macro_f1": sel_macro_f1,
            "accuracy_automated_gate": gate_acc,
            "automated_gate_macro_f1": gate_macro_f1,
        },
        "per_class_automated_gate": {
            "stopped_0": {"precision": gate_prec_0, "recall": gate_rec_0, "f1": gate_f1_0, "support": n0},
            "accepted_1": {"precision": gate_prec_1, "recall": gate_rec_1, "f1": gate_f1_1, "support": n1},
        },
        "metric_definitions": {
            "far": f"{n0_grad} / {n0} (GT=0 predicted GRADABLE / total GT=0)",
            "strict_frr": f"{n1_ungrad + n1_rev} / {n1} (GT=1 predicted UNGRADABLE or REVIEW_REQUIRED / total GT=1)",
            "hard_reject_frr": f"{n1_ungrad} / {n1} (GT=1 predicted UNGRADABLE / total GT=1)",
            "review_rate": f"{rev_total} / {n} (predicted REVIEW_REQUIRED / total N)",
            "automatic_coverage": f"{auto_total} / {n} ((predicted UNGRADABLE or GRADABLE) / total N)",
            "accuracy_on_automated": f"{n0_ungrad + n1_grad} / {auto_total} (correct automated calls / automated calls)",
        },
    }

    if include_ranking and len(np.unique(ys)) == 2 and float(np.std(ps)) > 0.0:
        out["ranking_metrics"] = {
            "auroc_gradable": float(roc_auc_score(ys, ps)),
            "auprc_gradable": float(average_precision_score(ys, ps)),
            "auprc_ungradable": float(average_precision_score(1 - ys, 1.0 - ps)),
            "nll": compute_nll(ys, ps),
            "brier_score": compute_brier_score(ys, ps),
            "ece_10_bins": compute_ece(ys, ps, n_bins=10),
        }
    return out


def select_thresholds_on_validation(
    val_df: pd.DataFrame,
    spec: ThresholdPolicySpec,
    prob_col: str = "prob_gradable_calibrated",
    grid_step: float = 0.01,
) -> dict[str, Any]:
    """
    Optimize threshold pair `(t_low, t_high)` strictly on `val_df` (`split == 'validation'`).
    Raises ValueError if any non-validation record is passed.
    """
    if "split" not in val_df.columns or not (val_df["split"] == "validation").all():
        raise ValueError("Leakage guard triggered: threshold selection only permitted on validation split!")

    ys = val_df["gt_overall_quality"].to_numpy(dtype=np.int64)
    ps = val_df[prob_col].to_numpy(dtype=np.float64)
    n = len(ys)
    n0 = int(np.sum(ys == 0))
    n1 = int(np.sum(ys == 1))

    if spec.objective_type == "fixed":
        assert spec.ungradable_upper_prob is not None and spec.gradable_lower_prob is not None
        t_low = float(spec.ungradable_upper_prob)
        t_high = float(spec.gradable_lower_prob)
        feasible = True
        note = "Fixed baseline threshold pair."
    else:
        grid = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
        # Precompute marginal rates along 1D grid (exact decoupling of t_high for FAR/strict_FRR and t_low for hard_FRR)
        best_score: tuple[float, ...] | None = None
        best_pair: tuple[float, float] | None = None
        feasible = False

        if spec.objective_type == "single_threshold_macro_f1":
            for t in grid:
                m = compute_three_state_metrics(ys, ps, float(t), float(t), include_ranking=False)
                r = m["rates"]
                if spec.max_far is not None and (r["far"] or 1.0) > spec.max_far:
                    continue
                mf1 = r["automated_gate_macro_f1"] if r["automated_gate_macro_f1"] is not None else -1.0
                score = (float(mf1), -float(r["far"] or 1.0))
                if best_score is None or score > best_score:
                    best_score = score
                    best_pair = (float(t), float(t))
                    feasible = True
            note = "Single binary threshold maximizing validation Macro F1."

        elif spec.objective_type == "constrained_max_coverage":
            max_far = float(spec.max_far if spec.max_far is not None else 0.15)
            max_hfrr = float(spec.max_hard_reject_frr if spec.max_hard_reject_frr is not None else 0.10)
            min_cov = float(spec.min_coverage)

            # Closed-form optimal (t_high*, t_low*) + full 2D feasibility verification for automated_subset_macro_f1 tie-breaking
            for t_high in grid:
                n0_grad = int(np.sum((ys == 0) & (ps >= t_high)))
                far_val = n0_grad / n0
                if far_val > max_far + 1e-12:
                    continue
                for t_low in grid:
                    if t_low > t_high + 1e-12:
                        break
                    n1_ungrad = int(np.sum((ys == 1) & (ps < t_low)))
                    hfrr_val = n1_ungrad / n1
                    if hfrr_val > max_hfrr + 1e-12:
                        continue
                    n0_ungrad = int(np.sum((ys == 0) & (ps < t_low)))
                    n1_grad = int(np.sum((ys == 1) & (ps >= t_high)))
                    cov_val = (n0_ungrad + n1_ungrad + n0_grad + n1_grad) / n
                    if cov_val < min_cov - 1e-12:
                        continue
                    auto_total = n0_ungrad + n1_ungrad + n0_grad + n1_grad
                    sel_acc = (n0_ungrad + n1_grad) / auto_total if auto_total > 0 else 0.0
                    # Prioritize maximum automatic coverage, then higher selective accuracy, then lower FAR
                    score = (round(cov_val, 8), round(sel_acc, 8), round(-far_val, 8))
                    if best_score is None or score > best_score:
                        best_score = score
                        best_pair = (float(t_low), float(t_high))
                        feasible = True
            if not feasible:
                # Fallback to nearest safe feasible pair ignoring min_coverage so caller is explicitly notified
                for t_high in grid:
                    if (np.sum((ys == 0) & (ps >= t_high)) / n0) > max_far + 1e-12:
                        continue
                    for t_low in grid:
                        if t_low > t_high + 1e-12:
                            break
                        if (np.sum((ys == 1) & (ps < t_low)) / n1) > max_hfrr + 1e-12:
                            continue
                        cov_val = float(np.mean((ps < t_low) | (ps >= t_high)))
                        score = (cov_val,)
                        if best_score is None or score > best_score:
                            best_score = score
                            best_pair = (float(t_low), float(t_high))
                note = f"Fallback without min_coverage={min_cov} (strict constraint unmet)."
            else:
                note = (
                    f"Maximizes validation automatic coverage (equivalently minimizes review rate) "
                    f"subject to val FAR <= {max_far:.2f}, val hard-reject FRR <= {max_hfrr:.2f}, "
                    f"and val coverage >= {min_cov:.2f}."
                )

        elif spec.objective_type == "cost_weighted_risk":
            w_fa, w_hr, w_rev = spec.cost_weights or (4.0, 2.0, 1.0)
            min_cov = float(spec.min_coverage)
            for t_high in grid:
                n0_grad = int(np.sum((ys == 0) & (ps >= t_high)))
                n1_grad = int(np.sum((ys == 1) & (ps >= t_high)))
                for t_low in grid:
                    if t_low > t_high + 1e-12:
                        break
                    n0_ungrad = int(np.sum((ys == 0) & (ps < t_low)))
                    n1_ungrad = int(np.sum((ys == 1) & (ps < t_low)))
                    auto_tot = n0_ungrad + n1_ungrad + n0_grad + n1_grad
                    cov_val = auto_tot / n
                    if cov_val < min_cov - 1e-12:
                        continue
                    rev_tot = n - auto_tot
                    risk = (w_fa * n0_grad + w_hr * n1_ungrad + w_rev * rev_tot) / n
                    score = (-round(risk, 10), round(cov_val, 8))
                    if best_score is None or score > best_score:
                        best_score = score
                        best_pair = (float(t_low), float(t_high))
                        feasible = True
            note = f"Minimizes asymmetric Bayes screening risk ({w_fa}*FP_grad + {w_hr}*FN_ungrad + {w_rev}*Review)/N on validation."
        else:
            raise ValueError(f"Unsupported objective_type={spec.objective_type!r}")

        if best_pair is None:
            best_pair = (0.50, 0.50)
        t_low, t_high = best_pair

    val_metrics = compute_three_state_metrics(ys, ps, t_low, t_high, include_ranking=True)
    return {
        "policy_name": spec.policy_name,
        "description": spec.description,
        "objective_type": spec.objective_type,
        "selection_split": "validation",
        "probability_scale": prob_col,
        "feasible": feasible,
        "selection_note": note,
        "frozen_thresholds": {
            "ungradable_upper_prob": round(t_low, 4),
            "gradable_lower_prob": round(t_high, 4),
        },
        "validation_metrics": val_metrics,
    }


def compute_validation_sensitivity_sweep(
    val_df: pd.DataFrame,
    prob_col: str = "prob_gradable_calibrated",
    far_caps: Sequence[float] = (0.25, 0.20, 0.15, 0.10, 0.05),
    hard_frr_caps: Sequence[float] = (0.10, 0.05),
) -> list[dict[str, Any]]:
    """Run validation-only sensitivity sweep over safety caps to inspect Pareto trade-offs."""
    if "split" not in val_df.columns or not (val_df["split"] == "validation").all():
        raise ValueError("Sensitivity sweep requires validation split only")
    rows: list[dict[str, Any]] = []
    for hcap in hard_frr_caps:
        for fcap in far_caps:
            spec = ThresholdPolicySpec(
                policy_name=f"far_{int(round(fcap*100))}_hfrr_{int(round(hcap*100))}",
                description=f"Validation sweep FAR<={fcap:.2f}, hardFRR<={hcap:.2f}",
                objective_type="constrained_max_coverage",
                max_far=fcap,
                max_hard_reject_frr=hcap,
                min_coverage=0.30,
            )
            sel = select_thresholds_on_validation(val_df, spec, prob_col=prob_col)
            r = sel["validation_metrics"]["rates"]
            rows.append(
                {
                    "far_cap": fcap,
                    "hard_frr_cap": hcap,
                    "t_low": sel["frozen_thresholds"]["ungradable_upper_prob"],
                    "t_high": sel["frozen_thresholds"]["gradable_lower_prob"],
                    "feasible": sel["feasible"],
                    "val_far": r["far"],
                    "val_strict_frr": r["strict_frr"],
                    "val_hard_reject_frr": r["hard_reject_frr"],
                    "val_review_rate": r["review_rate"],
                    "val_coverage": r["automatic_coverage"],
                    "val_accuracy_on_automated": r["accuracy_on_automated"],
                    "val_automated_subset_macro_f1": r["automated_subset_macro_f1"],
                    "val_automated_gate_macro_f1": r["automated_gate_macro_f1"],
                }
            )
    return rows


def compute_patient_clustered_bootstrap_cis(
    df: pd.DataFrame,
    ungradable_upper_prob: float,
    gradable_lower_prob: float,
    prob_col: str = "prob_gradable_calibrated",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    """
    Compute 95% confidence intervals by resampling `patient_id` clusters with replacement,
    accounting for within-patient correlation (~4 eyes/views per patient in DeepDRiD).
    """
    rng = np.random.default_rng(seed)
    patients = df["patient_id"].unique()
    n_patients = len(patients)
    clusters_y = [df.loc[df["patient_id"] == pt, "gt_overall_quality"].to_numpy(dtype=np.int64) for pt in patients]
    clusters_p = [df.loc[df["patient_id"] == pt, prob_col].to_numpy(dtype=np.float64) for pt in patients]

    tracked = (
        "far",
        "strict_frr",
        "hard_reject_frr",
        "review_rate",
        "automatic_coverage",
        "accuracy_on_automated",
        "automated_subset_macro_f1",
        "automated_gate_macro_f1",
        "auroc_gradable",
        "auprc_gradable",
    )
    samples: dict[str, list[float]] = {k: [] for k in tracked}

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n_patients, size=n_patients)
        by = np.concatenate([clusters_y[i] for i in idx])
        bp = np.concatenate([clusters_p[i] for i in idx])
        if len(np.unique(by)) < 2:
            continue
        m = compute_three_state_metrics(by, bp, ungradable_upper_prob, gradable_lower_prob, include_ranking=True)
        r = m["rates"]
        rank = m.get("ranking_metrics", {})
        for k in tracked:
            val = rank[k] if k in ("auroc_gradable", "auprc_gradable") else r[k]
            if val is not None:
                samples[k].append(float(val))

    point = compute_three_state_metrics(
        df["gt_overall_quality"].to_numpy(dtype=np.int64),
        df[prob_col].to_numpy(dtype=np.float64),
        ungradable_upper_prob,
        gradable_lower_prob,
        include_ranking=True,
    )
    point_r = point["rates"]
    point_rank = point.get("ranking_metrics", {})

    out: dict[str, dict[str, float | None]] = {}
    for k in tracked:
        arr = np.asarray(samples[k], dtype=np.float64)
        pval = point_rank[k] if k in ("auroc_gradable", "auprc_gradable") else point_r[k]
        if len(arr) < 10:
            out[k] = {"point": pval, "ci95_low": None, "ci95_high": None}
        else:
            out[k] = {
                "point": float(pval) if pval is not None else None,
                "ci95_low": float(np.percentile(arr, 2.5)),
                "ci95_high": float(np.percentile(arr, 97.5)),
            }
    return out


def _apply_duplicate_subset(eval_df: pd.DataFrame, subset_name: str) -> pd.DataFrame:
    if subset_name == "official_full":
        return eval_df.copy()
    if subset_name == "cross_split_dedup":
        return eval_df[eval_df["sample_id"] != "deepdrid_evaluation_420_l2"].copy()
    if subset_name == "visual_cluster_dedup":
        kept = (
            eval_df.sort_values("sample_id")
            .drop_duplicates(subset=["duplicate_cluster_id"], keep="first")
        )
        return kept.copy()
    raise ValueError(f"Unknown subset_name={subset_name!r}")


def load_opencv_baseline_reference(
    metrics_json_path: str | Path = "artifacts/evaluation/iqa_baseline/metrics.json",
) -> dict[str, Any]:
    """Load exact Task 2.2 OpenCV heuristic baseline figures for 3-way comparison."""
    p = Path(metrics_json_path)
    if not p.is_file():
        raise FileNotFoundError(f"OpenCV baseline report not found: {p}")
    with open(p, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def _extract(block: dict[str, Any], name: str) -> dict[str, Any]:
        rates = block["rates"]
        cm23 = block["confusion_matrix_2x3"]["matrix"]
        n = int(block["n_samples"])
        n0 = int(block["gt_distribution"]["gt_0_ungradable"])
        n1 = int(block["gt_distribution"]["gt_1_gradable"])
        rev_tot = int(cm23[0][1] + cm23[1][1])
        auto_tot = n - rev_tot
        sel_correct = int(cm23[0][0] + cm23[1][2])
        _, _, sf0 = _prf(tp=cm23[0][0], fp=cm23[1][0], fn=cm23[0][2])
        _, _, sf1 = _prf(tp=cm23[1][2], fp=cm23[0][2], fn=cm23[1][0])
        sel_mf1 = 0.5 * (sf0 + sf1) if (sf0 is not None and sf1 is not None) else None
        return {
            "split_or_subset": name,
            "n_samples": n,
            "gt_0": n0,
            "gt_1": n1,
            "counts_2x3": cm23,
            "far": rates["false_acceptance_rate_far"],
            "strict_frr": rates["strict_false_rejection_rate_frr"],
            "hard_reject_frr": rates["hard_reject_false_rejection_rate_frr"],
            "review_rate": rates["review_required_rate_overall"],
            "automatic_coverage": auto_tot / n,
            "accuracy_on_automated": _safe_div(sel_correct, auto_tot),
            "automated_subset_macro_f1": sel_mf1,
            "accuracy_automated_gate": rates["accuracy_automated_gate"],
            "automated_gate_macro_f1": block["per_class_automated_gate"]["macro_f1"],
            "auroc_gradable": block["ranking_metrics"]["auroc_gradable"],
            "auprc_gradable": block["ranking_metrics"]["auprc_gradable"],
            "mean_latency_ms": block["latency_ms"]["mean"],
        }

    return {
        "validation": _extract(raw["deepdrid_by_split"]["validation"], "validation"),
        "evaluation_official": _extract(raw["deepdrid_by_split"]["evaluation"], "evaluation_official"),
        "evaluation_cross_split_dedup": _extract(
            raw["duplicate_controlled_evaluation"]["eval_cross_split_dedup"]["evaluation_split"],
            "evaluation_cross_split_dedup",
        ),
    }


def plot_threshold_analysis_figures(
    analysis_report: dict[str, Any],
    out_dir: Path,
) -> dict[str, str]:
    """Generate clean summary figures for validation sensitivity & 3-state evaluation matrices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Validation sensitivity curve: FAR cap vs Review Rate & Selective Accuracy
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for model_key, label, color, marker in (
        ("mobilenet_v3_large", "MobileNetV3-Large", "#1f77b4", "o"),
        ("efficientnet_b0", "EfficientNet-B0", "#d62728", "s"),
    ):
        sweep = [
            r for r in analysis_report["models"][model_key]["validation_sensitivity_sweep"]
            if abs(r["hard_frr_cap"] - 0.10) < 1e-6
        ]
        fars = [r["val_far"] for r in sweep]
        revs = [r["val_review_rate"] for r in sweep]
        sels = [r["val_accuracy_on_automated"] for r in sweep]
        axes[0].plot(fars, revs, marker=marker, color=color, linewidth=2, label=label)
        axes[1].plot(fars, sels, marker=marker, color=color, linewidth=2, label=label)
    axes[0].set_title("Validation Trade-Off (hard_FRR <= 0.10)")
    axes[0].set_xlabel("Validation FAR")
    axes[0].set_ylabel("Validation Review Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_title("Selective Accuracy on Automated Calls")
    axes[1].set_xlabel("Validation FAR")
    axes[1].set_ylabel("Accuracy on Automated Subset")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    pareto_png = out_dir / "validation_sensitivity_tradeoff.png"
    fig.savefig(pareto_png, dpi=150)
    plt.close(fig)

    # 2. Held-out Evaluation 2x3 Confusion Matrices for Primary Constrained Policy (FAR<=0.15, hFRR<=0.10)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax, (model_key, title) in zip(
        axes,
        (
            ("mobilenet_v3_large", "MobileNetV3-Large (Frozen FAR<=0.15 Policy)"),
            ("efficientnet_b0", "EfficientNet-B0 (Frozen FAR<=0.15 Policy)"),
        ),
    ):
        pol = next(
            p for p in analysis_report["models"][model_key]["frozen_policies"]
            if p["policy_name"] == "safety_far15_hfrr10"
        )
        ev = pol["evaluation_results"]["official_full"]
        cm = np.asarray(ev["counts_2x3"]["matrix"], dtype=np.int64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(cm / row_sums, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["UNGRAD", "REVIEW", "GRAD"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["GT 0\n(Ungrad)", "GT 1\n(Grad)"])
        ax.set_title(f"{title}\nt=({pol['frozen_thresholds']['ungradable_upper_prob']:.2f}, {pol['frozen_thresholds']['gradable_lower_prob']:.2f})")
        for i in range(2):
            for j in range(3):
                pct = 100.0 * cm[i, j] / row_sums[i, 0]
                color = "white" if (cm[i, j] / row_sums[i, 0]) > 0.5 else "black"
                ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_png = out_dir / "evaluation_3state_confusion_matrices.png"
    fig.savefig(cm_png, dpi=150)
    plt.close(fig)

    return {
        "validation_sensitivity_tradeoff_png": str(pareto_png),
        "evaluation_3state_confusion_matrices_png": str(cm_png),
    }


def run_threshold_and_abstention_analysis(
    mobilenet_dir: str | Path = "outputs/iqa_experiments/mobilenet_v3_large_224_b8",
    efficientnet_dir: str | Path = "outputs/iqa_experiments/efficientnet_b0_224_b8",
    opencv_metrics_path: str | Path = "artifacts/evaluation/iqa_baseline/metrics.json",
    output_dir: str | Path = "outputs/iqa_experiments/threshold_analysis",
    n_bootstrap: int = 2000,
    seed: int = 42,
    device: str = "cpu",
) -> dict[str, Any]:
    """Execute complete Task 2.3.4 validation-only selection & one-time held-out evaluation."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Candidate policy specifications (selected strictly on validation data)
    policy_specs = [
        ThresholdPolicySpec(
            policy_name="binary_default_050",
            description="Untuned 2-state baseline cutoff (p >= 0.50 -> GRADABLE, else UNGRADABLE).",
            objective_type="fixed",
            ungradable_upper_prob=0.50,
            gradable_lower_prob=0.50,
        ),
        ThresholdPolicySpec(
            policy_name="binary_val_macro_f1",
            description="Validation-tuned single threshold maximizing binary Macro F1 (no review band).",
            objective_type="single_threshold_macro_f1",
        ),
        ThresholdPolicySpec(
            policy_name="safety_far15_hfrr10",
            description="Primary 3-state safety policy: maximize automatic coverage s.t. val FAR <= 0.15, val hard-reject FRR <= 0.10, val coverage >= 0.50.",
            objective_type="constrained_max_coverage",
            max_far=0.15,
            max_hard_reject_frr=0.10,
            min_coverage=0.50,
        ),
        ThresholdPolicySpec(
            policy_name="safety_far10_hfrr10",
            description="Strict 3-state safety policy: maximize automatic coverage s.t. val FAR <= 0.10, val hard-reject FRR <= 0.10, val coverage >= 0.45.",
            objective_type="constrained_max_coverage",
            max_far=0.10,
            max_hard_reject_frr=0.10,
            min_coverage=0.45,
        ),
        ThresholdPolicySpec(
            policy_name="bayes_cost_4_2_1",
            description="Asymmetric expected clinical risk minimization on validation (w_FA=4.0, w_hardFRR=2.0, w_review=1.0, min_coverage=0.40).",
            objective_type="cost_weighted_risk",
            cost_weights=(4.0, 2.0, 1.0),
            min_coverage=0.40,
        ),
    ]

    model_dirs = {
        "mobilenet_v3_large": Path(mobilenet_dir),
        "efficientnet_b0": Path(efficientnet_dir),
    }

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "EYERIS IQA Task 2.3.4 Validation-Only Threshold & Abstention Analysis",
        "bootstrap_resamples": int(n_bootstrap),
        "bootstrap_method": "patient_id cluster bootstrap (95% percentile intervals)",
        "opencv_baseline": load_opencv_baseline_reference(opencv_metrics_path),
        "models": {},
    }

    comparison_rows: list[dict[str, Any]] = []
    # Add OpenCV baseline row
    ocv_ev = report["opencv_baseline"]["evaluation_official"]
    ocv_dedup = report["opencv_baseline"]["evaluation_cross_split_dedup"]
    comparison_rows.append(
        {
            "model": "opencv_heuristic",
            "policy_name": "production_cv_heuristic",
            "t_low": None,
            "t_high": None,
            "eval_far": ocv_ev["far"],
            "eval_strict_frr": ocv_ev["strict_frr"],
            "eval_hard_reject_frr": ocv_ev["hard_reject_frr"],
            "eval_review_rate": ocv_ev["review_rate"],
            "eval_coverage": ocv_ev["automatic_coverage"],
            "eval_accuracy_on_automated": ocv_ev["accuracy_on_automated"],
            "eval_automated_subset_macro_f1": ocv_ev["automated_subset_macro_f1"],
            "eval_automated_gate_macro_f1": ocv_ev["automated_gate_macro_f1"],
            "eval_auroc": ocv_ev["auroc_gradable"],
            "eval_auprc": ocv_ev["auprc_gradable"],
            "dedup399_far": ocv_dedup["far"],
            "dedup399_strict_frr": ocv_dedup["strict_frr"],
        }
    )

    for model_key, exp_dir in model_dirs.items():
        bundle = verify_experiment_bundle(exp_dir, device=device, checkpoint_spot_check_n=6)
        val_df: pd.DataFrame = bundle.pop("_val_df")
        eval_df: pd.DataFrame = bundle.pop("_eval_df")
        temp = float(bundle["calibration"]["temperature"])

        val_sweep = compute_validation_sensitivity_sweep(val_df, prob_col="prob_gradable_calibrated")
        frozen_policies: list[dict[str, Any]] = []

        for spec in policy_specs:
            # Step 1: Select strictly on validation
            selected = select_thresholds_on_validation(
                val_df, spec=spec, prob_col="prob_gradable_calibrated", grid_step=0.01
            )
            t_low = float(selected["frozen_thresholds"]["ungradable_upper_prob"])
            t_high = float(selected["frozen_thresholds"]["gradable_lower_prob"])
            selected["frozen_thresholds"]["raw_prob_equivalents"] = {
                "ungradable_upper_prob_raw": round(calibrated_to_raw_threshold(t_low, temp), 4),
                "gradable_lower_prob_raw": round(calibrated_to_raw_threshold(t_high, temp), 4),
            }
            selected["validation_ci95"] = compute_patient_clustered_bootstrap_cis(
                val_df, t_low, t_high, prob_col="prob_gradable_calibrated", n_bootstrap=n_bootstrap, seed=seed
            )

            # Step 2: Freeze & evaluate once on official evaluation split and duplicate-controlled subsets
            eval_results: dict[str, Any] = {}
            for subset_name in ("official_full", "cross_split_dedup", "visual_cluster_dedup"):
                sub_df = _apply_duplicate_subset(eval_df, subset_name)
                eval_results[subset_name] = compute_three_state_metrics(
                    sub_df["gt_overall_quality"].to_numpy(dtype=np.int64),
                    sub_df["prob_gradable_calibrated"].to_numpy(dtype=np.float64),
                    ungradable_upper_prob=t_low,
                    gradable_lower_prob=t_high,
                    include_ranking=True,
                )
            selected["evaluation_results"] = eval_results
            selected["evaluation_ci95"] = compute_patient_clustered_bootstrap_cis(
                eval_df, t_low, t_high, prob_col="prob_gradable_calibrated", n_bootstrap=n_bootstrap, seed=seed
            )
            frozen_policies.append(selected)

            ev_r = eval_results["official_full"]["rates"]
            ev_rk = eval_results["official_full"]["ranking_metrics"]
            dd_r = eval_results["cross_split_dedup"]["rates"]
            comparison_rows.append(
                {
                    "model": model_key,
                    "policy_name": spec.policy_name,
                    "t_low": t_low,
                    "t_high": t_high,
                    "eval_far": ev_r["far"],
                    "eval_strict_frr": ev_r["strict_frr"],
                    "eval_hard_reject_frr": ev_r["hard_reject_frr"],
                    "eval_review_rate": ev_r["review_rate"],
                    "eval_coverage": ev_r["automatic_coverage"],
                    "eval_accuracy_on_automated": ev_r["accuracy_on_automated"],
                    "eval_automated_subset_macro_f1": ev_r["automated_subset_macro_f1"],
                    "eval_automated_gate_macro_f1": ev_r["automated_gate_macro_f1"],
                    "eval_auroc": ev_rk["auroc_gradable"],
                    "eval_auprc": ev_rk["auprc_gradable"],
                    "dedup399_far": dd_r["far"],
                    "dedup399_strict_frr": dd_r["strict_frr"],
                }
            )

        report["models"][model_key] = {
            "verification": bundle,
            "validation_sensitivity_sweep": val_sweep,
            "frozen_policies": frozen_policies,
        }

    report["comparison_table"] = comparison_rows
    figures = plot_threshold_analysis_figures(report, out_dir)
    report["figures"] = figures

    # Save tabular CSV comparison + full JSON
    pd.DataFrame(comparison_rows).to_csv(out_dir / "policy_comparison_summary.csv", index=False)
    with open(out_dir / "task_2_3_4_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EYERIS Task 2.3.4 validation-only threshold analysis.")
    parser.add_argument("--mobilenet-dir", default="outputs/iqa_experiments/mobilenet_v3_large_224_b8")
    parser.add_argument("--efficientnet-dir", default="outputs/iqa_experiments/efficientnet_b0_224_b8")
    parser.add_argument("--opencv-metrics", default="artifacts/evaluation/iqa_baseline/metrics.json")
    parser.add_argument("--output-dir", default="outputs/iqa_experiments/threshold_analysis")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    rep = run_threshold_and_abstention_analysis(
        mobilenet_dir=args.mobilenet_dir,
        efficientnet_dir=args.efficientnet_dir,
        opencv_metrics_path=args.opencv_metrics,
        output_dir=args.output_dir,
        n_bootstrap=args.bootstrap,
        device=args.device,
    )
    print(json.dumps(rep["comparison_table"], indent=2))


if __name__ == "__main__":
    main()
