"""
Standalone IQA evaluation metrics with explicit numerators, denominators, and score semantics.

Ground-truth binary contract (verified across DeepDRiD Overall quality & MSHF Overall Quality):
- gt = 1: GRADABLE / ACCEPTED (suitable for automated DR screening)
- gt = 0: UNGRADABLE (unsuitable for clinical diagnosis / screening)

Heuristic prediction states (preserved from src/vision/quality.py QualityStatus):
- GRADABLE      -> automated-gate PASS (ACCEPTED)
- REVIEW_REQUIRED -> automated-gate HOLD (STOP automated DR grading pending human review/recapture)
- UNGRADABLE    -> automated-gate STOP (require recapture)

Never conflates REVIEW_REQUIRED with ground-truth UNGRADABLE. Both 2x2 automated-gate metrics
and 2x3 diagnostic breakdown are computed explicitly.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


QUALITY_STATES_3CLASS = ("UNGRADABLE", "REVIEW_REQUIRED", "GRADABLE")


def _safe_div(num: int | float, den: int | float) -> float | None:
    if den == 0:
        return None
    return float(num) / float(den)


def _binary_prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    if prec is None or rec is None or (prec + rec) == 0.0:
        f1 = 0.0 if (prec is not None and rec is not None) else None
    else:
        f1 = 2.0 * prec * rec / (prec + rec)
    return prec, rec, f1


def compute_iqa_metrics(
    y_true: Sequence[int],
    pred_statuses: Sequence[str],
    quality_scores: Sequence[float | None] | None = None,
) -> dict[str, Any]:
    """
    Compute comprehensive IQA benchmark metrics for a stratified or full subset.

    Args:
        y_true: Sequence of integer binary labels (0=UNGRADABLE, 1=GRADABLE/ACCEPTED).
        pred_statuses: Sequence of predicted status strings in
            {'GRADABLE', 'REVIEW_REQUIRED', 'UNGRADABLE'}. Optional failures/errors
            should be excluded or counted separately via error tracking before metric calc,
            or handled if passed; unknown statuses raise ValueError.
        quality_scores: Optional continuous quality_score values in [0.0, 1.0], where
            higher values indicate higher predicted gradability (GT=1).

    Returns:
        Dictionary containing counts, FAR, strict FRR, hard-reject FRR, sensitivity,
        specificity, precision, recall, Macro F1, 2x2 & 2x3 confusion matrices, explicit
        numerator/denominator definitions, and documented AUROC/AUPRC.
    """
    if len(y_true) != len(pred_statuses):
        raise ValueError(f"Length mismatch: y_true={len(y_true)} vs pred_statuses={len(pred_statuses)}")
    if quality_scores is not None and len(quality_scores) != len(y_true):
        raise ValueError(f"Length mismatch: y_true={len(y_true)} vs quality_scores={len(quality_scores)}")

    n_total = len(y_true)
    if n_total == 0:
        return {"n_samples": 0, "error": "empty_subset"}

    # Validate inputs
    gt_arr = np.asarray(y_true, dtype=np.int64)
    if not np.all(np.isin(gt_arr, [0, 1])):
        raise ValueError("y_true must contain only binary labels 0 (UNGRADABLE) and 1 (GRADABLE)")

    for st in pred_statuses:
        if st not in QUALITY_STATES_3CLASS:
            raise ValueError(f"Unexpected predicted quality status: {st!r}")

    # Build 2x3 diagnostic counts: rows=[GT_0, GT_1], cols=[UNGRADABLE, REVIEW_REQUIRED, GRADABLE]
    col_idx = {st: idx for idx, st in enumerate(QUALITY_STATES_3CLASS)}
    cm_2x3 = np.zeros((2, 3), dtype=np.int64)
    for gt, st in zip(gt_arr.tolist(), pred_statuses):
        cm_2x3[gt, col_idx[st]] += 1

    gt0_ungrad = int(cm_2x3[0, 0])
    gt0_review = int(cm_2x3[0, 1])
    gt0_grad = int(cm_2x3[0, 2])
    gt1_ungrad = int(cm_2x3[1, 0])
    gt1_review = int(cm_2x3[1, 1])
    gt1_grad = int(cm_2x3[1, 2])

    total_gt0 = gt0_ungrad + gt0_review + gt0_grad
    total_gt1 = gt1_ungrad + gt1_review + gt1_grad

    # Automated-gate 2x2 counts (conservative policy: REVIEW_REQUIRED + UNGRADABLE stop auto-grading)
    # rows = [GT_0_UNGRADABLE, GT_1_GRADABLE]
    # cols = [PRED_STOP (UNGRADABLE+REVIEW_REQUIRED), PRED_AUTO_ACCEPT (GRADABLE)]
    gt0_stop = gt0_ungrad + gt0_review
    gt1_stop = gt1_ungrad + gt1_review
    cm_2x2 = [
        [gt0_stop, gt0_grad],
        [gt1_stop, gt1_grad],
    ]

    # Required domain metrics
    far = _safe_div(gt0_grad, total_gt0)
    strict_frr = _safe_div(gt1_stop, total_gt1)
    hard_reject_frr = _safe_div(gt1_ungrad, total_gt1)

    # Gradability Acceptance View (positive class = GT 1 GRADABLE auto-accepted)
    grad_prec, grad_rec, grad_f1 = _binary_prf(tp=gt1_grad, fp=gt0_grad, fn=gt1_stop)
    grad_specificity = _safe_div(gt0_stop, total_gt0)  # = 1 - FAR

    # Ungradable Stop View (positive class = GT 0 UNGRADABLE halted by auto-gate)
    ungrad_prec, ungrad_rec, ungrad_f1 = _binary_prf(tp=gt0_stop, fp=gt1_stop, fn=gt0_grad)

    macro_f1: float | None = None
    if grad_f1 is not None and ungrad_f1 is not None:
        macro_f1 = 0.5 * (grad_f1 + ungrad_f1)

    accuracy = _safe_div(gt0_stop + gt1_grad, n_total)

    # Review-required diagnostics (preserving distinctness without inventing GT class)
    review_rate_all = _safe_div(gt0_review + gt1_review, n_total)
    review_rate_gt0 = _safe_div(gt0_review, total_gt0)
    review_rate_gt1 = _safe_div(gt1_review, total_gt1)

    # AUROC & AUPRC with explicit score direction and positive class
    ranking_metrics = _compute_ranking_metrics(gt_arr, quality_scores)

    return {
        "n_samples": n_total,
        "gt_distribution": {
            "gt_0_ungradable": total_gt0,
            "gt_1_gradable": total_gt1,
            "gradable_prevalence": float(total_gt1 / n_total),
            "ungradable_prevalence": float(total_gt0 / n_total),
        },
        "pred_distribution": {
            "UNGRADABLE": gt0_ungrad + gt1_ungrad,
            "REVIEW_REQUIRED": gt0_review + gt1_review,
            "GRADABLE": gt0_grad + gt1_grad,
            "AUTO_STOP_TOTAL": gt0_stop + gt1_stop,
        },
        "rates": {
            "accuracy_automated_gate": accuracy,
            "false_acceptance_rate_far": far,
            "strict_false_rejection_rate_frr": strict_frr,
            "hard_reject_false_rejection_rate_frr": hard_reject_frr,
            "gradability_sensitivity_true_accept_rate": grad_rec,
            "gradability_specificity_true_stop_rate": grad_specificity,
            "review_required_rate_overall": review_rate_all,
            "review_required_rate_within_gt0": review_rate_gt0,
            "review_required_rate_within_gt1": review_rate_gt1,
        },
        "per_class_automated_gate": {
            "gradable_accepted": {
                "positive_class": "GT_1_GRADABLE (Pred == GRADABLE)",
                "precision": grad_prec,
                "recall_sensitivity": grad_rec,
                "f1": grad_f1,
                "support": total_gt1,
            },
            "ungradable_stopped": {
                "positive_class": "GT_0_UNGRADABLE (Pred in {REVIEW_REQUIRED, UNGRADABLE})",
                "precision": ungrad_prec,
                "recall_specificity_for_gradable": ungrad_rec,
                "f1": ungrad_f1,
                "support": total_gt0,
            },
            "macro_f1": macro_f1,
        },
        "confusion_matrix_2x2": {
            "rows": ["GT_0_UNGRADABLE", "GT_1_GRADABLE"],
            "cols": ["PRED_STOP (UNGRADABLE+REVIEW_REQUIRED)", "PRED_AUTO_ACCEPT (GRADABLE)"],
            "matrix": cm_2x2,
        },
        "confusion_matrix_2x3": {
            "rows": ["GT_0_UNGRADABLE", "GT_1_GRADABLE"],
            "cols": list(QUALITY_STATES_3CLASS),
            "matrix": cm_2x3.tolist(),
        },
        "ranking_metrics": ranking_metrics,
        "metric_definitions": {
            "false_acceptance_rate_far": {
                "numerator": gt0_grad,
                "denominator": total_gt0,
                "formula": "count(GT==0 and Pred==GRADABLE) / count(GT==0)",
            },
            "strict_false_rejection_rate_frr": {
                "numerator": gt1_stop,
                "denominator": total_gt1,
                "formula": "count(GT==1 and Pred in {REVIEW_REQUIRED, UNGRADABLE}) / count(GT==1)",
            },
            "hard_reject_false_rejection_rate_frr": {
                "numerator": gt1_ungrad,
                "denominator": total_gt1,
                "formula": "count(GT==1 and Pred==UNGRADABLE) / count(GT==1)",
            },
            "gradability_sensitivity_true_accept_rate": {
                "numerator": gt1_grad,
                "denominator": total_gt1,
                "formula": "count(GT==1 and Pred==GRADABLE) / count(GT==1) == 1 - strict_FRR",
            },
            "gradability_specificity_true_stop_rate": {
                "numerator": gt0_stop,
                "denominator": total_gt0,
                "formula": "count(GT==0 and Pred in {REVIEW_REQUIRED, UNGRADABLE}) / count(GT==0) == 1 - FAR",
            },
        },
    }


def _compute_ranking_metrics(
    gt_arr: np.ndarray,
    quality_scores: Sequence[float | None] | None,
) -> dict[str, Any]:
    """
    Compute AUROC and AUPRC with explicit score direction, positive class, and suitability check.
    """
    if quality_scores is None:
        return {"available": False, "reason": "no_continuous_scores_provided"}

    valid_pairs = [
        (int(y), float(s))
        for y, s in zip(gt_arr.tolist(), quality_scores)
        if s is not None and not np.isnan(float(s))
    ]
    if len(valid_pairs) != len(gt_arr):
        return {
            "available": False,
            "reason": f"incomplete_scores ({len(valid_pairs)}/{len(gt_arr)} valid non-NaN scores)",
        }

    ys = np.array([p[0] for p in valid_pairs], dtype=np.int64)
    scores = np.array([p[1] for p in valid_pairs], dtype=np.float64)

    if len(np.unique(ys)) < 2:
        return {"available": False, "reason": "single_ground_truth_class_in_subset"}

    if float(np.std(scores)) == 0.0:
        return {"available": False, "reason": "constant_score_no_discrimination"}

    auroc_gradable = float(roc_auc_score(ys, scores))
    auprc_gradable = float(average_precision_score(ys, scores))

    # Ungradable detection PR: score = (1.0 - quality_score), positive class = (GT == 0)
    ys_ungrad = (ys == 0).astype(np.int64)
    scores_ungrad = 1.0 - scores
    auroc_ungradable = float(roc_auc_score(ys_ungrad, scores_ungrad))
    auprc_ungradable = float(average_precision_score(ys_ungrad, scores_ungrad))

    return {
        "available": True,
        "n_scored": len(ys),
        "auroc_gradable": auroc_gradable,
        "auprc_gradable": auprc_gradable,
        "gradable_spec": {
            "score_field": "quality_score",
            "score_direction": "higher quality_score => more likely GT=1 (GRADABLE)",
            "positive_class": "GT == 1 (GRADABLE)",
            "chance_auroc": 0.5,
            "chance_auprc": float(np.mean(ys)),
        },
        "auroc_ungradable": auroc_ungradable,
        "auprc_ungradable": auprc_ungradable,
        "ungradable_spec": {
            "score_field": "1.0 - quality_score",
            "score_direction": "higher (1.0 - quality_score) => more likely GT=0 (UNGRADABLE)",
            "positive_class": "GT == 0 (UNGRADABLE)",
            "chance_auroc": 0.5,
            "chance_auprc": float(np.mean(ys_ungrad)),
        },
    }
