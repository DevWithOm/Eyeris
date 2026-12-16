"""
Evaluation metrics and validation-only temperature scaling calibration for Task 2.3 IQA.

Binary class semantics:
- Class 0 (`UNGRADABLE`): Quality is not good enough for automated retinal screening.
- Class 1 (`GRADABLE` / positive class): Quality is good enough for screening.

Explicit metric definitions reported alongside results:
- Positive class: `GT == 1` (`GRADABLE`).
- Negative class: `GT == 0` (`UNGRADABLE`).
- False Acceptance Rate (`FAR`): `FP / (TN + FP)` = ungradable images predicted `GRADABLE`.
- Strict False Rejection Rate (`Strict FRR`): `FN / (TP + FN)` = gradable images stopped
  (predicted `UNGRADABLE`, or `RESEARCH_REVIEW` / `RESEARCH_UNGRADABLE` when abstention enabled).
- Sensitivity (`Recall_1`): `TP / (TP + FN) == 1 - Strict FRR`.
- Specificity (`Recall_0`): `TN / (TN + FP) == 1 - FAR`.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from research.iqa.config import IQAResearchAbstentionConfig


def _safe_div(num: int | float, den: int | float) -> float | None:
    return None if den == 0 else float(num) / float(den)


def _prf(tp: int, fp: int, fn: int) -> tuple[float | None, float | None, float | None]:
    prec = _safe_div(tp, tp + fp)
    rec = _safe_div(tp, tp + fn)
    if prec is None or rec is None:
        return prec, rec, None
    f1 = 0.0 if (prec + rec) == 0.0 else (2.0 * prec * rec / (prec + rec))
    return prec, rec, f1


def compute_ece(y_true: np.ndarray, probs_gradable: np.ndarray, n_bins: int = 10) -> float:
    """Compute binary Expected Calibration Error (ECE) on P(class=1 | x)."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (probs_gradable >= lo) & (probs_gradable <= hi)
        else:
            mask = (probs_gradable > lo) & (probs_gradable <= hi)
        count = int(np.sum(mask))
        if count > 0:
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(probs_gradable[mask]))
            ece += (count / n) * abs(acc_bin - conf_bin)
    return float(ece)


def compute_brier_score(y_true: np.ndarray, probs_gradable: np.ndarray) -> float:
    """Compute binary Brier score mean((p_1 - y)^2)."""
    return float(np.mean((probs_gradable - y_true) ** 2))


def apply_research_abstention_policy(
    probs_gradable: Sequence[float],
    cfg: IQAResearchAbstentionConfig,
) -> list[str]:
    """
    Classify research probabilities into 3 policy actions without modifying production enums:
    - `RESEARCH_UNGRADABLE`: prob < ungradable_upper_prob
    - `RESEARCH_REVIEW`: ungradable_upper_prob <= prob < gradable_lower_prob
    - `RESEARCH_GRADABLE`: prob >= gradable_lower_prob
    """
    cfg.validate()
    out: list[str] = []
    for p in probs_gradable:
        if p < cfg.ungradable_upper_prob:
            out.append("RESEARCH_UNGRADABLE")
        elif p < cfg.gradable_lower_prob:
            out.append("RESEARCH_REVIEW")
        else:
            out.append("RESEARCH_GRADABLE")
    return out


def compute_binary_iqa_metrics(
    y_true: Sequence[int],
    probs_gradable: Sequence[float],
    decision_threshold: float = 0.5,
    abstention_cfg: IQAResearchAbstentionConfig | None = None,
    latencies_ms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """
    Compute complete binary + optional abstention evaluation metrics for IQA predictions.

    Positive class = 1 (`GRADABLE`), Negative class = 0 (`UNGRADABLE`), score = `prob_gradable`.
    """
    n = len(y_true)
    if n == 0:
        return {"n_samples": 0, "error": "empty_subset"}
    if len(probs_gradable) != n:
        raise ValueError(f"Length mismatch: y_true={n} vs probs={len(probs_gradable)}")

    ys = np.asarray(y_true, dtype=np.int64)
    ps = np.asarray(probs_gradable, dtype=np.float64)
    if not np.all(np.isin(ys, [0, 1])):
        raise ValueError("y_true must be binary {0, 1}")

    preds = (ps >= decision_threshold).astype(np.int64)
    tn = int(np.sum((ys == 0) & (preds == 0)))
    fp = int(np.sum((ys == 0) & (preds == 1)))
    fn = int(np.sum((ys == 1) & (preds == 0)))
    tp = int(np.sum((ys == 1) & (preds == 1)))

    total_gt0 = tn + fp
    total_gt1 = tp + fn

    far = _safe_div(fp, total_gt0)
    strict_frr = _safe_div(fn, total_gt1)
    sensitivity = _safe_div(tp, total_gt1)
    specificity = _safe_div(tn, total_gt0)
    accuracy = _safe_div(tp + tn, n)

    prec_1, rec_1, f1_1 = _prf(tp=tp, fp=fp, fn=fn)
    prec_0, rec_0, f1_0 = _prf(tp=tn, fp=fn, fn=fp)
    macro_f1 = 0.5 * (f1_1 + f1_0) if (f1_1 is not None and f1_0 is not None) else None

    # Ranking metrics with explicit direction & positive class
    ranking: dict[str, Any]
    if len(np.unique(ys)) < 2 or float(np.std(ps)) == 0.0:
        ranking = {"available": False, "reason": "single_class_or_constant_scores"}
    else:
        ranking = {
            "available": True,
            "auroc_gradable": float(roc_auc_score(ys, ps)),
            "auprc_gradable": float(average_precision_score(ys, ps)),
            "gradable_spec": {
                "positive_class": "GT == 1 (GRADABLE)",
                "score": "prob_gradable",
                "score_direction": "higher prob_gradable => higher likelihood GT == 1",
                "chance_auprc": float(np.mean(ys)),
            },
            "auroc_ungradable": float(roc_auc_score(1 - ys, 1.0 - ps)),
            "auprc_ungradable": float(average_precision_score(1 - ys, 1.0 - ps)),
            "ungradable_spec": {
                "positive_class": "GT == 0 (UNGRADABLE)",
                "score": "1.0 - prob_gradable",
                "score_direction": "higher (1.0 - prob_gradable) => higher likelihood GT == 0",
                "chance_auprc": float(np.mean(1 - ys)),
            },
        }

    # Probabilistic quality / calibration diagnostics
    clipped = np.clip(ps, 1e-7, 1.0 - 1e-7)
    nll = float(-np.mean(ys * np.log(clipped) + (1 - ys) * np.log(1.0 - clipped)))
    calibration_diagnostics = {
        "nll": nll,
        "brier_score": compute_brier_score(ys, ps),
        "ece_10_bins": compute_ece(ys, ps, n_bins=10),
    }

    result: dict[str, Any] = {
        "n_samples": n,
        "decision_threshold": float(decision_threshold),
        "positive_class_definition": "1 = GRADABLE (sufficient quality for screening); 0 = UNGRADABLE",
        "gt_distribution": {
            "gt_0_ungradable": total_gt0,
            "gt_1_gradable": total_gt1,
            "gradable_prevalence": float(total_gt1 / n),
        },
        "rates": {
            "accuracy": accuracy,
            "false_acceptance_rate_far": far,
            "strict_false_rejection_rate_frr": strict_frr,
            "sensitivity_gradable_recall": sensitivity,
            "specificity_ungradable_recall": specificity,
        },
        "per_class": {
            "ungradable_0": {
                "precision": prec_0,
                "recall_specificity": rec_0,
                "f1": f1_0,
                "support": total_gt0,
            },
            "gradable_1": {
                "precision": prec_1,
                "recall_sensitivity": rec_1,
                "f1": f1_1,
                "support": total_gt1,
            },
            "macro_f1": macro_f1,
        },
        "confusion_matrix_2x2": {
            "rows": ["GT_0_UNGRADABLE", "GT_1_GRADABLE"],
            "cols": ["PRED_0_UNGRADABLE", "PRED_1_GRADABLE"],
            "matrix": [[tn, fp], [fn, tp]],
        },
        "metric_definitions": {
            "false_acceptance_rate_far": {
                "numerator": fp,
                "denominator": total_gt0,
                "formula": "FP / (TN + FP) = count(GT==0 and Pred==1) / count(GT==0)",
            },
            "strict_false_rejection_rate_frr": {
                "numerator": fn,
                "denominator": total_gt1,
                "formula": "FN / (TP + FN) = count(GT==1 and Pred==0) / count(GT==1)",
            },
            "sensitivity": {
                "numerator": tp,
                "denominator": total_gt1,
                "formula": "TP / (TP + FN) == 1 - strict_FRR",
            },
            "specificity": {
                "numerator": tn,
                "denominator": total_gt0,
                "formula": "TN / (TN + FP) == 1 - FAR",
            },
        },
        "ranking_metrics": ranking,
        "calibration_diagnostics": calibration_diagnostics,
    }

    if abstention_cfg is not None and abstention_cfg.enabled:
        decisions = apply_research_abstention_policy(ps.tolist(), abstention_cfg)
        col_map = {"RESEARCH_UNGRADABLE": 0, "RESEARCH_REVIEW": 1, "RESEARCH_GRADABLE": 2}
        cm_2x3 = np.zeros((2, 3), dtype=np.int64)
        for y_val, dec in zip(ys.tolist(), decisions):
            cm_2x3[y_val, col_map[dec]] += 1
        gt0_grad = int(cm_2x3[0, 2])
        gt1_stop = int(cm_2x3[1, 0] + cm_2x3[1, 1])
        gt1_hard = int(cm_2x3[1, 0])
        review_tot = int(cm_2x3[0, 1] + cm_2x3[1, 1])
        result["research_abstention_policy"] = {
            "thresholds": {
                "ungradable_upper_prob": abstention_cfg.ungradable_upper_prob,
                "gradable_lower_prob": abstention_cfg.gradable_lower_prob,
            },
            "far_auto_accept": _safe_div(gt0_grad, total_gt0),
            "strict_frr_stop_or_review": _safe_div(gt1_stop, total_gt1),
            "hard_reject_frr_ungradable_only": _safe_div(gt1_hard, total_gt1),
            "review_rate_overall": _safe_div(review_tot, n),
            "review_rate_gt0": _safe_div(int(cm_2x3[0, 1]), total_gt0),
            "review_rate_gt1": _safe_div(int(cm_2x3[1, 1]), total_gt1),
            "confusion_matrix_2x3": {
                "rows": ["GT_0_UNGRADABLE", "GT_1_GRADABLE"],
                "cols": ["RESEARCH_UNGRADABLE", "RESEARCH_REVIEW", "RESEARCH_GRADABLE"],
                "matrix": cm_2x3.tolist(),
            },
        }

    if latencies_ms:
        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        result["latency_ms"] = {
            "mean": float(np.mean(lat_arr)),
            "median": float(np.median(lat_arr)),
            "p95": float(np.percentile(lat_arr, 95)),
            "total_sec": float(np.sum(lat_arr) / 1000.0),
        }

    return result


class TemperatureScaler(nn.Module):
    """
    Post-hoc single-parameter temperature scaling for binary logits `[N, 2]`.

    Strictly enforces fitting only on validation data (`split_name == "validation"`).
    """

    def __init__(self, initial_temperature: float = 1.0) -> None:
        super().__init__()
        if initial_temperature <= 0.0:
            raise ValueError(f"Temperature must be > 0, got {initial_temperature}")
        self.log_temperature = nn.Parameter(
            torch.tensor([float(np.log(initial_temperature))], dtype=torch.float32)
        )
        self.is_fitted: bool = False
        self.fitted_split: str | None = None
        self.val_nll_before: float | None = None
        self.val_nll_after: float | None = None

    @property
    def temperature(self) -> float:
        return float(torch.exp(self.log_temperature).item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        temp = torch.exp(self.log_temperature).clamp(min=0.05, max=20.0)
        return logits / temp

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        split_name: str = "validation",
        max_iter: int = 50,
    ) -> dict[str, Any]:
        """Optimize scalar temperature via LBFGS strictly on validation logits."""
        if split_name != "validation":
            raise ValueError(
                f"Temperature calibration must be fitted strictly on 'validation', got split_name={split_name!r}"
            )
        if logits.ndim != 2 or logits.shape[1] != 2:
            raise ValueError(f"Expected logits shape [N, 2], got {tuple(logits.shape)}")
        if len(logits) == 0:
            raise ValueError("Cannot fit TemperatureScaler on empty validation set")

        device = logits.device
        self.to(device)
        labels_long = labels.long().to(device)
        nll_before = float(F.cross_entropy(logits, labels_long).item())

        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.1, max_iter=max_iter)

        def _closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels_long)
            loss.backward()
            return loss

        optimizer.step(_closure)
        with torch.no_grad():
            self.log_temperature.clamp_(min=float(np.log(0.05)), max=float(np.log(20.0)))
            nll_after = float(F.cross_entropy(self.forward(logits), labels_long).item())

        self.is_fitted = True
        self.fitted_split = split_name
        self.val_nll_before = nll_before
        self.val_nll_after = nll_after
        return self.to_metadata()

    def predict_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Return calibrated softmax probabilities `[N, 2]` without mutating raw logits."""
        with torch.no_grad():
            return torch.softmax(self.forward(logits), dim=1)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "method": "temperature_scaling",
            "is_fitted": self.is_fitted,
            "fitted_split": self.fitted_split,
            "temperature": self.temperature,
            "val_nll_before": self.val_nll_before,
            "val_nll_after": self.val_nll_after,
        }

    @classmethod
    def from_metadata(cls, meta: dict[str, Any]) -> "TemperatureScaler":
        temp = float(meta.get("temperature", 1.0))
        scaler = cls(initial_temperature=temp)
        scaler.is_fitted = bool(meta.get("is_fitted", False))
        scaler.fitted_split = meta.get("fitted_split")
        scaler.val_nll_before = meta.get("val_nll_before")
        scaler.val_nll_after = meta.get("val_nll_after")
        return scaler
