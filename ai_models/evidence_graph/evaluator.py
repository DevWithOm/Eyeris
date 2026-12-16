import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from ai_models.evidence_graph.clinical_schema import ClinicalEvidenceGraph
from ai_models.evidence_graph.graphsage_model import ClinicalGraphSAGE
from ai_models.evidence_graph.hgt_model import ClinicalHGT
from ai_models.evidence_graph.rgcn_model import ClinicalRGCN
from ai_models.evidence_graph.rule_baseline import RuleBasedGraphReasoner


@dataclass
class ModelEvalMetrics:
    model_name: str
    num_samples: int
    accuracy: float
    macro_f1: float
    weighted_f1: float
    referral_accuracy: float
    referral_auroc: float | None = None
    referral_auprc: float | None = None
    referral_brier_score: float | None = None
    referral_ece: float | None = None
    metric_notes: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelEvaluator:
    """
    Evaluates RuleBasedGraphReasoner, ClinicalGraphSAGE, ClinicalRGCN, and
    ClinicalHGT using patient-level splitting to prevent data leakage.
    """

    @staticmethod
    def split_by_patient(
        graphs: list[ClinicalEvidenceGraph],
        labels: list[int],
        patient_ids: list[str],
        train_ratio: float = 0.7,
        seed: int = 42,
    ) -> tuple[
        tuple[list[ClinicalEvidenceGraph], list[int]],
        tuple[list[ClinicalEvidenceGraph], list[int]],
    ]:
        if not (len(graphs) == len(labels) == len(patient_ids)):
            raise ValueError("graphs, labels, and patient_ids must have equal length.")

        unique_patients = sorted(set(patient_ids))
        if len(unique_patients) < 2:
            raise ValueError(
                "Patient-level train/test evaluation requires at least two distinct patients."
            )

        rng = random.Random(seed)
        rng.shuffle(unique_patients)

        split_idx = int(len(unique_patients) * train_ratio)
        split_idx = max(1, min(split_idx, len(unique_patients) - 1))
        train_patients = set(unique_patients[:split_idx])

        train_g, train_y = [], []
        test_g, test_y = [], []
        for g, y, pid in zip(graphs, labels, patient_ids):
            if pid in train_patients:
                train_g.append(g)
                train_y.append(y)
            else:
                test_g.append(g)
                test_y.append(y)

        return (train_g, train_y), (test_g, test_y)

    @staticmethod
    def compute_ece(y_true: list[int], y_prob: list[float], n_bins: int = 10) -> float:
        """
        Expected Calibration Error (ECE) using uniform-width binning over [0.0, 1.0].
        Each bin m covers [m/M, (m+1)/M) with 1.0 included in the final bin.
        """
        if not y_true:
            raise ValueError("Cannot compute ECE on empty inputs.")
        n = len(y_true)
        ece = 0.0
        for b in range(n_bins):
            low = b / n_bins
            high = (b + 1) / n_bins
            if b == n_bins - 1:
                indices = [i for i, p in enumerate(y_prob) if low <= p <= high]
            else:
                indices = [i for i, p in enumerate(y_prob) if low <= p < high]
            if not indices:
                continue
            bin_acc = sum(y_true[i] for i in indices) / len(indices)
            bin_conf = sum(y_prob[i] for i in indices) / len(indices)
            ece += (len(indices) / n) * abs(bin_acc - bin_conf)
        return float(ece)

    @classmethod
    def compute_metrics(
        cls,
        model_name: str,
        y_true: list[int],
        y_pred: list[int],
        ref_pred: list[bool],
        ref_probs: list[float] | None = None,
    ) -> ModelEvalMetrics:
        if not y_true:
            raise ValueError("Cannot compute evaluation metrics on empty inputs.")
        if not (len(y_true) == len(y_pred) == len(ref_pred)):
            raise ValueError("y_true, y_pred, and ref_pred must have equal length.")

        ref_true = [1 if y >= 2 else 0 for y in y_true]
        ref_pred_int = [1 if r else 0 for r in ref_pred]

        auroc: float | None = None
        auprc: float | None = None
        brier: float | None = None
        ece: float | None = None
        notes: dict[str, str] = {}

        if ref_probs is None:
            notes["probabilistic_metrics"] = "Unavailable: model did not provide referral probabilities."
        elif len(ref_probs) != len(y_true):
            notes["probabilistic_metrics"] = "Invalid: ref_probs length does not match y_true."
        elif any((not math.isfinite(p)) or p < 0.0 or p > 1.0 for p in ref_probs):
            notes["probabilistic_metrics"] = "Invalid: ref_probs contains non-finite or out-of-range [0, 1] values."
        else:
            brier = float(brier_score_loss(ref_true, ref_probs))
            ece = cls.compute_ece(ref_true, ref_probs, n_bins=10)
            if len(set(ref_true)) < 2:
                msg = "Undefined: single-class binary referral test set."
                notes["referral_auroc"] = msg
                notes["referral_auprc"] = msg
            else:
                auroc = float(roc_auc_score(ref_true, ref_probs))
                auprc = float(average_precision_score(ref_true, ref_probs))

        return ModelEvalMetrics(
            model_name=model_name,
            num_samples=len(y_true),
            accuracy=float(accuracy_score(y_true, y_pred)),
            macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            weighted_f1=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
            referral_accuracy=float(accuracy_score(ref_true, ref_pred_int)),
            referral_auroc=auroc,
            referral_auprc=auprc,
            referral_brier_score=brier,
            referral_ece=ece,
            metric_notes=notes,
        )

    def evaluate_all(
        self,
        test_graphs: list[ClinicalEvidenceGraph],
        test_labels: list[int],
        rule_baseline: RuleBasedGraphReasoner | None = None,
        graphsage: ClinicalGraphSAGE | None = None,
        rgcn: ClinicalRGCN | None = None,
        hgt: ClinicalHGT | None = None,
    ) -> list[ModelEvalMetrics]:
        if not test_graphs or not test_labels:
            raise ValueError("Cannot evaluate models on empty test_graphs or test_labels.")

        results: list[ModelEvalMetrics] = []

        if rule_baseline is not None:
            preds, refs = [], []
            for g in test_graphs:
                out = rule_baseline.reason(g)
                preds.append(out.predicted_grade)
                refs.append(out.referable_dr)
            results.append(
                self.compute_metrics("RuleBasedGraphReasoner", test_labels, preds, refs, ref_probs=None)
            )

        for name, model in [
            ("ClinicalGraphSAGE", graphsage),
            ("ClinicalRGCN", rgcn),
            ("ClinicalHGT", hgt),
        ]:
            if model is not None:
                preds, refs, probs = [], [], []
                for g in test_graphs:
                    out = model.predict(g)
                    preds.append(out["predicted_grade"])
                    p_ref = float(out["referral_probability"])
                    probs.append(p_ref)
                    refs.append(p_ref >= 0.5)
                results.append(
                    self.compute_metrics(name, test_labels, preds, refs, ref_probs=probs)
                )

        return results
