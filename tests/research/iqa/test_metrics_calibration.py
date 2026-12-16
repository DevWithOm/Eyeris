"""Unit tests for Task 2.3 IQA metrics, validation-only calibration, and research abstention."""

from __future__ import annotations

import pytest
import torch

from research.iqa.config import IQAResearchAbstentionConfig
from research.iqa.metrics import TemperatureScaler, compute_binary_iqa_metrics


def test_binary_iqa_metrics_and_explicit_definitions():
    # GT: 4 ungradable (0), 4 gradable (1)
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    # Pred @ 0.5: GT0 -> [0.1, 0.2, 0.4, 0.8] (FP=1 => FAR=0.25); GT1 -> [0.3, 0.6, 0.85, 0.9] (FN=1 => FRR=0.25)
    probs = [0.1, 0.2, 0.4, 0.8, 0.3, 0.6, 0.85, 0.9]
    res = compute_binary_iqa_metrics(y_true=y_true, probs_gradable=probs, latencies_ms=[10.0] * 8)

    assert res["rates"]["false_acceptance_rate_far"] == pytest.approx(0.25)
    assert res["rates"]["strict_false_rejection_rate_frr"] == pytest.approx(0.25)
    assert res["rates"]["sensitivity_gradable_recall"] == pytest.approx(0.75)
    assert res["rates"]["specificity_ungradable_recall"] == pytest.approx(0.75)
    assert res["per_class"]["macro_f1"] == pytest.approx(0.75)
    assert res["confusion_matrix_2x2"]["matrix"] == [[3, 1], [1, 3]]
    assert res["ranking_metrics"]["available"] is True
    assert res["ranking_metrics"]["auroc_gradable"] > 0.80
    assert res["latency_ms"]["mean"] == pytest.approx(10.0)


def test_research_abstention_policy_preserves_counts():
    y_true = [0, 0, 1, 1]
    probs = [0.15, 0.50, 0.55, 0.90]
    ab_cfg = IQAResearchAbstentionConfig(enabled=True, ungradable_upper_prob=0.40, gradable_lower_prob=0.65)
    res = compute_binary_iqa_metrics(y_true=y_true, probs_gradable=probs, abstention_cfg=ab_cfg)
    pol = res["research_abstention_policy"]
    assert pol["confusion_matrix_2x3"]["matrix"] == [[1, 1, 0], [0, 1, 1]]
    assert pol["far_auto_accept"] == pytest.approx(0.0)
    assert pol["strict_frr_stop_or_review"] == pytest.approx(0.5)
    assert pol["hard_reject_frr_ungradable_only"] == pytest.approx(0.0)


def test_temperature_scaler_enforces_validation_only_fitting():
    scaler = TemperatureScaler()
    logits = torch.tensor([[3.0, -3.0], [-2.5, 2.5], [1.5, -1.5], [-1.0, 1.0]], dtype=torch.float32)
    labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    with pytest.raises(ValueError, match="strictly on 'validation'"):
        scaler.fit(logits, labels, split_name="evaluation")

    with pytest.raises(ValueError, match="strictly on 'validation'"):
        scaler.fit(logits, labels, split_name="train")

    meta = scaler.fit(logits, labels, split_name="validation")
    assert meta["is_fitted"] is True
    assert meta["fitted_split"] == "validation"
    assert meta["temperature"] > 0.0

    cal_probs = scaler.predict_probs(logits)
    raw_probs = torch.softmax(logits, dim=1)
    assert cal_probs.shape == raw_probs.shape
    assert torch.allclose(cal_probs.sum(dim=1), torch.ones(4), atol=1e-5)
