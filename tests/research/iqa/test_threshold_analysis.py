"""Unit tests for Task 2.3.4 validation-only threshold & abstention analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from research.iqa.threshold_analysis import (
    ThresholdPolicySpec,
    calibrated_to_raw_threshold,
    compute_patient_clustered_bootstrap_cis,
    compute_three_state_metrics,
    select_thresholds_on_validation,
)


def test_three_state_metrics_exact_counts_and_rates():
    # N=8: 4 GT0, 4 GT1
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    probs = [0.10, 0.25, 0.50, 0.80, 0.20, 0.45, 0.70, 0.90]
    # Thresholds (0.30, 0.65):
    # GT0: 0.10->UNGRAD, 0.25->UNGRAD, 0.50->REV, 0.80->GRAD  => [2, 1, 1]
    # GT1: 0.20->UNGRAD, 0.45->REV, 0.70->GRAD, 0.90->GRAD   => [1, 1, 2]
    m = compute_three_state_metrics(y_true, probs, ungradable_upper_prob=0.30, gradable_lower_prob=0.65)
    assert m["counts_2x3"]["matrix"] == [[2, 1, 1], [1, 1, 2]]
    r = m["rates"]
    assert pytest.approx(r["far"]) == 1 / 4
    assert pytest.approx(r["strict_frr"]) == 2 / 4
    assert pytest.approx(r["hard_reject_frr"]) == 1 / 4
    assert pytest.approx(r["review_rate"]) == 2 / 8
    assert pytest.approx(r["automatic_coverage"]) == 6 / 8
    # Automated calls = [UNGRAD(2 GT0, 1 GT1), GRAD(1 GT0, 2 GT1)] => 4/6 correct
    assert pytest.approx(r["accuracy_on_automated"]) == 4 / 6
    # Automated gate STOP={UNGRAD+REV} vs GRAD: GT0 stopped=3/4, GT1 accepted=2/4 => 5/8
    assert pytest.approx(r["accuracy_automated_gate"]) == 5 / 8


def test_validation_only_leakage_guard_rejects_evaluation_split():
    bad_df = pd.DataFrame(
        {
            "split": ["evaluation", "evaluation"],
            "patient_id": ["p1", "p2"],
            "gt_overall_quality": [0, 1],
            "prob_gradable_calibrated": [0.2, 0.8],
        }
    )
    spec = ThresholdPolicySpec(
        policy_name="safe",
        description="test",
        objective_type="constrained_max_coverage",
        max_far=0.15,
        max_hard_reject_frr=0.10,
    )
    with pytest.raises(ValueError, match="Leakage guard triggered"):
        select_thresholds_on_validation(bad_df, spec)


def test_constrained_optimizer_satisfies_caps_and_maximizes_coverage():
    rng = np.random.default_rng(7)
    n0, n1 = 100, 100
    y = np.array([0] * n0 + [1] * n1)
    p = np.concatenate([rng.uniform(0.05, 0.70, size=n0), rng.uniform(0.25, 0.95, size=n1)])
    df = pd.DataFrame(
        {
            "split": ["validation"] * len(y),
            "patient_id": [f"pt_{i // 4}" for i in range(len(y))],
            "gt_overall_quality": y,
            "prob_gradable_calibrated": p,
        }
    )
    spec = ThresholdPolicySpec(
        policy_name="safety_far10_hfrr10",
        description="test",
        objective_type="constrained_max_coverage",
        max_far=0.10,
        max_hard_reject_frr=0.10,
        min_coverage=0.40,
    )
    res = select_thresholds_on_validation(df, spec)
    assert res["feasible"] is True
    assert res["validation_metrics"]["rates"]["far"] <= 0.10 + 1e-12
    assert res["validation_metrics"]["rates"]["hard_reject_frr"] <= 0.10 + 1e-12
    t_low = res["frozen_thresholds"]["ungradable_upper_prob"]
    t_high = res["frozen_thresholds"]["gradable_lower_prob"]
    assert 0.0 <= t_low <= t_high <= 1.0


def test_patient_clustered_bootstrap_cis_and_temp_inversion():
    df = pd.DataFrame(
        {
            "patient_id": ["p1", "p1", "p2", "p2", "p3", "p3", "p4", "p4", "p5", "p5"],
            "gt_overall_quality": [0, 0, 1, 1, 0, 1, 0, 1, 0, 1],
            "prob_gradable_calibrated": [0.1, 0.2, 0.8, 0.9, 0.3, 0.7, 0.6, 0.85, 0.15, 0.4],
        }
    )
    cis = compute_patient_clustered_bootstrap_cis(df, 0.35, 0.65, n_bootstrap=50, seed=42)
    for key in ("far", "strict_frr", "review_rate", "automatic_coverage", "auroc_gradable"):
        entry = cis[key]
        assert entry["ci95_low"] <= entry["point"] <= entry["ci95_high"]

    # Temp inversion sanity check
    p_raw = calibrated_to_raw_threshold(0.75, temperature=1.5)
    logit_raw = np.log(p_raw / (1.0 - p_raw))
    p_cal_back = 1.0 / (1.0 + np.exp(-logit_raw / 1.5))
    assert pytest.approx(p_cal_back, abs=1e-6) == 0.75
