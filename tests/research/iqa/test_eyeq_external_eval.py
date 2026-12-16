"""Unit tests for EyeQ frozen zero-shot external validation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.iqa.eyeq_external_eval import (
    build_dedup_sample_mask,
    compute_3x3_eyeq_routing,
    compute_opencv_binary_metrics,
    verify_frozen_checkpoints,
)


def test_3x3_eyeq_routing_counts():
    q_ids = np.array([0, 0, 1, 1, 2, 2])
    probs = np.array([0.80, 0.55, 0.30, 0.55, 0.20, 0.85])
    out = compute_3x3_eyeq_routing(q_ids, probs, t_low=0.43, t_high=0.71)
    assert out["counts"] == [
        [0, 1, 1],  # Good: 0.55->REV, 0.80->GRAD
        [1, 1, 0],  # Usable: 0.30->UNGRAD, 0.55->REV
        [1, 0, 1],  # Reject: 0.20->UNGRAD, 0.85->GRAD
    ]


def test_opencv_binary_metrics_exact():
    y = np.array([0, 0, 1, 1])
    st = np.array(["UNGRADABLE", "GRADABLE", "REVIEW_REQUIRED", "GRADABLE"])
    sc = np.array([0.1, 0.8, 0.4, 0.9])
    m = compute_opencv_binary_metrics(y, st, sc)
    r = m["rates"]
    assert pytest.approx(r["far"]) == 0.5
    assert pytest.approx(r["strict_frr"]) == 0.5
    assert pytest.approx(r["hard_reject_frr"]) == 0.0
    assert pytest.approx(r["review_rate"]) == 0.25
    assert pytest.approx(r["automatic_coverage"]) == 0.75


def test_build_dedup_sample_mask(tmp_path: Path):
    dup_csv = tmp_path / "dup.csv"
    pd.DataFrame(
        [
            {"sample_id_a": "s1", "sample_id_b": "s2"},
            {"sample_id_a": "s2", "sample_id_b": "s3"},
        ]
    ).to_csv(dup_csv, index=False)
    sids = pd.Series(["s1", "s2", "s3", "s4"])
    mask = build_dedup_sample_mask(sids, dup_csv)
    assert mask.tolist() == [True, False, False, True]


def test_verify_frozen_checkpoints_on_cpu():
    preds = verify_frozen_checkpoints(device="cpu")
    assert set(preds.keys()) == {"efficientnet_b0", "mobilenet_v3_large"}
