"""Tests verifying Task 2.4.7 DeepDRiD vs EyeQ generalization synthesis CSVs and figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def test_task_2_4_7_artifacts_exist_and_consistent():
    ext_dir = Path("research/iqa/external_validation")
    comp = pd.read_csv(ext_dir / "cross_dataset_comparison.csv")
    cal = pd.read_csv(ext_dir / "calibration_drift_analysis.csv")
    assert len(comp) == 21
    assert set(comp["dataset"]) == {"DeepDRiD_Eval", "EyeQ_Test"}
    assert set(comp["evaluation_variant"]) == {
        "Official_Binary_0_vs_1",
        "EyeQ_EvalA_GoodUsable_vs_Reject",
        "EyeQ_EvalB_Good_vs_Reject",
    }
    assert (comp["auroc"] > 0.5).all()

    assert len(cal) == 60
    fig_dir = ext_dir / "generalization_figures"
    for fname in (
        "fig1_cross_dataset_auroc_and_operating_shift.png",
        "fig2_calibration_reliability_drift.png",
        "fig3_eyeq_3tier_and_dr_subgroups.png",
        "fig4_resolution_and_dedup_sensitivity.png",
    ):
        assert (fig_dir / fname).is_file() and (fig_dir / fname).stat().st_size > 10000
