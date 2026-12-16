"""
Task 2.4.7: Read-only DeepDRiD vs EyeQ Generalization, Calibration Drift, and
Subgroup Analysis (Frozen Checkpoints & Thresholds).

Generates:
- research/iqa/external_validation/cross_dataset_comparison.csv
- research/iqa/external_validation/calibration_drift_analysis.csv
- research/iqa/external_validation/generalization_figures/*.png
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _fmt_ci(ci_dict: dict[str, Any] | None, key: str) -> tuple[float | None, float | None]:
    if not ci_dict or key not in ci_dict or ci_dict[key] is None:
        return None, None
    return ci_dict[key].get("ci95_low"), ci_dict[key].get("ci95_high")


def build_cross_dataset_comparison(
    dd_report: dict[str, Any],
    eyeq_report: dict[str, Any],
    dd_eff_eval: dict[str, Any],
    dd_mob_eval: dict[str, Any],
) -> pd.DataFrame:
    """Assemble verified side-by-side metrics across DeepDRiD Eval and EyeQ Eval A & B."""
    rows: list[dict[str, Any]] = []

    # 1. DeepDRiD OpenCV baseline
    ocv_dd = dd_report["opencv_baseline"]["evaluation_official"]
    rows.append(
        {
            "dataset": "DeepDRiD_Eval",
            "evaluation_variant": "Official_Binary_0_vs_1",
            "model": "opencv_heuristic",
            "policy": "cv_heuristic",
            "n_samples": ocv_dd["n_samples"],
            "gradable_prevalence": ocv_dd["gt_1"] / ocv_dd["n_samples"],
            "t_low": None,
            "t_high": None,
            "far": ocv_dd["far"],
            "far_ci95_low": None,
            "far_ci95_high": None,
            "strict_frr": ocv_dd["strict_frr"],
            "strict_frr_ci95_low": None,
            "strict_frr_ci95_high": None,
            "hard_reject_frr": ocv_dd["hard_reject_frr"],
            "hard_reject_frr_ci95_low": None,
            "hard_reject_frr_ci95_high": None,
            "review_rate": ocv_dd["review_rate"],
            "coverage": ocv_dd["automatic_coverage"],
            "selective_acc": ocv_dd["accuracy_on_automated"],
            "selective_macro_f1": ocv_dd["automated_subset_macro_f1"],
            "gate_macro_f1": ocv_dd["automated_gate_macro_f1"],
            "auroc": ocv_dd["auroc_gradable"],
            "auprc_gradable": ocv_dd["auprc_gradable"],
            "nll_cal": None,
            "brier_cal": None,
            "ece_cal": None,
            "nll_raw": None,
            "ece_raw": None,
            "cm_2x3": json.dumps(ocv_dd["counts_2x3"]),
        }
    )

    # 2. DeepDRiD CNN policies
    dd_eval_jsons = {"efficientnet_b0": dd_eff_eval, "mobilenet_v3_large": dd_mob_eval}
    for m_key in ("efficientnet_b0", "mobilenet_v3_large"):
        raw_diag = dd_eval_jsons[m_key]["raw_probabilities_metrics"]["calibration_diagnostics"]
        cal_diag = dd_eval_jsons[m_key]["calibrated_probabilities_metrics"]["calibration_diagnostics"]
        for pol in dd_report["models"][m_key]["frozen_policies"]:
            pname = pol["policy_name"]
            if pname not in ("binary_default_050", "safety_far15_hfrr10", "safety_far10_hfrr10"):
                continue
            pol_norm = "binary_050" if pname == "binary_default_050" else pname
            ev = pol["evaluation_results"]["official_full"]
            r = ev["rates"]
            rk = ev["ranking_metrics"]
            ci = pol["evaluation_ci95"]
            far_lo, far_hi = _fmt_ci(ci, "far")
            sfrr_lo, sfrr_hi = _fmt_ci(ci, "strict_frr")
            hfrr_lo, hfrr_hi = _fmt_ci(ci, "hard_reject_frr")
            rows.append(
                {
                    "dataset": "DeepDRiD_Eval",
                    "evaluation_variant": "Official_Binary_0_vs_1",
                    "model": m_key,
                    "policy": pol_norm,
                    "n_samples": ev["n_samples"],
                    "gradable_prevalence": ev["gt_distribution"]["gt_1_gradable"] / ev["n_samples"],
                    "t_low": pol["frozen_thresholds"]["ungradable_upper_prob"],
                    "t_high": pol["frozen_thresholds"]["gradable_lower_prob"],
                    "far": r["far"],
                    "far_ci95_low": far_lo,
                    "far_ci95_high": far_hi,
                    "strict_frr": r["strict_frr"],
                    "strict_frr_ci95_low": sfrr_lo,
                    "strict_frr_ci95_high": sfrr_hi,
                    "hard_reject_frr": r["hard_reject_frr"],
                    "hard_reject_frr_ci95_low": hfrr_lo,
                    "hard_reject_frr_ci95_high": hfrr_hi,
                    "review_rate": r["review_rate"],
                    "coverage": r["automatic_coverage"],
                    "selective_acc": r["accuracy_on_automated"],
                    "selective_macro_f1": r["automated_subset_macro_f1"],
                    "gate_macro_f1": r["automated_gate_macro_f1"],
                    "auroc": rk["auroc_gradable"],
                    "auprc_gradable": rk["auprc_gradable"],
                    "nll_cal": cal_diag["nll"],
                    "brier_cal": cal_diag["brier_score"],
                    "ece_cal": cal_diag["ece_10_bins"],
                    "nll_raw": raw_diag["nll"],
                    "ece_raw": raw_diag["ece_10_bins"],
                    "cm_2x3": json.dumps(ev["counts_2x3"]["matrix"]),
                }
            )

    # 3. EyeQ OpenCV & CNNs (Eval A & Eval B)
    for eval_key, variant_label in (
        ("binary_A_good_usable_vs_reject", "EyeQ_EvalA_GoodUsable_vs_Reject"),
        ("binary_B_good_vs_reject_excl_usable", "EyeQ_EvalB_Good_vs_Reject"),
    ):
        ocv_eq = eyeq_report["models"]["opencv_heuristic"]["full_cohort"][eval_key]
        ocv_r = ocv_eq["rates"]
        ocv_rk = ocv_eq["ranking_metrics"]
        rows.append(
            {
                "dataset": "EyeQ_Test",
                "evaluation_variant": variant_label,
                "model": "opencv_heuristic",
                "policy": "cv_heuristic",
                "n_samples": ocv_eq["n_samples"],
                "gradable_prevalence": ocv_eq["gt_distribution"]["gradable_prevalence"],
                "t_low": None,
                "t_high": None,
                "far": ocv_r["far"],
                "far_ci95_low": None,
                "far_ci95_high": None,
                "strict_frr": ocv_r["strict_frr"],
                "strict_frr_ci95_low": None,
                "strict_frr_ci95_high": None,
                "hard_reject_frr": ocv_r["hard_reject_frr"],
                "hard_reject_frr_ci95_low": None,
                "hard_reject_frr_ci95_high": None,
                "review_rate": ocv_r["review_rate"],
                "coverage": ocv_r["automatic_coverage"],
                "selective_acc": ocv_r["accuracy_on_automated"],
                "selective_macro_f1": ocv_r["automated_subset_macro_f1"],
                "gate_macro_f1": ocv_r["automated_gate_macro_f1"],
                "auroc": ocv_rk["auroc_gradable"],
                "auprc_gradable": ocv_rk["auprc_gradable"],
                "nll_cal": ocv_rk["nll"],
                "brier_cal": ocv_rk["brier_score"],
                "ece_cal": ocv_rk["ece_10_bins"],
                "nll_raw": ocv_rk["nll"],
                "ece_raw": ocv_rk["ece_10_bins"],
                "cm_2x3": json.dumps(ocv_eq["counts_2x3"]["matrix"]),
            }
        )
        for m_key in ("efficientnet_b0", "mobilenet_v3_large"):
            for pol in eyeq_report["models"][m_key]["policies"]:
                ev = pol["full_cohort"][eval_key]
                r = ev["rates"]
                rk = ev["ranking_metrics"]
                eraw = ev["raw_calibration_diagnostics"]
                ci = pol["ci95_binary_A"] if eval_key.startswith("binary_A") else pol["ci95_binary_B"]
                far_lo, far_hi = _fmt_ci(ci, "far")
                sfrr_lo, sfrr_hi = _fmt_ci(ci, "strict_frr")
                hfrr_lo, hfrr_hi = _fmt_ci(ci, "hard_reject_frr")
                rows.append(
                    {
                        "dataset": "EyeQ_Test",
                        "evaluation_variant": variant_label,
                        "model": m_key,
                        "policy": pol["policy_name"],
                        "n_samples": ev["n_samples"],
                        "gradable_prevalence": ev["gt_distribution"]["gt_1_gradable"] / ev["n_samples"],
                        "t_low": pol["thresholds"]["t_low"],
                        "t_high": pol["thresholds"]["t_high"],
                        "far": r["far"],
                        "far_ci95_low": far_lo,
                        "far_ci95_high": far_hi,
                        "strict_frr": r["strict_frr"],
                        "strict_frr_ci95_low": sfrr_lo,
                        "strict_frr_ci95_high": sfrr_hi,
                        "hard_reject_frr": r["hard_reject_frr"],
                        "hard_reject_frr_ci95_low": hfrr_lo,
                        "hard_reject_frr_ci95_high": hfrr_hi,
                        "review_rate": r["review_rate"],
                        "coverage": r["automatic_coverage"],
                        "selective_acc": r["accuracy_on_automated"],
                        "selective_macro_f1": r["automated_subset_macro_f1"],
                        "gate_macro_f1": r["automated_gate_macro_f1"],
                        "auroc": rk["auroc_gradable"],
                        "auprc_gradable": rk["auprc_gradable"],
                        "nll_cal": rk["nll"],
                        "brier_cal": rk["brier_score"],
                        "ece_cal": rk["ece_10_bins"],
                        "nll_raw": eraw["nll"],
                        "ece_raw": eraw["ece_10_bins"],
                        "cm_2x3": json.dumps(ev["counts_2x3"]["matrix"]),
                    }
                )

    return pd.DataFrame(rows)


def build_calibration_drift_table(
    dd_eff_df: pd.DataFrame,
    dd_mob_df: pd.DataFrame,
    eq_eff_df: pd.DataFrame,
    eq_mob_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute 10-bin reliability diagram data and score distribution summaries."""
    bins = np.linspace(0.0, 1.0, 11)
    rows: list[dict[str, Any]] = []
    dist_stats: dict[str, Any] = {}

    datasets = [
        ("DeepDRiD_Eval", "efficientnet_b0", dd_eff_df["gt_overall_quality"].to_numpy(), dd_eff_df["prob_gradable_raw"].to_numpy(), dd_eff_df["prob_gradable_calibrated"].to_numpy()),
        ("DeepDRiD_Eval", "mobilenet_v3_large", dd_mob_df["gt_overall_quality"].to_numpy(), dd_mob_df["prob_gradable_raw"].to_numpy(), dd_mob_df["prob_gradable_calibrated"].to_numpy()),
        ("EyeQ_EvalA_GoodUsable_vs_Reject", "efficientnet_b0", (eq_eff_df["quality_id"] != 2).to_numpy(dtype=int), eq_eff_df["prob_gradable_raw"].to_numpy(), eq_eff_df["prob_gradable_calibrated"].to_numpy()),
        ("EyeQ_EvalA_GoodUsable_vs_Reject", "mobilenet_v3_large", (eq_mob_df["quality_id"] != 2).to_numpy(dtype=int), eq_mob_df["prob_gradable_raw"].to_numpy(), eq_mob_df["prob_gradable_calibrated"].to_numpy()),
    ]
    eq_eff_b = eq_eff_df[eq_eff_df["quality_id"].isin([0, 2])]
    eq_mob_b = eq_mob_df[eq_mob_df["quality_id"].isin([0, 2])]
    datasets.extend(
        [
            ("EyeQ_EvalB_Good_vs_Reject", "efficientnet_b0", (eq_eff_b["quality_id"] != 2).to_numpy(dtype=int), eq_eff_b["prob_gradable_raw"].to_numpy(), eq_eff_b["prob_gradable_calibrated"].to_numpy()),
            ("EyeQ_EvalB_Good_vs_Reject", "mobilenet_v3_large", (eq_mob_b["quality_id"] != 2).to_numpy(dtype=int), eq_mob_b["prob_gradable_raw"].to_numpy(), eq_mob_b["prob_gradable_calibrated"].to_numpy()),
        ]
    )

    for ds_name, m_key, y, p_raw, p_cal in datasets:
        n = len(y)
        dist_stats[f"{ds_name}__{m_key}"] = {
            "n": int(n),
            "empirical_pos_rate": float(np.mean(y)),
            "mean_prob_raw": float(np.mean(p_raw)),
            "mean_prob_cal": float(np.mean(p_cal)),
            "median_prob_cal": float(np.median(p_cal)),
            "p25_prob_cal": float(np.percentile(p_cal, 25)),
            "p75_prob_cal": float(np.percentile(p_cal, 75)),
            "mean_bias_emp_minus_cal": float(np.mean(y) - np.mean(p_cal)),
        }
        for i in range(10):
            lo, hi = float(bins[i]), float(bins[i + 1])
            mask = (p_cal >= lo) & (p_cal <= hi) if i == 0 else (p_cal > lo) & (p_cal <= hi)
            cnt = int(np.sum(mask))
            mean_p = float(np.mean(p_cal[mask])) if cnt > 0 else None
            emp_p = float(np.mean(y[mask])) if cnt > 0 else None
            gap = float(abs(emp_p - mean_p)) if (mean_p is not None and emp_p is not None) else None
            rows.append(
                {
                    "dataset": ds_name,
                    "model": m_key,
                    "bin_idx": i,
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "count": cnt,
                    "fraction_of_samples": cnt / n,
                    "mean_pred_prob_cal": mean_p,
                    "empirical_gradable_rate": emp_p,
                    "abs_calibration_gap": gap,
                }
            )
    return pd.DataFrame(rows), dist_stats


def generate_figures(
    comp_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    dd_eff_df: pd.DataFrame,
    eq_eff_df: pd.DataFrame,
    eyeq_report: dict[str, Any],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Fig 1: Cross-Dataset AUROC & FAR-vs-StrictFRR
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    variants = ["Official_Binary_0_vs_1", "EyeQ_EvalA_GoodUsable_vs_Reject", "EyeQ_EvalB_Good_vs_Reject"]
    v_labels = ["DeepDRiD Eval\n(n=400)", "EyeQ Eval A\n(Good+Usable vs Reject)", "EyeQ Eval B\n(Good vs Reject)"]
    x = np.arange(len(variants))
    w = 0.25
    for idx, (m_key, m_lbl, col) in enumerate(
        (
            ("efficientnet_b0", "EfficientNet-B0", "#d62728"),
            ("mobilenet_v3_large", "MobileNetV3-Large", "#1f77b4"),
            ("opencv_heuristic", "OpenCV Heuristic", "#7f7f7f"),
        )
    ):
        aurocs = []
        for v in variants:
            sub = comp_df[(comp_df["evaluation_variant"] == v) & (comp_df["model"] == m_key)]
            aurocs.append(float(sub["auroc"].iloc[0]))
        axes[0].bar(x + (idx - 1) * w, aurocs, width=w, label=m_lbl, color=col, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(v_labels)
    axes[0].set_ylim(0.4, 1.02)
    axes[0].set_ylabel("AUROC")
    axes[0].set_title("Discrimination Generalization (AUROC)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")

    # Right subplot: FAR vs Strict FRR for EfficientNet & MobileNet across DeepDRiD vs EyeQ Eval A
    for ds_lbl, ds_var, ls in (("DeepDRiD", "Official_Binary_0_vs_1", "--"), ("EyeQ Eval A", "EyeQ_EvalA_GoodUsable_vs_Reject", "-")):
        for m_key, col, mk in (("efficientnet_b0", "#d62728", "o"), ("mobilenet_v3_large", "#1f77b4", "s")):
            sub = comp_df[(comp_df["evaluation_variant"] == ds_var) & (comp_df["model"] == m_key)]
            sub = sub.sort_values("far")
            axes[1].plot(sub["far"], sub["strict_frr"], linestyle=ls, marker=mk, color=col, linewidth=1.8, label=f"{m_key} ({ds_lbl})")
    axes[1].set_xlabel("False Acceptance Rate (FAR)")
    axes[1].set_ylabel("Strict False Rejection Rate (Strict FRR)")
    axes[1].set_title("Operating-Point Shift: FAR vs Strict FRR")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_cross_dataset_auroc_and_operating_shift.png", dpi=150)
    plt.close(fig)

    # Fig 2: Reliability Diagram & Probability Distribution Shift
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect Calibration")
    for ds_key, lbl, col, mk in (
        ("DeepDRiD_Eval", "EfficientNet DeepDRiD (ECE=0.078)", "#1f77b4", "o"),
        ("EyeQ_EvalA_GoodUsable_vs_Reject", "EfficientNet EyeQ Eval A (ECE=0.224)", "#d62728", "s"),
        ("EyeQ_EvalB_Good_vs_Reject", "EfficientNet EyeQ Eval B (ECE=0.203)", "#ff7f0e", "^"),
    ):
        sub = cal_df[(cal_df["dataset"] == ds_key) & (cal_df["model"] == "efficientnet_b0") & (cal_df["count"] > 0)]
        axes[0].plot(sub["mean_pred_prob_cal"], sub["empirical_gradable_rate"], marker=mk, color=col, linewidth=2, label=lbl)
    axes[0].set_title("Reliability Diagram (EfficientNet-B0 Frozen T=1.1421)")
    axes[0].set_xlabel("Mean Predicted P_cal(GRADABLE)")
    axes[0].set_ylabel("Empirical Gradable Fraction")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].hist(dd_eff_df["prob_gradable_calibrated"], bins=20, density=True, alpha=0.45, color="#1f77b4", label="DeepDRiD Eval (prev=0.45)")
    axes[1].hist(eq_eff_df["prob_gradable_calibrated"], bins=20, density=True, alpha=0.45, color="#d62728", label="EyeQ Test (prev=0.80)")
    axes[1].axvline(0.43, color="black", linestyle=":", linewidth=1.3, label="t_low=0.43")
    axes[1].axvline(0.71, color="black", linestyle="--", linewidth=1.3, label="t_high=0.71")
    axes[1].set_title("Calibrated Probability Density Shift")
    axes[1].set_xlabel("P_cal(GRADABLE)")
    axes[1].set_ylabel("Density")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_calibration_reliability_drift.png", dpi=150)
    plt.close(fig)

    # Fig 3: EyeQ 3-Tier Routing & DR Grade Subgroups (EfficientNet-B0 safety_far15_hfrr10)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    pol_eff = next(p for p in eyeq_report["models"]["efficientnet_b0"]["policies"] if p["policy_name"] == "safety_far15_hfrr10")
    fracs = np.asarray(pol_eff["routing_3x3"]["row_fractions"]) * 100.0
    tiers = ["Good\n(8,471)", "Usable\n(4,558)", "Reject\n(3,220)"]
    axes[0].bar(tiers, fracs[:, 0], color="#d62728", label="UNGRADABLE (<0.43)")
    axes[0].bar(tiers, fracs[:, 1], bottom=fracs[:, 0], color="#ffbf00", label="REVIEW_REQUIRED [0.43,0.71)")
    axes[0].bar(tiers, fracs[:, 2], bottom=fracs[:, 0] + fracs[:, 1], color="#2ca02c", label="GRADABLE (>=0.71)")
    axes[0].set_ylabel("Percentage of Tier (%)")
    axes[0].set_title("EfficientNet-B0 Routing by EyeQ Tier")
    axes[0].legend(fontsize=8, loc="upper right")

    dr_sg = pol_eff["subgroups_binary_A"]["dr_grade"]
    grades = ["0", "1", "2", "3", "4"]
    fars = [dr_sg[g]["far"] for g in grades]
    hfrrs = [dr_sg[g]["hard_reject_frr"] for g in grades]
    sfrrs = [dr_sg[g]["strict_frr"] for g in grades]
    gx = np.arange(len(grades))
    axes[1].plot(gx, fars, marker="o", color="#1f77b4", linewidth=2, label="FAR")
    axes[1].plot(gx, hfrrs, marker="s", color="#d62728", linewidth=2, label="Hard-Reject FRR")
    axes[1].plot(gx, sfrrs, marker="^", color="#ff7f0e", linewidth=2, label="Strict FRR")
    axes[1].set_xticks(gx)
    axes[1].set_xticklabels([f"DR {g}" for g in grades])
    axes[1].set_ylabel("Rate")
    axes[1].set_title("Subgroup Error Rates Across EyeQ DR Grades (Eval A)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_eyeq_3tier_and_dr_subgroups.png", dpi=150)
    plt.close(fig)

    # Fig 4: Resolution Subgroup & Dedup Sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    res_sg = pol_eff["subgroups_binary_A"]["res_group"]
    r_keys = ["width_<2600", "width_2600_3799", "width_>=3800"]
    r_lbls = ["<2600 px", "2600-3799 px", ">=3800 px"]
    rx = np.arange(len(r_keys))
    axes[0].bar(rx - 0.18, [res_sg[k]["accuracy_on_automated"] for k in r_keys], width=0.35, color="#2ca02c", label="Selective Acc")
    axes[0].bar(rx + 0.18, [res_sg[k]["hard_reject_frr"] for k in r_keys], width=0.35, color="#d62728", label="Hard-Reject FRR")
    axes[0].set_xticks(rx)
    axes[0].set_xticklabels(r_lbls)
    axes[0].set_title("EfficientNet-B0 Performance by Image Width (EyeQ)")
    axes[0].set_ylabel("Rate / Accuracy")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Full vs Dedup comparison
    full_r = pol_eff["full_cohort"]["binary_A_good_usable_vs_reject"]["rates"]
    ded_r = pol_eff["dedup_cohort"]["binary_A_good_usable_vs_reject"]["rates"]
    m_names = ["FAR", "Hard FRR", "Review Rate", "Sel Acc"]
    m_keys = ["far", "hard_reject_frr", "review_rate", "accuracy_on_automated"]
    mx = np.arange(len(m_keys))
    axes[1].bar(mx - 0.18, [full_r[k] for k in m_keys], width=0.35, color="#1f77b4", label="Full Cohort (n=16,249)")
    axes[1].bar(mx + 0.18, [ded_r[k] for k in m_keys], width=0.35, color="#ff7f0e", label="Dedup Clusters (n=16,159)")
    axes[1].set_xticks(mx)
    axes[1].set_xticklabels(m_names)
    axes[1].set_title("Duplicate Sensitivity Check (EyeQ Eval A)")
    axes[1].set_ylabel("Metric Value")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_resolution_and_dedup_sensitivity.png", dpi=150)
    plt.close(fig)


def run_generalization_analysis() -> dict[str, Any]:
    with open("outputs/iqa_experiments/threshold_analysis/task_2_3_4_report.json", encoding="utf-8") as f:
        dd_report = json.load(f)
    with open("outputs/iqa_external/eyeq/eyeq_external_validation_report.json", encoding="utf-8") as f:
        eyeq_report = json.load(f)
    with open("outputs/iqa_experiments/efficientnet_b0_224_b8/evaluation_metrics.json", encoding="utf-8") as f:
        dd_eff_eval = json.load(f)
    with open("outputs/iqa_experiments/mobilenet_v3_large_224_b8/evaluation_metrics.json", encoding="utf-8") as f:
        dd_mob_eval = json.load(f)

    dd_eff_df = pd.read_csv("outputs/iqa_experiments/efficientnet_b0_224_b8/evaluation_predictions.csv")
    dd_mob_df = pd.read_csv("outputs/iqa_experiments/mobilenet_v3_large_224_b8/evaluation_predictions.csv")
    eq_eff_df = pd.read_csv("outputs/iqa_external/eyeq/predictions_efficientnet_b0.csv")
    eq_mob_df = pd.read_csv("outputs/iqa_external/eyeq/predictions_mobilenet_v3_large.csv")

    out_dir = Path("research/iqa/external_validation")
    comp_df = build_cross_dataset_comparison(dd_report, eyeq_report, dd_eff_eval, dd_mob_eval)
    comp_df.to_csv(out_dir / "cross_dataset_comparison.csv", index=False)

    cal_df, dist_stats = build_calibration_drift_table(dd_eff_df, dd_mob_df, eq_eff_df, eq_mob_df)
    cal_df.to_csv(out_dir / "calibration_drift_analysis.csv", index=False)

    generate_figures(comp_df, cal_df, dd_eff_df, eq_eff_df, eyeq_report, out_dir / "generalization_figures")
    return {"comparison_rows": len(comp_df), "calibration_rows": len(cal_df), "dist_stats": dist_stats}


if __name__ == "__main__":
    res = run_generalization_analysis()
    print(json.dumps(res, indent=2))
