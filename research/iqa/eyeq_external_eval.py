"""
Frozen Zero-Shot External Validation on EyeQ Test Cohort (Task 2.4.6).

Strict zero-shot guarantees:
- Loads frozen Task 2.3.4 checkpoints (`EfficientNet-B0`, `MobileNetV3-Large`) and
  frozen validation-selected thresholds without any training, fine-tuning,
  recalibration, or threshold adjustment on EyeQ.
- Preserves EyeQ's 3-tier annotations (`0=Good`, `1=Usable`, `2=Reject`) as primary
  routing outputs and evaluates Binary A (`Good+Usable` vs `Reject`) and Binary B
  (`Good` vs `Reject`, excluding `Usable`) separately.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

from research.iqa.inference import IQAResearchPredictor
from research.iqa.metrics import _prf, _safe_div, compute_brier_score, compute_ece
from research.iqa.threshold_analysis import (
    classify_three_state,
    compute_nll,
    compute_patient_clustered_bootstrap_cis,
    compute_three_state_metrics,
)
from scripts.iqa.audit_utils import cluster_duplicate_indices


FROZEN_MODELS = {
    "efficientnet_b0": {
        "checkpoint": Path("outputs/iqa_experiments/efficientnet_b0_224_b8/best_model.pt"),
        "expected_sha256": "d5bda7b235e406e23f63984a2307e5fd34b68aceae4025b39f59342a94593bcc",
        "expected_temp": 1.142054,
        "policies": [
            ("binary_050", 0.50, 0.50),
            ("safety_far15_hfrr10", 0.43, 0.71),
            ("safety_far10_hfrr10", 0.43, 0.76),
        ],
    },
    "mobilenet_v3_large": {
        "checkpoint": Path("outputs/iqa_experiments/mobilenet_v3_large_224_b8/best_model.pt"),
        "expected_sha256": "099bacbeabe5c764eec6bd52c37218a1fa83bab14f715e7d94bd8f59042cffe8",
        "expected_temp": 1.387711,
        "policies": [
            ("binary_050", 0.50, 0.50),
            ("safety_far15_hfrr10", 0.37, 0.67),
            ("safety_far10_hfrr10", 0.37, 0.76),
        ],
    },
}


def _opencv_worker(item: tuple[str, str]) -> dict[str, Any]:
    from src.vision.quality import assess_quality

    sid, img_path = item
    t0 = time.perf_counter()
    res = assess_quality(img_path)
    ms = (time.perf_counter() - t0) * 1000.0
    return {
        "sample_id": sid,
        "opencv_status": str(res["status"]),
        "opencv_quality_score": float(res["quality_score"]),
        "opencv_blur_score": float(res.get("blur_score", 0.0)),
        "opencv_illumination_score": float(res.get("illumination_score", 0.0)),
        "opencv_fov_score": float(res.get("fov_score", 0.0)),
        "opencv_reason_codes": ";".join(res.get("reason_codes") or []),
        "opencv_latency_ms": round(ms, 3),
    }


def _load_image_tensor(args: tuple[str, Any]) -> tuple[str, torch.Tensor]:
    path_str, transform = args
    with Image.open(path_str) as im:
        tensor = transform(im.convert("RGB"))
    return path_str, tensor


def verify_frozen_checkpoints(device: str = "cuda") -> dict[str, IQAResearchPredictor]:
    """Load both frozen checkpoints strictly and verify SHA-256, temperature, and preprocessing."""
    predictors: dict[str, IQAResearchPredictor] = {}
    for key, spec in FROZEN_MODELS.items():
        ckpt = spec["checkpoint"]
        if not ckpt.is_file():
            raise FileNotFoundError(f"Frozen checkpoint missing: {ckpt}")
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if sha != spec["expected_sha256"]:
            raise RuntimeError(f"{key} SHA-256 mismatch: {sha} != {spec['expected_sha256']}")
        pred = IQAResearchPredictor(ckpt, device=device)
        temp = float(pred.calibration_meta["temperature"])
        if abs(temp - spec["expected_temp"]) > 1e-4:
            raise RuntimeError(f"{key} temperature mismatch: {temp} != {spec['expected_temp']}")
        prep = pred.preprocessing
        if prep.get("image_size") != [224, 224] or prep.get("crop_borders") is not False or prep.get("color_space") != "RGB":
            raise RuntimeError(f"{key} preprocessing parity failed: {prep}")
        predictors[key] = pred
    return predictors


def run_cnn_inference(
    manifest_df: pd.DataFrame,
    predictors: dict[str, IQAResearchPredictor],
    images_dir: Path,
    out_dir: Path,
    batch_size: int = 64,
    decode_workers: int = 8,
) -> dict[str, pd.DataFrame]:
    """Run shared-batch frozen CNN inference on all EyeQ images without modifying checkpoints."""
    eff_csv = out_dir / "predictions_efficientnet_b0.csv"
    mob_csv = out_dir / "predictions_mobilenet_v3_large.csv"
    if eff_csv.is_file() and mob_csv.is_file():
        e_df = pd.read_csv(eff_csv)
        m_df = pd.read_csv(mob_csv)
        if len(e_df) == len(manifest_df) and len(m_df) == len(manifest_df):
            return {"efficientnet_b0": e_df, "mobilenet_v3_large": m_df}

    transform = predictors["efficientnet_b0"].transform
    paths = [str(images_dir / fn) for fn in manifest_df["eyeq_image_filename"]]
    n = len(paths)

    per_model_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in predictors}
    with concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_paths = paths[start:end]
            decoded = list(pool.map(_load_image_tensor, [(p, transform) for p in batch_paths]))
            batch_tensor = torch.stack([t for _, t in decoded], dim=0)

            for m_key, pred in predictors.items():
                logits, ms = pred.predict_logits_batch(batch_tensor)
                raw_probs = torch.softmax(logits, dim=1).numpy()
                cal_probs = pred.scaler.to("cpu").predict_probs(logits).numpy() if pred.scaler is not None else raw_probs
                per_img_ms = ms / float(end - start)
                for idx in range(end - start):
                    row_meta = manifest_df.iloc[start + idx]
                    per_model_rows[m_key].append(
                        {
                            "sample_id": row_meta["sample_id"],
                            "eyeq_image_filename": row_meta["eyeq_image_filename"],
                            "patient_id": row_meta["patient_id"],
                            "eye_side": row_meta["eye_side"],
                            "quality_id": int(row_meta["quality_id"]),
                            "quality_label": row_meta["quality_label"],
                            "dr_grade": int(row_meta["dr_grade"]),
                            "width": int(row_meta["width"]),
                            "height": int(row_meta["height"]),
                            "file_size_bytes": int(row_meta["file_size_bytes"]),
                            "logit_0_ungradable": float(logits[idx, 0].item()),
                            "logit_1_gradable": float(logits[idx, 1].item()),
                            "prob_ungradable_raw": float(raw_probs[idx, 0]),
                            "prob_gradable_raw": float(raw_probs[idx, 1]),
                            "prob_ungradable_calibrated": float(cal_probs[idx, 0]),
                            "prob_gradable_calibrated": float(cal_probs[idx, 1]),
                            "batch_latency_ms_per_img": round(per_img_ms, 4),
                        }
                    )

    out_dfs: dict[str, pd.DataFrame] = {}
    for m_key, rows in per_model_rows.items():
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"predictions_{m_key}.csv", index=False)
        out_dfs[m_key] = df
    return out_dfs


def run_opencv_inference(
    manifest_df: pd.DataFrame,
    images_dir: Path,
    out_dir: Path,
    max_workers: int = 2,
) -> pd.DataFrame:
    """Run legacy production OpenCV `assess_quality` baseline across EyeQ images."""
    ocv_csv = out_dir / "predictions_opencv.csv"
    if ocv_csv.is_file():
        df = pd.read_csv(ocv_csv)
        if len(df) == len(manifest_df):
            return df

    tasks = [
        (str(r["sample_id"]), str(images_dir / str(r["eyeq_image_filename"])))
        for _, r in manifest_df.iterrows()
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        rows = list(pool.map(_opencv_worker, tasks, chunksize=64))
    df = pd.DataFrame(rows)
    df.to_csv(ocv_csv, index=False)
    return df


def compute_3x3_eyeq_routing(
    quality_ids: np.ndarray,
    probs_gradable: np.ndarray,
    t_low: float,
    t_high: float,
) -> dict[str, Any]:
    """Preserve EyeQ's 3 categories (Good=0, Usable=1, Reject=2) across 3 predicted actions."""
    states = classify_three_state(probs_gradable, t_low, t_high)
    mat = np.zeros((3, 3), dtype=np.int64)
    for q_id, st in zip(quality_ids.tolist(), states.tolist()):
        mat[int(q_id), int(st)] += 1
    row_pcts = (mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)).round(4).tolist()
    return {
        "rows": ["EyeQ_0_Good", "EyeQ_1_Usable", "EyeQ_2_Reject"],
        "cols": ["Pred_UNGRADABLE", "Pred_REVIEW_REQUIRED", "Pred_GRADABLE"],
        "counts": mat.tolist(),
        "row_fractions": row_pcts,
    }


def compute_opencv_binary_metrics(y_true: np.ndarray, statuses: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Compute exact 3-state & automated-gate metrics for OpenCV discrete status outputs."""
    n = int(len(y_true))
    col_map = {"UNGRADABLE": 0, "REVIEW_REQUIRED": 1, "GRADABLE": 2}
    cm = np.zeros((2, 3), dtype=np.int64)
    for y, st in zip(y_true.tolist(), statuses.tolist()):
        cm[int(y), col_map[str(st)]] += 1
    n0_u, n0_r, n0_g = int(cm[0, 0]), int(cm[0, 1]), int(cm[0, 2])
    n1_u, n1_r, n1_g = int(cm[1, 0]), int(cm[1, 1]), int(cm[1, 2])
    n0, n1 = n0_u + n0_r + n0_g, n1_u + n1_r + n1_g
    rev_tot = n0_r + n1_r
    auto_tot = n - rev_tot

    _, _, sf0 = _prf(n0_u, n1_u, n0_g)
    _, _, sf1 = _prf(n1_g, n0_g, n1_u)
    sel_mf1 = 0.5 * (sf0 + sf1) if (sf0 is not None and sf1 is not None) else None

    _, _, gf0 = _prf(n0_u + n0_r, n1_u + n1_r, n0_g)
    _, _, gf1 = _prf(n1_g, n0_g, n1_u + n1_r)
    gate_mf1 = 0.5 * (gf0 + gf1) if (gf0 is not None and gf1 is not None) else None

    return {
        "n_samples": n,
        "gt_distribution": {"gt_0_ungradable": n0, "gt_1_gradable": n1, "gradable_prevalence": float(n1 / n)},
        "counts_2x3": {"rows": ["GT_0_UNGRADABLE", "GT_1_GRADABLE"], "cols": ["UNGRADABLE", "REVIEW_REQUIRED", "GRADABLE"], "matrix": cm.tolist()},
        "rates": {
            "far": _safe_div(n0_g, n0),
            "strict_frr": _safe_div(n1_u + n1_r, n1),
            "hard_reject_frr": _safe_div(n1_u, n1),
            "gradable_auto_accept_sensitivity": _safe_div(n1_g, n1),
            "ungradable_auto_reject_specificity": _safe_div(n0_u, n0),
            "ungradable_stop_specificity": _safe_div(n0_u + n0_r, n0),
            "review_rate": _safe_div(rev_tot, n),
            "automatic_coverage": _safe_div(auto_tot, n),
            "accuracy_on_automated": _safe_div(n0_u + n1_g, auto_tot),
            "automated_subset_macro_f1": sel_mf1,
            "accuracy_automated_gate": _safe_div(n0_u + n0_r + n1_g, n),
            "automated_gate_macro_f1": gate_mf1,
        },
        "ranking_metrics": {
            "auroc_gradable": float(roc_auc_score(y_true, scores)),
            "auprc_gradable": float(average_precision_score(y_true, scores)),
            "auprc_ungradable": float(average_precision_score(1 - y_true, 1.0 - scores)),
            "nll": compute_nll(y_true, scores),
            "brier_score": compute_brier_score(y_true, scores),
            "ece_10_bins": compute_ece(y_true, scores, n_bins=10),
        },
    }


def build_dedup_sample_mask(sample_ids: pd.Series, dup_csv: Path) -> pd.Series:
    """Keep deterministic first member per verified perceptual cluster from Task 2.4.5."""
    sids = sorted(sample_ids.astype(str).tolist())
    idx_map = {s: i for i, s in enumerate(sids)}
    dup_df = pd.read_csv(dup_csv)
    pairs = [
        (idx_map[str(r["sample_id_a"])], idx_map[str(r["sample_id_b"])])
        for _, r in dup_df.iterrows()
        if str(r["sample_id_a"]) in idx_map and str(r["sample_id_b"]) in idx_map
    ]
    clusters = cluster_duplicate_indices(len(sids), pairs)
    seen_clusters: set[int] = set()
    kept_ids: set[str] = set()
    for sid, cid in zip(sids, clusters):
        if cid not in seen_clusters:
            seen_clusters.add(cid)
            kept_ids.add(sid)
    return sample_ids.astype(str).isin(kept_ids)


def plot_eyeq_3x3_routing(report: dict[str, Any], out_path: Path) -> str:
    """Plot 3x3 routing heatmaps for primary safety policies of EfficientNet-B0 and MobileNetV3."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (m_key, title) in zip(
        axes,
        (
            ("efficientnet_b0", "EfficientNet-B0 (Frozen 0.43, 0.71)"),
            ("mobilenet_v3_large", "MobileNetV3-Large (Frozen 0.37, 0.67)"),
        ),
    ):
        pol = next(p for p in report["models"][m_key]["policies"] if p["policy_name"] == "safety_far15_hfrr10")
        mat = np.asarray(pol["routing_3x3"]["counts"], dtype=np.int64)
        fracs = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1)
        im = ax.imshow(fracs, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["UNGRADABLE", "REVIEW_REQ", "GRADABLE"])
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["EyeQ Good\n(8,471)", "EyeQ Usable\n(4,558)", "EyeQ Reject\n(3,220)"])
        ax.set_title(title)
        for i in range(3):
            for j in range(3):
                color = "white" if fracs[i, j] > 0.5 else "black"
                ax.text(j, i, f"{mat[i, j]}\n({100.0 * fracs[i, j]:.1f}%)", ha="center", va="center", color=color, fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def run_eyeq_external_validation(
    manifest_csv: str | Path = "research/iqa/external_validation/eyeq_extracted_images_manifest.csv",
    dup_csv: str | Path = "research/iqa/external_validation/eyeq_duplicate_audit.csv",
    images_dir: str | Path = "data/external/eyeq/images",
    out_dir: str | Path = "outputs/iqa_external/eyeq",
    summary_csv: str | Path = "research/iqa/external_validation/eyeq_external_validation_summary.csv",
    n_bootstrap: int = 2000,
    device: str = "cuda",
) -> dict[str, Any]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    img_p = Path(images_dir)

    manifest_df = pd.read_csv(manifest_csv)
    if len(manifest_df) != 16249:
        raise RuntimeError(f"Expected 16,249 EyeQ rows, found {len(manifest_df)}")

    predictors = verify_frozen_checkpoints(device=device)
    cnn_preds = run_cnn_inference(manifest_df, predictors, img_p, out_p)
    ocv_df = run_opencv_inference(manifest_df, img_p, out_p)

    dedup_mask = build_dedup_sample_mask(manifest_df["sample_id"], Path(dup_csv))

    report: dict[str, Any] = {
        "task": "EYERIS IQA Task 2.4.6 Frozen Zero-Shot External Validation on EyeQ",
        "dataset": {
            "n_total": int(len(manifest_df)),
            "n_unique_patients": int(manifest_df["patient_id"].nunique()),
            "n_dedup_clusters": int(dedup_mask.sum()),
            "quality_counts": manifest_df["quality_label"].value_counts().to_dict(),
        },
        "models": {},
        "summary_rows": [],
    }

    def _eval_binary_pair(df_sub: pd.DataFrame, t_low: float, t_high: float, is_opencv: bool = False) -> dict[str, Any]:
        # Binary A: Good+Usable (1) vs Reject (0); Binary B: Good (1) vs Reject (0), excluding Usable
        out_pair: dict[str, Any] = {}
        for label, mask_b in (
            ("binary_A_good_usable_vs_reject", pd.Series(True, index=df_sub.index)),
            ("binary_B_good_vs_reject_excl_usable", df_sub["quality_id"].isin([0, 2])),
        ):
            sub = df_sub.loc[mask_b].copy()
            y_bin = (sub["quality_id"] != 2).astype(np.int64)
            sub["gt_overall_quality"] = y_bin
            if is_opencv:
                res = compute_opencv_binary_metrics(
                    y_bin.to_numpy(), sub["opencv_status"].to_numpy(), sub["opencv_quality_score"].to_numpy()
                )
            else:
                res = compute_three_state_metrics(
                    y_bin.to_numpy(),
                    sub["prob_gradable_calibrated"].to_numpy(),
                    ungradable_upper_prob=t_low,
                    gradable_lower_prob=t_high,
                    include_ranking=True,
                )
                res["raw_calibration_diagnostics"] = {
                    "nll": compute_nll(y_bin.to_numpy(), sub["prob_gradable_raw"].to_numpy()),
                    "brier_score": compute_brier_score(y_bin.to_numpy(), sub["prob_gradable_raw"].to_numpy()),
                    "ece_10_bins": compute_ece(y_bin.to_numpy(), sub["prob_gradable_raw"].to_numpy(), n_bins=10),
                }
            out_pair[label] = res
        return out_pair

    # Fast exact patient-clustered bootstrap CIs via (n_patients, 6) count matrix
    def _fast_ci_for_df(df_in: pd.DataFrame, t_low: float, t_high: float, is_opencv: bool = False) -> dict[str, Any]:
        rng = np.random.default_rng(42)
        if is_opencv:
            st_map = {"UNGRADABLE": 0, "REVIEW_REQUIRED": 1, "GRADABLE": 2}
            states = df_in["opencv_status"].map(st_map).to_numpy(dtype=np.int64)
            scores = df_in["opencv_quality_score"].to_numpy(dtype=np.float64)
        else:
            scores = df_in["prob_gradable_calibrated"].to_numpy(dtype=np.float64)
            states = classify_three_state(scores, t_low, t_high)
        y_arr = df_in["gt_overall_quality"].to_numpy(dtype=np.int64)
        _, pt_idx = np.unique(df_in["patient_id"].to_numpy(), return_inverse=True)
        n_pt = int(pt_idx.max()) + 1
        # Columns: [n0_u, n0_r, n0_g, n1_u, n1_r, n1_g]
        mat = np.zeros((n_pt, 6), dtype=np.int64)
        col = y_arr * 3 + states
        np.add.at(mat, (pt_idx, col), 1)
        idx = rng.integers(0, n_pt, size=(n_bootstrap, n_pt))
        boot = mat[idx].sum(axis=1)  # [B, 6]
        n0_u, n0_r, n0_g, n1_u, n1_r, n1_g = [boot[:, k].astype(np.float64) for k in range(6)]
        n0 = n0_u + n0_r + n0_g
        n1 = n1_u + n1_r + n1_g
        ntot = n0 + n1
        rev = n0_r + n1_r
        auto = ntot - rev

        def _ci(arr: np.ndarray, pval: float) -> dict[str, float]:
            valid = arr[np.isfinite(arr)]
            return {"point": float(pval), "ci95_low": float(np.percentile(valid, 2.5)), "ci95_high": float(np.percentile(valid, 97.5))}

        pt_sum = mat.sum(axis=0).astype(np.float64)
        pn0 = pt_sum[0] + pt_sum[1] + pt_sum[2]
        pn1 = pt_sum[3] + pt_sum[4] + pt_sum[5]
        ptot = pn0 + pn1
        pauto = ptot - (pt_sum[1] + pt_sum[4])
        with np.errstate(divide="ignore", invalid="ignore"):
            far_arr = n0_g / n0
            sfrr_arr = (n1_u + n1_r) / n1
            hfrr_arr = n1_u / n1
            rev_arr = rev / ntot
            cov_arr = auto / ntot
            sel_arr = (n0_u + n1_g) / auto
        return {
            "far": _ci(far_arr, float(pt_sum[2] / pn0)),
            "strict_frr": _ci(sfrr_arr, float((pt_sum[3] + pt_sum[4]) / pn1)),
            "hard_reject_frr": _ci(hfrr_arr, float(pt_sum[3] / pn1)),
            "review_rate": _ci(rev_arr, float((pt_sum[1] + pt_sum[4]) / ptot)),
            "automatic_coverage": _ci(cov_arr, float(pauto / ptot)),
            "accuracy_on_automated": _ci(sel_arr, float((pt_sum[0] + pt_sum[5]) / pauto)),
        }

    # 1. Evaluate CNNs
    for m_key, pred in predictors.items():
        df = cnn_preds[m_key].merge(ocv_df[["sample_id", "opencv_blur_score", "opencv_illumination_score"]], on="sample_id", how="left")
        pol_entries: list[dict[str, Any]] = []
        for pol_name, t_low, t_high in FROZEN_MODELS[m_key]["policies"]:
            routing = compute_3x3_eyeq_routing(
                df["quality_id"].to_numpy(), df["prob_gradable_calibrated"].to_numpy(), t_low, t_high
            )
            full_pair = _eval_binary_pair(df, t_low, t_high, is_opencv=False)
            dedup_pair = _eval_binary_pair(df.loc[dedup_mask], t_low, t_high, is_opencv=False)

            # Fast exact patient-clustered 95% CIs for Binary A & Binary B
            df_a = df.assign(gt_overall_quality=(df["quality_id"] != 2).astype(int))
            df_b = df.loc[df["quality_id"].isin([0, 2])].assign(gt_overall_quality=lambda d: (d["quality_id"] != 2).astype(int))
            ci_a = _fast_ci_for_df(df_a, t_low, t_high)
            ci_b = _fast_ci_for_df(df_b, t_low, t_high)

            # Subgroups (only for safety_far15_hfrr10 and binary_050)
            subgroups: dict[str, Any] = {}
            if pol_name in ("safety_far15_hfrr10", "binary_050"):
                # DR grade, eye_side, resolution group, blur/illum characteristics
                df_tmp = df_a.copy()
                df_tmp["res_group"] = np.where(df_tmp["width"] < 2600, "width_<2600", np.where(df_tmp["width"] < 3800, "width_2600_3799", "width_>=3800"))
                df_tmp["blur_group"] = np.where(df_tmp["opencv_blur_score"] < 0.45, "low_blur_score_<0.45", "higher_blur_score_>=0.45")
                for col_name in ("dr_grade", "eye_side", "res_group", "blur_group"):
                    subgroups[col_name] = {}
                    for val, grp in df_tmp.groupby(col_name):
                        if grp["gt_overall_quality"].nunique() == 2:
                            subgroups[col_name][str(val)] = compute_three_state_metrics(
                                grp["gt_overall_quality"].to_numpy(),
                                grp["prob_gradable_calibrated"].to_numpy(),
                                t_low,
                                t_high,
                                include_ranking=True,
                            )["rates"]

            pol_entries.append(
                {
                    "policy_name": pol_name,
                    "thresholds": {"t_low": t_low, "t_high": t_high},
                    "routing_3x3": routing,
                    "full_cohort": full_pair,
                    "dedup_cohort": dedup_pair,
                    "ci95_binary_A": ci_a,
                    "ci95_binary_B": ci_b,
                    "subgroups_binary_A": subgroups,
                }
            )
            for eval_key in ("binary_A_good_usable_vs_reject", "binary_B_good_vs_reject_excl_usable"):
                ev = full_pair[eval_key]
                r = ev["rates"]
                rk = ev["ranking_metrics"]
                report["summary_rows"].append(
                    {
                        "model": m_key,
                        "policy": pol_name,
                        "evaluation": eval_key,
                        "n_samples": ev["n_samples"],
                        "far": r["far"],
                        "strict_frr": r["strict_frr"],
                        "hard_reject_frr": r["hard_reject_frr"],
                        "sensitivity": r["gradable_auto_accept_sensitivity"],
                        "specificity_auto_reject": r["ungradable_auto_reject_specificity"],
                        "specificity_stop": r["ungradable_stop_specificity"],
                        "review_rate": r["review_rate"],
                        "coverage": r["automatic_coverage"],
                        "selective_acc": r["accuracy_on_automated"],
                        "selective_macro_f1": r["automated_subset_macro_f1"],
                        "gate_macro_f1": r["automated_gate_macro_f1"],
                        "auroc": rk["auroc_gradable"],
                        "auprc_gradable": rk["auprc_gradable"],
                        "auprc_chance": ev["gt_distribution"]["gt_1_gradable"] / ev["n_samples"],
                        "nll_cal": rk["nll"],
                        "brier_cal": rk["brier_score"],
                        "ece_cal": rk["ece_10_bins"],
                        "nll_raw": ev["raw_calibration_diagnostics"]["nll"],
                        "ece_raw": ev["raw_calibration_diagnostics"]["ece_10_bins"],
                    }
                )

        report["models"][m_key] = {
            "checkpoint": str(FROZEN_MODELS[m_key]["checkpoint"]),
            "sha256": FROZEN_MODELS[m_key]["expected_sha256"],
            "temperature": float(pred.calibration_meta["temperature"]),
            "mean_batch_latency_ms_per_img": float(df["batch_latency_ms_per_img"].mean()),
            "policies": pol_entries,
        }

    # 2. Evaluate OpenCV baseline comparator
    df_ocv_full = manifest_df.merge(ocv_df, on="sample_id", how="inner")
    col_map = {"UNGRADABLE": 0, "REVIEW_REQUIRED": 1, "GRADABLE": 2}
    ocv_mat = np.zeros((3, 3), dtype=np.int64)
    for q_id, st in zip(df_ocv_full["quality_id"].tolist(), df_ocv_full["opencv_status"].tolist()):
        ocv_mat[int(q_id), col_map[str(st)]] += 1
    ocv_full_pair = _eval_binary_pair(df_ocv_full, 0.0, 1.0, is_opencv=True)
    ocv_dedup_pair = _eval_binary_pair(df_ocv_full.loc[dedup_mask], 0.0, 1.0, is_opencv=True)
    report["models"]["opencv_heuristic"] = {
        "routing_3x3": {
            "rows": ["EyeQ_0_Good", "EyeQ_1_Usable", "EyeQ_2_Reject"],
            "cols": ["Pred_UNGRADABLE", "Pred_REVIEW_REQUIRED", "Pred_GRADABLE"],
            "counts": ocv_mat.tolist(),
            "row_fractions": (ocv_mat / np.maximum(ocv_mat.sum(axis=1, keepdims=True), 1)).round(4).tolist(),
        },
        "full_cohort": ocv_full_pair,
        "dedup_cohort": ocv_dedup_pair,
        "mean_latency_ms_per_img": float(df_ocv_full["opencv_latency_ms"].mean()),
    }
    for eval_key in ("binary_A_good_usable_vs_reject", "binary_B_good_vs_reject_excl_usable"):
        ev = ocv_full_pair[eval_key]
        r = ev["rates"]
        rk = ev["ranking_metrics"]
        report["summary_rows"].append(
            {
                "model": "opencv_heuristic",
                "policy": "cv_heuristic",
                "evaluation": eval_key,
                "n_samples": ev["n_samples"],
                "far": r["far"],
                "strict_frr": r["strict_frr"],
                "hard_reject_frr": r["hard_reject_frr"],
                "sensitivity": r["gradable_auto_accept_sensitivity"],
                "specificity_auto_reject": r["ungradable_auto_reject_specificity"],
                "specificity_stop": r["ungradable_stop_specificity"],
                "review_rate": r["review_rate"],
                "coverage": r["automatic_coverage"],
                "selective_acc": r["accuracy_on_automated"],
                "selective_macro_f1": r["automated_subset_macro_f1"],
                "gate_macro_f1": r["automated_gate_macro_f1"],
                "auroc": rk["auroc_gradable"],
                "auprc_gradable": rk["auprc_gradable"],
                "auprc_chance": ev["gt_distribution"]["gradable_prevalence"],
                "nll_cal": rk["nll"],
                "brier_cal": rk["brier_score"],
                "ece_cal": rk["ece_10_bins"],
                "nll_raw": rk["nll"],
                "ece_raw": rk["ece_10_bins"],
            }
        )

    report["routing_figure"] = plot_eyeq_3x3_routing(report, out_p / "eyeq_3x3_routing_matrices.png")
    pd.DataFrame(report["summary_rows"]).to_csv(summary_csv, index=False)
    with open(out_p / "eyeq_external_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    res = run_eyeq_external_validation(n_bootstrap=args.bootstrap, device=args.device)
    print(json.dumps(res["summary_rows"], indent=2))
