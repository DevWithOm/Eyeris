"""
Standalone IQA baseline evaluation harness (EYERIS 2.0 Task 2.2).

Runs the existing production heuristic `src.vision.quality.assess_quality` over
canonical patient-audited IQA manifests, saves per-image predictions, computes
FAR / strict FRR / hard-reject FRR / sensitivity / specificity / Macro F1 /
2x2 & 2x3 confusion matrices / AUROC / AUPRC, and generates stratified reports.

Strictly isolated from production inference, orchestrator, backend, and referral rules.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

# Ensure project root is importable when executed as `python scripts/iqa/evaluate_iqa_baseline.py`
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from scripts.iqa.metrics import compute_iqa_metrics
from src.vision.quality import QualityConfig, QualityReason, assess_quality


def _resolve_image_path(raw_path: str, project_root: Path) -> Path:
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return project_root / p


def evaluate_manifest_rows(
    manifest_rows: Sequence[dict[str, str]],
    project_root: Path = PROJECT_ROOT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Run `assess_quality` on every canonical manifest row and record predictions & errors.

    Rows flagged `exclude_duplicate == "True"` (e.g., MSHF AI-use mirror copies) are
    skipped with explicit record keeping if passed in, so metric aggregates never
    double-count duplicate files.
    """
    prediction_rows: list[dict[str, Any]] = []
    image_errors: list[dict[str, Any]] = []

    for row in manifest_rows:
        if str(row.get("is_canonical_unique", "True")).lower() in ("false", "0", "no"):
            continue

        sample_id = row["sample_id"]
        dataset = row["dataset"]
        split = row.get("split", "unknown")
        img_path = _resolve_image_path(row["image_path"], project_root)

        t0 = time.perf_counter()
        eval_error: str | None = None
        res: dict[str, Any] | None = None
        try:
            res = assess_quality(str(img_path))
        except Exception as exc:
            eval_error = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if eval_error is not None or not isinstance(res, dict):
            image_errors.append(
                {
                    "sample_id": sample_id,
                    "dataset": dataset,
                    "split": split,
                    "image_path": row["image_path"],
                    "error": eval_error or "invalid_non_dict_result",
                }
            )
            prediction_rows.append(
                {
                    **row,
                    "pred_status": "EVAL_ERROR",
                    "is_gradable": "",
                    "quality_score": "",
                    "blur_score": "",
                    "illumination_score": "",
                    "field_of_view_status": "",
                    "reason_codes": "",
                    "recapture_suggestion": "",
                    "laplacian_variance": "",
                    "fov_coverage_ratio": "",
                    "mean_luminance": "",
                    "contrast_std": "",
                    "saturation_ratio": "",
                    "deep_dark_ratio": "",
                    "width": "",
                    "height": "",
                    "latency_ms": latency_ms,
                    "eval_error": eval_error or "invalid_non_dict_result",
                }
            )
            continue

        details = res.get("details") or {}
        dims = details.get("image_dimensions") or details.get("resolution") or ("", "")
        width = dims[0] if isinstance(dims, (list, tuple)) and len(dims) == 2 else ""
        height = dims[1] if isinstance(dims, (list, tuple)) and len(dims) == 2 else ""
        fov_cov = details.get("fov_coverage_ratio", details.get("fov_ratio", ""))

        reasons = res.get("reason_codes") or []
        io_error_reasons = {
            QualityReason.CORRUPTED_OR_UNREADABLE.value,
            QualityReason.FILE_NOT_FOUND.value,
        }
        if any(rc in io_error_reasons for rc in reasons):
            image_errors.append(
                {
                    "sample_id": sample_id,
                    "dataset": dataset,
                    "split": split,
                    "image_path": row["image_path"],
                    "error": f"quality_reason_error:{','.join(reasons)}",
                }
            )

        prediction_rows.append(
            {
                **row,
                "pred_status": res["status"],
                "is_gradable": bool(res["is_gradable"]),
                "quality_score": float(res["quality_score"]),
                "blur_score": float(res["blur_score"]),
                "illumination_score": float(res["illumination_score"]),
                "field_of_view_status": res["field_of_view_status"],
                "reason_codes": ";".join(reasons),
                "recapture_suggestion": res.get("recapture_suggestion") or "",
                "laplacian_variance": details.get("laplacian_variance", ""),
                "fov_coverage_ratio": fov_cov,
                "mean_luminance": details.get("mean_luminance", ""),
                "contrast_std": details.get("contrast_std", ""),
                "saturation_ratio": details.get("saturation_ratio", ""),
                "deep_dark_ratio": details.get("deep_dark_ratio", ""),
                "width": width,
                "height": height,
                "latency_ms": latency_ms,
                "eval_error": "",
            }
        )

    return prediction_rows, image_errors


def _metrics_for_subset(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    scored_rows = [r for r in rows if r.get("pred_status") in ("GRADABLE", "REVIEW_REQUIRED", "UNGRADABLE")]
    err_count = len(rows) - len(scored_rows)
    if not scored_rows:
        return {"n_samples": 0, "eval_error_count": err_count, "error": "no_valid_predictions"}

    y_true = [int(r["gt_overall_quality"]) for r in scored_rows]
    preds = [str(r["pred_status"]) for r in scored_rows]
    scores = [float(r["quality_score"]) for r in scored_rows]
    res = compute_iqa_metrics(y_true=y_true, pred_statuses=preds, quality_scores=scores)
    res["eval_error_count"] = err_count
    latencies = [float(r["latency_ms"]) for r in scored_rows if r.get("latency_ms") != ""]
    if latencies:
        res["latency_ms"] = {
            "mean": float(np.mean(latencies)),
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
            "total_sec": float(np.sum(latencies) / 1000.0),
        }
    return res


def _compute_validation_threshold_sweep(val_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Validation-only composite quality_score threshold sweep (Section 5).
    Evaluates binary gate quality_score >= tau (ignoring reason_code overrides) strictly
    on DeepDRiD validation split — NEVER using the held-out evaluation split.
    """
    valid = [r for r in val_rows if r.get("pred_status") in ("GRADABLE", "REVIEW_REQUIRED", "UNGRADABLE")]
    if not valid:
        return []
    y_true = [int(r["gt_overall_quality"]) for r in valid]
    scores = np.array([float(r["quality_score"]) for r in valid], dtype=np.float64)

    sweep = []
    for tau in [0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        pred_statuses = ["GRADABLE" if s >= tau else "UNGRADABLE" for s in scores]
        m = compute_iqa_metrics(y_true=y_true, pred_statuses=pred_statuses, quality_scores=scores.tolist())
        sweep.append(
            {
                "threshold": tau,
                "far": m["rates"]["false_acceptance_rate_far"],
                "strict_frr": m["rates"]["strict_false_rejection_rate_frr"],
                "sensitivity_gradable": m["rates"]["gradability_sensitivity_true_accept_rate"],
                "specificity_ungradable": m["rates"]["gradability_specificity_true_stop_rate"],
                "macro_f1": m["per_class_automated_gate"]["macro_f1"],
                "accuracy": m["rates"]["accuracy_automated_gate"],
            }
        )
    return sweep


def _compute_factor_diagnostics(pred_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Correlate heuristic sub-scores against dataset-native quality factor annotations."""
    diagnostics: dict[str, Any] = {}

    def _safe_spearman(xs: list[float], ys: list[float]) -> dict[str, Any]:
        if len(xs) < 10 or len(set(xs)) < 2 or len(set(ys)) < 2:
            return {"n": len(xs), "available": False}
        rho, pval = spearmanr(xs, ys)
        return {"n": len(xs), "available": True, "spearman_rho": float(rho), "p_value": float(pval)}

    deepdrid_rows = [r for r in pred_rows if r.get("dataset") == "deepdrid" and r.get("pred_status") != "EVAL_ERROR"]
    if deepdrid_rows:
        pairs_dd = [
            ("clarity", "blur_score", "higher_better"),
            ("clarity", "quality_score", "higher_better"),
            ("field_definition", "fov_coverage_ratio", "non_monotonic_fov"),
            ("field_definition", "quality_score", "higher_better"),
            ("artifact", "quality_score", "note:higher_artifact_is_worse_defect"),
            ("artifact", "blur_score", "note:higher_artifact_is_worse_defect"),
        ]
        dd_diag: dict[str, Any] = {}
        for gt_col, pred_col, note in pairs_dd:
            xs, ys = [], []
            for r in deepdrid_rows:
                gv, pv = r.get(gt_col, ""), r.get(pred_col, "")
                if gv not in ("", None) and pv not in ("", None):
                    xs.append(float(gv))
                    ys.append(float(pv))
            res = _safe_spearman(xs, ys)
            res["semantics"] = note
            dd_diag[f"{gt_col}_vs_{pred_col}"] = res
        diagnostics["deepdrid_factors"] = dd_diag

    mshf_rows = [r for r in pred_rows if r.get("dataset") == "mshf" and r.get("pred_status") != "EVAL_ERROR"]
    if mshf_rows:
        m_diag: dict[str, Any] = {}
        for gt_col, pred_col in [
            ("mshf_illumination", "illumination_score"),
            ("mshf_clarity", "blur_score"),
            ("mshf_contrast", "contrast_std"),
        ]:
            xs, ys = [], []
            for r in mshf_rows:
                gv, pv = r.get(gt_col, ""), r.get(pred_col, "")
                if gv not in ("", None) and pv not in ("", None):
                    xs.append(float(gv))
                    ys.append(float(pv))
            m_diag[f"{gt_col}_vs_{pred_col}"] = _safe_spearman(xs, ys)

        # Inter-rater 2-vs-1 disagreement diagnostic
        disagree_rows = [r for r in mshf_rows if str(r.get("mshf_disagreement_2v1", "")).lower() == "true"]
        unanimous_rows = [r for r in mshf_rows if str(r.get("mshf_disagreement_2v1", "")).lower() == "false"]
        m_diag["inter_rater_review_alignment"] = {
            "disagreement_2v1_count": len(disagree_rows),
            "disagreement_2v1_review_required_rate": (
                sum(1 for r in disagree_rows if r["pred_status"] == "REVIEW_REQUIRED") / len(disagree_rows)
                if disagree_rows
                else None
            ),
            "unanimous_3v0_count": len(unanimous_rows),
            "unanimous_3v0_review_required_rate": (
                sum(1 for r in unanimous_rows if r["pred_status"] == "REVIEW_REQUIRED") / len(unanimous_rows)
                if unanimous_rows
                else None
            ),
        }
        diagnostics["mshf_factors"] = m_diag

    return diagnostics


def _to_repo_rel_posix(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    root_resolved = project_root.resolve()
    if resolved.is_relative_to(root_resolved):
        return resolved.relative_to(root_resolved).as_posix()
    return path.name


def _compute_duplicate_controlled_results(
    prediction_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compute duplicate-controlled evaluation views (Part B) without removing or
    reassigning records in the underlying official splits.
    """
    cross_dup_rows = [
        r for r in prediction_rows if str(r.get("is_cross_split_duplicate", "False")).lower() == "true"
    ]
    eval_cross_ids = [r["sample_id"] for r in cross_dup_rows if r.get("split") == "evaluation"]
    all_cross_ids = [r["sample_id"] for r in cross_dup_rows]

    # Variant 1: Exclude leaked evaluation copy only (evaluation 400 -> 399, validation kept 400)
    rows_eval_dedup = [r for r in prediction_rows if r["sample_id"] not in set(eval_cross_ids)]
    # Variant 2: Symmetric cross-split exclusion (exclude both sides of conflicting GT label pair)
    rows_sym_dedup = [r for r in prediction_rows if r["sample_id"] not in set(all_cross_ids)]

    # Variant 3: Full visual cluster deduplication (1st canonical member per duplicate_cluster_id)
    seen_clusters: set[str] = set()
    rows_cluster_dedup: list[dict[str, Any]] = []
    excluded_cluster_ids: list[str] = []
    for r in prediction_rows:
        cid = str(r.get("duplicate_cluster_id") or r["sample_id"])
        if cid in seen_clusters:
            excluded_cluster_ids.append(r["sample_id"])
            continue
        seen_clusters.add(cid)
        rows_cluster_dedup.append(r)

    return {
        "eval_cross_split_dedup": {
            "rationale": (
                "Excludes the leaked cross-split copy in evaluation (deepdrid_evaluation_420_l2) while "
                "preserving validation (n=400) and train (n=1200) intact."
            ),
            "excluded_sample_ids": eval_cross_ids,
            "excluded_count": len(eval_cross_ids),
            "combined": _metrics_for_subset(rows_eval_dedup),
            "evaluation_split": _metrics_for_subset(
                [r for r in rows_eval_dedup if r.get("dataset") == "deepdrid" and r.get("split") == "evaluation"]
            ),
        },
        "symmetric_cross_split_dedup": {
            "rationale": (
                "Excludes both images in conflicting cross-split near-duplicate pair(s) "
                "(deepdrid_validation_410_l1 GT=1 and deepdrid_evaluation_420_l2 GT=0)."
            ),
            "excluded_sample_ids": all_cross_ids,
            "excluded_count": len(all_cross_ids),
            "combined": _metrics_for_subset(rows_sym_dedup),
            "validation_split": _metrics_for_subset(
                [r for r in rows_sym_dedup if r.get("dataset") == "deepdrid" and r.get("split") == "validation"]
            ),
            "evaluation_split": _metrics_for_subset(
                [r for r in rows_sym_dedup if r.get("dataset") == "deepdrid" and r.get("split") == "evaluation"]
            ),
        },
        "all_verified_cluster_dedup": {
            "rationale": (
                "Retains one deterministic representative per visual duplicate cluster across all 30 verified "
                "near-duplicate pairs (29 within-patient dual-view + 1 cross-split pair)."
            ),
            "excluded_sample_ids": excluded_cluster_ids,
            "excluded_count": len(excluded_cluster_ids),
            "combined": _metrics_for_subset(rows_cluster_dedup),
            "by_split": {
                sp: _metrics_for_subset(
                    [r for r in rows_cluster_dedup if r.get("dataset") == "deepdrid" and r.get("split") == sp]
                )
                for sp in ("train", "validation", "evaluation")
            },
        },
    }


def plot_confusion_matrices(report: dict[str, Any], out_path: Path) -> None:
    """Render 2x2 automated-gate and 2x3 diagnostic confusion matrices cleanly to PNG."""
    panels: list[tuple[str, list[list[int]], list[str], list[str]]] = []

    datasets = report.get("by_dataset", {})
    for ds_name, ds_metrics in datasets.items():
        if ds_metrics.get("n_samples", 0) == 0:
            continue
        cm22 = ds_metrics["confusion_matrix_2x2"]
        panels.append((f"{ds_name.upper()} — Automated Gate (2x2)", cm22["matrix"], cm22["rows"], ["STOP", "ACCEPT"]))
        cm23 = ds_metrics["confusion_matrix_2x3"]
        panels.append((f"{ds_name.upper()} — 3-State Diagnostic (2x3)", cm23["matrix"], cm23["rows"], ["UNGRAD", "REVIEW", "GRAD"]))

    for split_name in ("validation", "evaluation"):
        sp = report.get("deepdrid_by_split", {}).get(split_name)
        if sp and sp.get("n_samples", 0) > 0:
            cm22 = sp["confusion_matrix_2x2"]
            panels.append((f"DeepDRiD [{split_name}] (2x2)", cm22["matrix"], cm22["rows"], ["STOP", "ACCEPT"]))

    if not panels:
        return

    cols = 2
    rows_grid = (len(panels) + 1) // 2
    fig, axes = plt.subplots(rows_grid, cols, figsize=(12, 4.2 * rows_grid))
    axes_flat = np.atleast_1d(axes).flatten()

    for ax, (title, mat, r_labels, c_labels) in zip(axes_flat, panels):
        arr = np.array(mat, dtype=np.int64)
        ax.imshow(arr, cmap="Blues", aspect="auto")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(c_labels)))
        ax.set_xticklabels(c_labels, fontsize=9)
        ax.set_yticks(range(len(r_labels)))
        ax.set_yticklabels(["GT 0 (Ungrad)", "GT 1 (Grad)"], fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")
        thresh = arr.max() / 2.0 if arr.size else 0
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                color = "white" if arr[i, j] > thresh else "black"
                row_sum = int(arr[i].sum()) or 1
                pct = 100.0 * arr[i, j] / row_sum
                ax.text(j, i, f"{arr[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9)

    for ax in axes_flat[len(panels) :]:
        ax.axis("off")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def run_baseline_evaluation(
    manifest_paths: Sequence[Path],
    output_dir: Path,
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Load canonical manifests, run `assess_quality`, aggregate metrics, and persist outputs."""
    all_rows: list[dict[str, str]] = []
    for mp in manifest_paths:
        with open(mp, "r", encoding="utf-8", newline="") as f:
            all_rows.extend(list(csv.DictReader(f)))

    prediction_rows, image_errors = evaluate_manifest_rows(all_rows, project_root=project_root)

    output_dir.mkdir(parents=True, exist_ok=True)
    pred_csv_path = output_dir / "predictions.csv"
    if prediction_rows:
        fieldnames = list(prediction_rows[0].keys())
        with open(pred_csv_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(prediction_rows)

    # Group aggregations
    by_dataset: dict[str, Any] = {}
    for ds in sorted({r["dataset"] for r in prediction_rows}):
        by_dataset[ds] = _metrics_for_subset([r for r in prediction_rows if r["dataset"] == ds])

    deepdrid_by_split: dict[str, Any] = {}
    for sp in ("train", "validation", "evaluation"):
        sub = [r for r in prediction_rows if r["dataset"] == "deepdrid" and r["split"] == sp]
        if sub:
            deepdrid_by_split[sp] = _metrics_for_subset(sub)

    by_modality: dict[str, Any] = {}
    for mod in sorted({r["modality"] for r in prediction_rows if r.get("modality")}):
        by_modality[mod] = _metrics_for_subset([r for r in prediction_rows if r.get("modality") == mod])

    by_subcohort: dict[str, Any] = {}
    for key in sorted({f"{r['dataset']}:{r.get('source_cohort', '')}" for r in prediction_rows}):
        ds_k, coh_k = key.split(":", 1)
        by_subcohort[key] = _metrics_for_subset(
            [r for r in prediction_rows if r["dataset"] == ds_k and r.get("source_cohort", "") == coh_k]
        )

    cfg = QualityConfig()
    report: dict[str, Any] = {
        "benchmark_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "quality_engine": "src.vision.quality.assess_quality",
            "production_pil_fallback_bypassed": True,
            "pil_fallback_status_note": (
                "integration/model_orchestrator.py still retains a PIL w>=256,h>=256 -> 0.90 fallback "
                "when CV quality fails with ImportError/NotImplementedError/AttributeError; "
                "untouched in Task 2.2 and proposed for fail-closed removal in Task 2.2.1."
            ),
            "quality_config": vars(cfg),
            "manifest_files": [_to_repo_rel_posix(p, project_root) for p in manifest_paths],
            "total_evaluated_rows": len(prediction_rows),
            "image_error_count": len(image_errors),
        },
        "overall_combined": _metrics_for_subset(prediction_rows),
        "by_dataset": by_dataset,
        "deepdrid_by_split": deepdrid_by_split,
        "by_modality": by_modality,
        "by_subcohort": by_subcohort,
        "duplicate_controlled_evaluation": _compute_duplicate_controlled_results(prediction_rows),
        "deepdrid_validation_threshold_sweep": _compute_validation_threshold_sweep(
            [r for r in prediction_rows if r["dataset"] == "deepdrid" and r["split"] == "validation"]
        ),
        "factor_diagnostics": _compute_factor_diagnostics(prediction_rows),
        "image_errors": image_errors,
    }

    metrics_json_path = output_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    cm_png_path = output_dir / "confusion_matrices.png"
    plot_confusion_matrices(report, cm_png_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate existing EYERIS OpenCV IQA baseline on audited manifests.")
    parser.add_argument(
        "--manifests",
        nargs="+",
        required=True,
        help="One or more CSV manifest paths generated by build_iqa_manifests.py",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/evaluation/iqa_baseline",
        help="Directory where predictions.csv, metrics.json, and confusion_matrices.png are written.",
    )
    args = parser.parse_args()
    manifest_paths = [Path(m) if Path(m).is_absolute() else PROJECT_ROOT / m for m in args.manifests]
    out_dir = Path(args.output_dir) if Path(args.output_dir).is_absolute() else PROJECT_ROOT / args.output_dir

    report = run_baseline_evaluation(manifest_paths=manifest_paths, output_dir=out_dir)
    print(f"Evaluated {report['benchmark_metadata']['total_evaluated_rows']} canonical images -> {out_dir}")
    for ds_name, ds_m in report["by_dataset"].items():
        if ds_m.get("n_samples", 0) > 0:
            r = ds_m["rates"]
            f1 = ds_m["per_class_automated_gate"]["macro_f1"]
            print(
                f"  [{ds_name}] n={ds_m['n_samples']} FAR={r['false_acceptance_rate_far']:.4f} "
                f"strict_FRR={r['strict_false_rejection_rate_frr']:.4f} "
                f"hard_FRR={r['hard_reject_false_rejection_rate_frr']:.4f} "
                f"MacroF1={f1:.4f}"
            )


if __name__ == "__main__":
    main()
