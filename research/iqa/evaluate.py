"""
Unified evaluation & 3-way model comparison suite for Task 2.3 IQA.

Supports evaluating:
1. MobileNetV3-Large checkpoint
2. EfficientNet-B0 checkpoint
3. Existing OpenCV heuristic baseline (`src.vision.quality.assess_quality`)

Explicitly preserves:
- Raw vs. validation-calibrated probability separation
- Official patient splits & evaluation integrity (zero threshold tuning on evaluation)
- Cross-split duplicate investigation (`deepdrid_validation_410_l1` <-> `deepdrid_evaluation_420_l2`)
  plus original vs. duplicate-controlled metric views.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from research.iqa.config import (
    IQADataConfig,
    IQAResearchAbstentionConfig,
    collect_dependency_versions,
)
from research.iqa.dataset import DeepDRiDIQADataset, load_and_validate_manifest
from research.iqa.inference import IQAResearchPredictor
from research.iqa.metrics import apply_research_abstention_policy, compute_binary_iqa_metrics


def plot_binary_confusion_matrix(
    cm_2x2: Sequence[Sequence[int]],
    title: str,
    out_path: Path,
    cm_2x3: Sequence[Sequence[int]] | None = None,
) -> Path:
    """Render 2x2 binary (plus optional 2x3 research abstention) confusion matrices."""
    panels: list[tuple[str, np.ndarray, list[str]]] = [
        (title, np.asarray(cm_2x2, dtype=np.int64), ["Pred UNGRAD (0)", "Pred GRAD (1)"]),
    ]
    if cm_2x3 is not None:
        panels.append(
            (
                f"{title} — Research Review Band",
                np.asarray(cm_2x3, dtype=np.int64),
                ["UNGRAD", "REVIEW", "GRAD"],
            )
        )

    fig, axes = plt.subplots(1, len(panels), figsize=(5.8 * len(panels), 4.6))
    axes_list = list(np.atleast_1d(axes).flatten())

    for ax, (ptitle, arr, cols) in zip(axes_list, panels):
        ax.imshow(arr, cmap="Blues", aspect="auto")
        ax.set_title(ptitle, fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(cols, fontsize=9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["GT 0 (Ungrad)", "GT 1 (Grad)"], fontsize=9)
        ax.set_ylabel("Ground Truth")
        ax.set_xlabel("Prediction")
        thresh = arr.max() / 2.0 if arr.size else 0
        for i in range(arr.shape[0]):
            row_sum = int(arr[i].sum()) or 1
            for j in range(arr.shape[1]):
                color = "white" if arr[i, j] > thresh else "black"
                pct = 100.0 * arr[i, j] / row_sum
                ax.text(j, i, f"{arr[i, j]}\n({pct:.1f}%)", ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _duplicate_controlled_subgroups(
    pred_rows: Sequence[dict[str, Any]],
    abstention_cfg: IQAResearchAbstentionConfig | None = None,
    prob_key: str = "prob_gradable_raw",
) -> dict[str, Any]:
    """Compute duplicate-controlled evaluation view excluding cross-split leaked records."""
    eval_cross_ids = {
        r["sample_id"]
        for r in pred_rows
        if str(r.get("is_cross_split_duplicate", "False")).lower() == "true"
    }
    clean_rows = [r for r in pred_rows if r["sample_id"] not in eval_cross_ids]

    seen_clusters: set[str] = set()
    cluster_rows: list[dict[str, Any]] = []
    cluster_excluded: list[str] = []
    for r in pred_rows:
        cid = str(r.get("duplicate_cluster_id") or r["sample_id"])
        if cid in seen_clusters:
            cluster_excluded.append(r["sample_id"])
            continue
        seen_clusters.add(cid)
        cluster_rows.append(r)

    def _calc(sub: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return compute_binary_iqa_metrics(
            y_true=[int(r["gt_overall_quality"]) for r in sub],
            probs_gradable=[float(r[prob_key]) for r in sub],
            abstention_cfg=abstention_cfg,
            latencies_ms=[float(r["latency_ms"]) for r in sub if r.get("latency_ms") not in ("", None)],
        )

    return {
        "cross_split_dedup": {
            "excluded_sample_ids": sorted(eval_cross_ids),
            "rationale": "Excludes upstream cross-split near-duplicate image(s) (410_l1 <-> 420_l2).",
            "metrics": _calc(clean_rows),
        },
        "visual_cluster_dedup": {
            "excluded_sample_ids": cluster_excluded,
            "excluded_count": len(cluster_excluded),
            "rationale": "Retains 1 deterministic representative per visual duplicate cluster.",
            "metrics": _calc(cluster_rows),
        },
    }


def evaluate_learned_checkpoint(
    checkpoint_path: str | Path,
    manifest_cfg: IQADataConfig,
    output_dir: str | Path,
    split_name: str = "evaluation",
    batch_size: int = 32,
    device: str = "auto",
    project_root: Path = PROJECT_ROOT,
    abstention_override: IQAResearchAbstentionConfig | None = None,
) -> dict[str, Any]:
    """Evaluate a trained Task 2.3 checkpoint on validation or held-out evaluation split."""
    predictor = IQAResearchPredictor(
        checkpoint_path=checkpoint_path,
        device=device,
        abstention_override=abstention_override,
    )
    loaded = load_and_validate_manifest(manifest_cfg, project_root=project_root, verify_images_exist=True)
    records = loaded["splits"][split_name]
    ds = DeepDRiDIQADataset(records=records, transform=predictor.transform)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=manifest_cfg.num_workers,
        pin_memory=(predictor.device.type == "cuda" and manifest_cfg.pin_memory),
    )

    all_logits: list[torch.Tensor] = []
    all_labels: list[int] = []
    per_sample_latencies: list[float] = []

    for x_batch, y_batch, _meta_batch in loader:
        logits_cpu, batch_ms = predictor.predict_logits_batch(x_batch)
        per_img_ms = batch_ms / max(1, len(x_batch))
        all_logits.append(logits_cpu)
        all_labels.extend(int(v) for v in y_batch.tolist())
        per_sample_latencies.extend([per_img_ms] * len(x_batch))

    logits_cat = torch.cat(all_logits, dim=0)
    raw_probs = torch.softmax(logits_cat, dim=1).numpy()

    is_cal = bool(predictor.scaler is not None and predictor.scaler.is_fitted)
    cal_probs: np.ndarray | None = None
    if is_cal and predictor.scaler is not None:
        cal_probs = predictor.scaler.to("cpu").predict_probs(logits_cat).numpy()

    pred_rows: list[dict[str, Any]] = []
    for i, rec in enumerate(records):
        p0_raw = float(raw_probs[i, 0])
        p1_raw = float(raw_probs[i, 1])
        pred_cls_raw = 1 if p1_raw >= 0.5 else 0

        p0_cal = float(cal_probs[i, 0]) if cal_probs is not None else ""
        p1_cal = float(cal_probs[i, 1]) if cal_probs is not None else ""
        decision_score = float(p1_cal) if cal_probs is not None else p1_raw
        policy_dec = (
            apply_research_abstention_policy([decision_score], predictor.abstention_cfg)[0]
            if predictor.abstention_cfg.enabled
            else ""
        )

        pred_rows.append(
            {
                "sample_id": rec["sample_id"],
                "split": rec["split"],
                "patient_id": rec["patient_id"],
                "source_cohort": rec.get("source_cohort", ""),
                "gt_overall_quality": int(all_labels[i]),
                "pred_class_raw": pred_cls_raw,
                "prob_ungradable_raw": round(p0_raw, 6),
                "prob_gradable_raw": round(p1_raw, 6),
                "prob_ungradable_calibrated": round(p0_cal, 6) if p0_cal != "" else "",
                "prob_gradable_calibrated": round(p1_cal, 6) if p1_cal != "" else "",
                "research_policy_decision": policy_dec,
                "is_cross_split_duplicate": bool(rec.get("is_cross_split_duplicate", False)),
                "duplicate_cluster_id": rec.get("duplicate_cluster_id", ""),
                "clarity": rec.get("clarity", ""),
                "artifact": rec.get("artifact", ""),
                "field_definition": rec.get("field_definition", ""),
                "latency_ms": round(per_sample_latencies[i], 3),
            }
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = out_dir / f"{split_name}_predictions.csv"
    if pred_rows:
        with open(pred_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)

    raw_metrics = compute_binary_iqa_metrics(
        y_true=all_labels,
        probs_gradable=raw_probs[:, 1].tolist(),
        abstention_cfg=predictor.abstention_cfg,
        latencies_ms=per_sample_latencies,
    )

    calibrated_metrics: dict[str, Any] | None = None
    if cal_probs is not None:
        calibrated_metrics = compute_binary_iqa_metrics(
            y_true=all_labels,
            probs_gradable=cal_probs[:, 1].tolist(),
            abstention_cfg=predictor.abstention_cfg,
            latencies_ms=per_sample_latencies,
        )

    dup_ctrl_raw = _duplicate_controlled_subgroups(
        pred_rows,
        abstention_cfg=predictor.abstention_cfg if cal_probs is None else None,
        prob_key="prob_gradable_raw",
    )

    cm23 = (
        (calibrated_metrics or raw_metrics).get("research_abstention_policy", {}).get("confusion_matrix_2x3", {}).get("matrix")
    )
    cm_png = plot_binary_confusion_matrix(
        raw_metrics["confusion_matrix_2x2"]["matrix"],
        title=f"{predictor.config.model.architecture} [{split_name}]",
        out_path=out_dir / f"{split_name}_confusion_matrix.png",
        cm_2x3=cm23,
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_architecture": predictor.config.model.architecture,
        "checkpoint_path": str(checkpoint_path),
        "split_evaluated": split_name,
        "seed": predictor.config.train.seed,
        "preprocessing": predictor.preprocessing,
        "calibration": predictor.calibration_meta,
        "dataset_provenance": loaded["summary"],
        "dependency_versions": collect_dependency_versions(),
        "raw_probabilities_metrics": raw_metrics,
        "calibrated_probabilities_metrics": calibrated_metrics,
        "duplicate_controlled_raw": dup_ctrl_raw,
        "artifacts": {
            "predictions_csv": str(pred_csv),
            "confusion_matrix_png": str(cm_png),
        },
    }

    with open(out_dir / f"{split_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def evaluate_opencv_baseline_subset(
    manifest_cfg: IQADataConfig,
    output_dir: str | Path,
    split_name: str = "evaluation",
    project_root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """
    Evaluate the existing production OpenCV heuristic (`src.vision.quality.assess_quality`)
    on the same manifest split using identical binary automated-gate definitions
    (`GRADABLE` -> 1 accept, `REVIEW_REQUIRED ∪ UNGRADABLE` -> 0 stop).
    """
    from src.vision.quality import assess_quality

    loaded = load_and_validate_manifest(manifest_cfg, project_root=project_root, verify_images_exist=True)
    records = loaded["splits"][split_name]

    y_true: list[int] = []
    probs_or_scores: list[float] = []
    pred_rows: list[dict[str, Any]] = []
    latencies: list[float] = []

    for rec in records:
        t0 = time.perf_counter()
        res = assess_quality(str(rec["resolved_path"]))
        ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(ms)

        status = str(res["status"])
        q_score = float(res["quality_score"])
        is_accept = 1 if status == "GRADABLE" else 0
        gt = int(rec["gt_overall_quality"])
        y_true.append(gt)
        # Note: assess_quality status checks both composite_score and hard/review reason overrides
        probs_or_scores.append(q_score)

        pred_rows.append(
            {
                "sample_id": rec["sample_id"],
                "split": rec["split"],
                "patient_id": rec["patient_id"],
                "gt_overall_quality": gt,
                "pred_status_opencv": status,
                "pred_gate_binary": is_accept,
                "quality_score": q_score,
                "prob_gradable_raw": q_score,
                "blur_score": float(res["blur_score"]),
                "illumination_score": float(res["illumination_score"]),
                "reason_codes": ";".join(res.get("reason_codes") or []),
                "is_cross_split_duplicate": bool(rec.get("is_cross_split_duplicate", False)),
                "duplicate_cluster_id": rec.get("duplicate_cluster_id", ""),
                "latency_ms": round(ms, 3),
            }
        )

    # Compute exact automated-gate rates using scripts/iqa metrics + ranking AUROC/AUPRC from quality_score
    from scripts.iqa.metrics import compute_iqa_metrics

    opencv_metrics = compute_iqa_metrics(
        y_true=y_true,
        pred_statuses=[r["pred_status_opencv"] for r in pred_rows],
        quality_scores=probs_or_scores,
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = out_dir / f"opencv_{split_name}_predictions.csv"
    if pred_rows:
        with open(pred_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)

    cm_png = plot_binary_confusion_matrix(
        opencv_metrics["confusion_matrix_2x2"]["matrix"],
        title=f"OpenCV Heuristic [{split_name}]",
        out_path=out_dir / f"opencv_{split_name}_confusion_matrix.png",
        cm_2x3=opencv_metrics["confusion_matrix_2x3"]["matrix"],
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_architecture": "opencv_heuristic_baseline",
        "split_evaluated": split_name,
        "dataset_provenance": loaded["summary"],
        "opencv_metrics": opencv_metrics,
        "latency_ms": {
            "mean": float(np.mean(latencies)) if latencies else 0.0,
            "median": float(np.median(latencies)) if latencies else 0.0,
            "p95": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "total_sec": float(np.sum(latencies) / 1000.0),
        },
        "artifacts": {
            "predictions_csv": str(pred_csv),
            "confusion_matrix_png": str(cm_png),
        },
    }
    with open(out_dir / f"opencv_{split_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def build_model_comparison_summary(reports: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build a side-by-side comparison table across OpenCV, MobileNetV3-Large, and EfficientNet-B0."""
    rows: list[dict[str, Any]] = []
    for rep in reports:
        arch = rep["model_architecture"]
        if arch == "opencv_heuristic_baseline":
            m = rep["opencv_metrics"]
            rates = m["rates"]
            rows.append(
                {
                    "model": arch,
                    "split": rep["split_evaluated"],
                    "n_samples": m["n_samples"],
                    "far": rates["false_acceptance_rate_far"],
                    "strict_frr": rates["strict_false_rejection_rate_frr"],
                    "sensitivity": rates["gradability_sensitivity_true_accept_rate"],
                    "specificity": rates["gradability_specificity_true_stop_rate"],
                    "macro_f1": m["per_class_automated_gate"]["macro_f1"],
                    "auroc": m["ranking_metrics"].get("auroc_gradable"),
                    "auprc": m["ranking_metrics"].get("auprc_gradable"),
                    "mean_latency_ms": rep["latency_ms"]["mean"],
                    "calibrated": False,
                }
            )
        else:
            m = rep["raw_probabilities_metrics"]
            rates = m["rates"]
            rows.append(
                {
                    "model": arch,
                    "split": rep["split_evaluated"],
                    "n_samples": m["n_samples"],
                    "far": rates["false_acceptance_rate_far"],
                    "strict_frr": rates["strict_false_rejection_rate_frr"],
                    "sensitivity": rates["sensitivity_gradable_recall"],
                    "specificity": rates["specificity_ungradable_recall"],
                    "macro_f1": m["per_class"]["macro_f1"],
                    "auroc": m["ranking_metrics"].get("auroc_gradable"),
                    "auprc": m["ranking_metrics"].get("auprc_gradable"),
                    "mean_latency_ms": m.get("latency_ms", {}).get("mean"),
                    "calibrated": False,
                }
            )
            cal = rep.get("calibrated_probabilities_metrics")
            if cal:
                crates = cal["rates"]
                rows.append(
                    {
                        "model": f"{arch}_calibrated",
                        "split": rep["split_evaluated"],
                        "n_samples": cal["n_samples"],
                        "far": crates["false_acceptance_rate_far"],
                        "strict_frr": crates["strict_false_rejection_rate_frr"],
                        "sensitivity": crates["sensitivity_gradable_recall"],
                        "specificity": crates["specificity_ungradable_recall"],
                        "macro_f1": cal["per_class"]["macro_f1"],
                        "auroc": cal["ranking_metrics"].get("auroc_gradable"),
                        "auprc": cal["ranking_metrics"].get("auprc_gradable"),
                        "mean_latency_ms": cal.get("latency_ms", {}).get("mean"),
                        "calibrated": True,
                    }
                )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Task 2.3 IQA model or OpenCV baseline.")
    parser.add_argument("--mode", choices=["checkpoint", "opencv_baseline"], required=True)
    parser.add_argument("--checkpoint", default=None, help="Path to best_model.pt when --mode=checkpoint")
    parser.add_argument("--manifest", default="data/manifests/iqa/deepdrid_manifest.csv")
    parser.add_argument("--data-root", default=None, help="Optional Google Drive / Colab override path")
    parser.add_argument("--split", choices=["validation", "evaluation"], default="evaluation")
    parser.add_argument("--output-dir", default="outputs/iqa_eval")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--duplicate-policy",
        default="keep_all",
        choices=["keep_all", "exclude_eval_cross_split_leak", "exclude_symmetric_cross_split_leak"],
    )
    args = parser.parse_args()

    dcfg = IQADataConfig(
        manifest_path=args.manifest,
        data_root_override=args.data_root,
        cross_split_duplicate_policy=args.duplicate_policy,
    )
    if args.mode == "opencv_baseline":
        rep = evaluate_opencv_baseline_subset(dcfg, output_dir=args.output_dir, split_name=args.split)
        print(json.dumps(rep["opencv_metrics"]["rates"], indent=2))
    else:
        if not args.checkpoint:
            raise SystemExit("--checkpoint is required when --mode=checkpoint")
        rep = evaluate_learned_checkpoint(
            checkpoint_path=args.checkpoint,
            manifest_cfg=dcfg,
            output_dir=args.output_dir,
            split_name=args.split,
            batch_size=args.batch_size,
            device=args.device,
        )
        print(json.dumps(rep["raw_probabilities_metrics"]["rates"], indent=2))


if __name__ == "__main__":
    main()
