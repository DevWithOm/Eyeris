"""End-to-end synthetic training, evaluation, inference, and OpenCV comparison tests for Task 2.3."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from research.iqa.config import (
    IQADataConfig,
    IQAExperimentConfig,
    IQAModelConfig,
    IQAResearchAbstentionConfig,
    IQATrainConfig,
    IQATransformConfig,
)
from research.iqa.evaluate import (
    build_model_comparison_summary,
    evaluate_learned_checkpoint,
    evaluate_opencv_baseline_subset,
)
from research.iqa.inference import IQAResearchPredictor, predict_iqa_image
from research.iqa.train import dry_run_iqa_pipeline, run_iqa_training


def _make_synthetic_fundus(path: Path, gradable: bool, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = 520, 520
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    radius = 200 if gradable else 160
    mask = (xx - w // 2) ** 2 + (yy - h // 2) ** 2 <= radius**2

    bright = 125.0 if gradable else 25.0
    img[mask, 2] = int(min(255, bright * 1.35))
    img[mask, 1] = int(min(255, bright * 0.85))
    img[mask, 0] = int(min(255, bright * 0.35))

    rng = np.random.default_rng(seed)
    noise = rng.integers(-8, 9, size=(h, w, 1), dtype=np.int16)
    img[mask] = np.clip(img[mask].astype(np.int16) + noise[mask], 0, 255).astype(np.uint8)

    if gradable:
        cv2.circle(img, (w // 2 - 40, h // 2), 24, (190, 230, 245), -1)
        for angle in np.linspace(0, 2 * np.pi, 10, endpoint=False):
            x2 = int(w // 2 + np.cos(angle) * (radius - 20))
            y2 = int(h // 2 + np.sin(angle) * (radius - 20))
            cv2.line(img, (w // 2 - 40, h // 2), (x2, y2), (35, 50, 140), 3)
    else:
        img = cv2.GaussianBlur(img, (31, 31), sigmaX=12.0)

    cv2.imwrite(str(path), img)


def _create_synthetic_manifest(tmp_path: Path) -> Path:
    rows = []
    img_root = tmp_path / "data/external/deepdrid/Images"
    specs = [
        ("train", "pt_1", 0, False),
        ("train", "pt_2", 1, True),
        ("train", "pt_3", 0, False),
        ("train", "pt_4", 1, True),
        ("validation", "pt_5", 0, False),
        ("validation", "pt_6", 1, True),
        ("evaluation", "pt_7", 0, False),
        ("evaluation", "pt_8", 1, True),
    ]
    for idx, (sp, pid, lbl, grad_flag) in enumerate(specs):
        p = img_root / f"{sp}_{pid}.jpg"
        _make_synthetic_fundus(p, gradable=grad_flag, seed=100 + idx)
        rows.append(
            {
                "sample_id": f"dd_{sp}_{pid}",
                "dataset": "deepdrid",
                "split": sp,
                "patient_id": pid,
                "image_id": f"{pid}_l1",
                "source_cohort": "Nicheng",
                "image_path": f"data/external/deepdrid/Images/{sp}_{pid}.jpg",
                "gt_overall_quality": str(lbl),
                "is_canonical_unique": "True",
                "is_cross_split_duplicate": "True" if pid in ("pt_6", "pt_7") else "False",
                "duplicate_cluster_id": "dd_c0001" if pid in ("pt_6", "pt_7") else f"dd_c{idx+10}",
            }
        )

    manifest_path = tmp_path / "manifest.csv"
    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return manifest_path


@pytest.mark.parametrize("arch", ["mobilenet_v3_large", "efficientnet_b0"])
def test_end_to_end_train_eval_inference_pipeline(tmp_path: Path, arch: str):
    manifest = _create_synthetic_manifest(tmp_path)
    out_dir = tmp_path / "outputs" / arch

    cfg = IQAExperimentConfig(
        experiment_name=f"synth_{arch}",
        data=IQADataConfig(
            manifest_path=str(manifest),
            leakage_report_path="nonexistent_leakage.json",
            num_workers=0,
            pin_memory=False,
        ),
        transforms=IQATransformConfig(image_size=64, crop_borders=False),
        model=IQAModelConfig(architecture=arch, pretrained=False, dropout=0.2),
        train=IQATrainConfig(
            seed=42,
            epochs=2,
            batch_size=2,
            use_class_weights=True,
            early_stopping_patience=2,
            selection_metric="val_macro_f1",
            device="cpu",
            use_amp=False,
            fit_temperature_calibration=True,
            output_dir=str(out_dir),
        ),
        abstention=IQAResearchAbstentionConfig(enabled=True, ungradable_upper_prob=0.35, gradable_lower_prob=0.65),
    )

    train_res = run_iqa_training(cfg, project_root=tmp_path, evaluate_test_after_train=True)

    # Verify all required output files
    for fname in [
        "config.json",
        "training_history.json",
        "best_model.pt",
        "validation_metrics.json",
        "validation_predictions.csv",
        "validation_confusion_matrix.png",
        "evaluation_metrics.json",
        "evaluation_predictions.csv",
        "evaluation_confusion_matrix.png",
    ]:
        assert (out_dir / fname).is_file(), f"Missing output artifact: {fname}"

    ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=False)
    assert ckpt["architecture"] == arch
    assert ckpt["seed"] == 42
    assert ckpt["calibration"]["is_fitted"] is True
    assert ckpt["calibration"]["fitted_split"] == "validation"
    assert "preprocessing" in ckpt and "dependency_versions" in ckpt

    eval_json = json.loads((out_dir / "evaluation_metrics.json").read_text(encoding="utf-8"))
    assert eval_json["raw_probabilities_metrics"]["n_samples"] == 2
    assert eval_json["calibrated_probabilities_metrics"]["n_samples"] == 2
    assert eval_json["duplicate_controlled_raw"]["cross_split_dedup"]["excluded_sample_ids"] == ["dd_evaluation_pt_7"]

    # Single-image inference test
    sample_img = tmp_path / "data/external/deepdrid/Images/evaluation_pt_8.jpg"
    pred = predict_iqa_image(sample_img, checkpoint_path=out_dir / "best_model.pt", device="cpu")
    assert pred["architecture"] == arch
    assert pred["predicted_label"] in ("UNGRADABLE", "GRADABLE")
    assert pred["is_calibrated"] is True
    assert pred["calibrated_probabilities"] is not None
    assert pred["research_policy_decision"] in ("RESEARCH_UNGRADABLE", "RESEARCH_REVIEW", "RESEARCH_GRADABLE")
    assert sum(pred["raw_probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert sum(pred["calibrated_probabilities"].values()) == pytest.approx(1.0, abs=1e-4)

    # Verify explicit re-evaluation + unified OpenCV baseline comparison
    opencv_rep = evaluate_opencv_baseline_subset(
        cfg.data,
        output_dir=out_dir / "opencv",
        split_name="evaluation",
        project_root=tmp_path,
    )
    eval_rep = evaluate_learned_checkpoint(
        out_dir / "best_model.pt",
        cfg.data,
        output_dir=out_dir,
        split_name="evaluation",
        device="cpu",
        project_root=tmp_path,
    )
    summary_rows = build_model_comparison_summary([opencv_rep, eval_rep])
    assert len(summary_rows) == 3  # opencv + learned raw + learned calibrated
    assert summary_rows[0]["model"] == "opencv_heuristic_baseline"
    assert train_res["best_epoch"] >= 1


def test_dry_run_iqa_pipeline_validates_without_training(tmp_path: Path):
    manifest = _create_synthetic_manifest(tmp_path)
    cfg = IQAExperimentConfig(
        experiment_name="dry_run_test",
        data=IQADataConfig(manifest_path=str(manifest), leakage_report_path="missing.json"),
        transforms=IQATransformConfig(image_size=64, crop_borders=False),
        model=IQAModelConfig(architecture="mobilenet_v3_large", pretrained=False),
        train=IQATrainConfig(device="cpu", use_amp=False, output_dir=str(tmp_path / "unused_out")),
    )
    res = dry_run_iqa_pipeline(cfg, project_root=tmp_path)
    assert res["dry_run_status"] == "READY"
    assert res["sample_tensor_shape"] == [3, 64, 64]
    assert res["sample_output_shape"] == [1, 2]
    assert not (tmp_path / "unused_out").exists()
