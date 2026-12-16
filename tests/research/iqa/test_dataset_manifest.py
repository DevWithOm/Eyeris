"""Unit tests for DeepDRiD manifest validation, Colab path resolution, and real manifest compatibility."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from research.iqa.config import IQADataConfig
from research.iqa.dataset import (
    IQA_CLASS_NAMES,
    ManifestValidationError,
    compute_binary_class_weights,
    load_and_validate_manifest,
    resolve_manifest_image_path,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _write_dummy_jpg(path: Path, val: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((64, 64, 3), val, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    cols = [
        "sample_id",
        "dataset",
        "split",
        "patient_id",
        "image_path",
        "gt_overall_quality",
        "sha256",
        "is_canonical_unique",
        "is_cross_split_duplicate",
        "duplicate_cluster_id",
    ]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            full = {c: "" for c in cols}
            full.update(r)
            w.writerow(full)


def test_resolve_manifest_path_for_local_and_colab_drive(tmp_path: Path):
    cfg_local = IQADataConfig(data_root_override=None)
    p_local = resolve_manifest_image_path(
        "data/external/deepdrid/regular_fundus_images/regular-fundus-training/Images/1/1_l1.jpg",
        cfg_local,
        project_root=tmp_path,
    )
    assert p_local == tmp_path / "data/external/deepdrid/regular_fundus_images/regular-fundus-training/Images/1/1_l1.jpg"

    drive_root = tmp_path / "MyDrive" / "EyeData" / "DeepDRiD"
    cfg_colab = IQADataConfig(data_root_override=str(drive_root))
    p_colab = resolve_manifest_image_path(
        "data/external/deepdrid/regular_fundus_images/regular-fundus-training/Images/1/1_l1.jpg",
        cfg_colab,
        project_root=tmp_path,
    )
    assert p_colab == drive_root / "regular_fundus_images/regular-fundus-training/Images/1/1_l1.jpg"


def test_manifest_validator_rejects_missing_images_invalid_labels_and_leakage(tmp_path: Path):
    base_dir = tmp_path / "data/external/deepdrid"
    _write_dummy_jpg(base_dir / "a.jpg", 100)
    _write_dummy_jpg(base_dir / "b.jpg", 120)
    _write_dummy_jpg(base_dir / "c.jpg", 140)

    # 1. Missing image check
    m_missing = tmp_path / "m_missing.csv"
    _write_manifest(
        m_missing,
        [
            {"sample_id": "s1", "dataset": "deepdrid", "split": "train", "patient_id": "p1", "image_path": "data/external/deepdrid/missing.jpg", "gt_overall_quality": "1"}
        ],
    )
    with pytest.raises(ManifestValidationError, match="Missing 1 dataset image"):
        load_and_validate_manifest(IQADataConfig(manifest_path=str(m_missing)), project_root=tmp_path)

    # 2. Invalid DR grade label rejected (must be 0 or 1, never DR grades 2..4)
    m_bad_lbl = tmp_path / "m_bad_lbl.csv"
    _write_manifest(
        m_bad_lbl,
        [
            {"sample_id": "s1", "dataset": "deepdrid", "split": "train", "patient_id": "p1", "image_path": "data/external/deepdrid/a.jpg", "gt_overall_quality": "3"}
        ],
    )
    with pytest.raises(ManifestValidationError, match="must be 0 or 1"):
        load_and_validate_manifest(IQADataConfig(manifest_path=str(m_bad_lbl)), project_root=tmp_path)

    # 3. Cross-split patient leakage check
    m_leak = tmp_path / "m_leak.csv"
    _write_manifest(
        m_leak,
        [
            {"sample_id": "s1", "dataset": "deepdrid", "split": "train", "patient_id": "p_shared", "image_path": "data/external/deepdrid/a.jpg", "gt_overall_quality": "0", "sha256": "h1"},
            {"sample_id": "s2", "dataset": "deepdrid", "split": "validation", "patient_id": "p_shared", "image_path": "data/external/deepdrid/b.jpg", "gt_overall_quality": "1", "sha256": "h2"},
        ],
    )
    with pytest.raises(ManifestValidationError, match="appears across multiple splits"):
        load_and_validate_manifest(IQADataConfig(manifest_path=str(m_leak)), project_root=tmp_path)

    # 4. Cross-split SHA-256 duplicate check even with distinct patient IDs
    m_sha = tmp_path / "m_sha.csv"
    _write_manifest(
        m_sha,
        [
            {"sample_id": "s1", "dataset": "deepdrid", "split": "train", "patient_id": "p1", "image_path": "data/external/deepdrid/a.jpg", "gt_overall_quality": "0", "sha256": "same_sha"},
            {"sample_id": "s2", "dataset": "deepdrid", "split": "evaluation", "patient_id": "p2", "image_path": "data/external/deepdrid/b.jpg", "gt_overall_quality": "1", "sha256": "same_sha"},
        ],
    )
    with pytest.raises(ManifestValidationError, match="Exact SHA-256 duplicate"):
        load_and_validate_manifest(IQADataConfig(manifest_path=str(m_sha)), project_root=tmp_path)


def test_cross_split_duplicate_policy_and_class_weights(tmp_path: Path):
    base_dir = tmp_path / "data/external/deepdrid"
    _write_dummy_jpg(base_dir / "t.jpg")
    _write_dummy_jpg(base_dir / "v.jpg")
    _write_dummy_jpg(base_dir / "e.jpg")

    m_path = tmp_path / "m.csv"
    _write_manifest(
        m_path,
        [
            {"sample_id": "t1", "dataset": "deepdrid", "split": "train", "patient_id": "p1", "image_path": "data/external/deepdrid/t.jpg", "gt_overall_quality": "0", "is_cross_split_duplicate": "False"},
            {"sample_id": "v1", "dataset": "deepdrid", "split": "validation", "patient_id": "p2", "image_path": "data/external/deepdrid/v.jpg", "gt_overall_quality": "1", "is_cross_split_duplicate": "True"},
            {"sample_id": "e1", "dataset": "deepdrid", "split": "evaluation", "patient_id": "p3", "image_path": "data/external/deepdrid/e.jpg", "gt_overall_quality": "0", "is_cross_split_duplicate": "True"},
        ],
    )

    res_keep = load_and_validate_manifest(IQADataConfig(manifest_path=str(m_path), cross_split_duplicate_policy="keep_all"), tmp_path)
    assert len(res_keep["splits"]["validation"]) == 1
    assert len(res_keep["splits"]["evaluation"]) == 1

    res_eval_dedup = load_and_validate_manifest(
        IQADataConfig(manifest_path=str(m_path), cross_split_duplicate_policy="exclude_eval_cross_split_leak"),
        tmp_path,
    )
    assert len(res_eval_dedup["splits"]["validation"]) == 1
    assert len(res_eval_dedup["splits"]["evaluation"]) == 0
    assert res_eval_dedup["summary"]["excluded_cross_split_ids"] == ["e1"]

    weights = compute_binary_class_weights([0, 0, 0, 1])
    assert weights[0].item() == pytest.approx(4.0 / 6.0)
    assert weights[1].item() == pytest.approx(4.0 / 2.0)
    assert IQA_CLASS_NAMES == {0: "UNGRADABLE", 1: "GRADABLE"}


def test_real_deepdrid_manifest_compatibility():
    """Verify actual repository Task 2.2 manifest loads cleanly with exact official splits."""
    manifest_file = PROJECT_ROOT / "data/manifests/iqa/deepdrid_manifest.csv"
    assert manifest_file.is_file()
    local_images_present = (PROJECT_ROOT / "data/external/deepdrid/regular_fundus_images").is_dir()

    cfg = IQADataConfig(
        manifest_path="data/manifests/iqa/deepdrid_manifest.csv",
        leakage_report_path="data/manifests/iqa/leakage_audit_report.json",
        cross_split_duplicate_policy="keep_all",
    )
    loaded = load_and_validate_manifest(
        cfg,
        project_root=PROJECT_ROOT,
        verify_images_exist=local_images_present,
    )
    counts = loaded["summary"]["split_counts"]
    assert counts["train"]["images"] == 1200 and counts["train"]["patients"] == 300
    assert counts["validation"]["images"] == 400 and counts["validation"]["patients"] == 100
    assert counts["evaluation"]["images"] == 400 and counts["evaluation"]["patients"] == 100
    assert loaded["summary"]["patient_disjoint_verified"] is True
    assert set(loaded["summary"]["remaining_flagged_cross_split_ids"]) == {
        "deepdrid_validation_410_l1",
        "deepdrid_evaluation_420_l2",
    }
