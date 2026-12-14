"""Unit tests for the standalone Task 2.2 IQA audit & baseline evaluation harness."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from scripts.iqa.audit_utils import (
    cluster_duplicate_indices,
    compute_dhash,
    compute_exact_duplicate_groups,
    compute_phash,
    compute_sha256,
    find_near_duplicate_pairs,
    verify_disjoint_patient_splits,
)
from scripts.iqa.evaluate_iqa_baseline import run_baseline_evaluation
from scripts.iqa.metrics import compute_iqa_metrics


def _make_textured_fundus(path: Path, radius: int = 200, brightness: float = 125.0, blur: bool = False) -> None:
    """Create a realistic synthetic 560x560 retinal fundus image on dark background."""
    h, w = 560, 560
    img = np.zeros((h, w, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:h, :w]
    mask = (xx - w // 2) ** 2 + (yy - h // 2) ** 2 <= radius**2

    # Warm fundus tones with radial shading and crisp vessels
    img[mask, 2] = int(min(255, brightness * 1.35))
    img[mask, 1] = int(min(255, brightness * 0.85))
    img[mask, 0] = int(min(255, brightness * 0.35))

    rng = np.random.default_rng(42)
    noise = rng.integers(-8, 9, size=(h, w, 1), dtype=np.int16)
    img[mask] = np.clip(img[mask].astype(np.int16) + noise[mask], 0, 255).astype(np.uint8)

    # Synthetic optic disc & sharp vascular tree so Laplacian variance & contrast pass easily
    cv2.circle(img, (w // 2 - 50, h // 2), 26, (180, 225, 245), -1)
    for angle in np.linspace(0, 2 * np.pi, 14, endpoint=False):
        x2 = int(w // 2 + np.cos(angle) * (radius - 20))
        y2 = int(h // 2 + np.sin(angle) * (radius - 20))
        cv2.line(img, (w // 2 - 50, h // 2), (x2, y2), (35, 50, 140), 3)
        cv2.line(img, (w // 2, h // 2), (x2, y2 - 15), (45, 70, 165), 2)

    if blur:
        img = cv2.GaussianBlur(img, (31, 31), sigmaX=12.0)

    cv2.imwrite(str(path), img)


def test_compute_iqa_metrics_numerators_denominators_and_review_distinction():
    # GT: 4 ungradable (0), 4 gradable (1)
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    # Preds:
    # GT=0: 2 UNGRADABLE, 1 REVIEW_REQUIRED, 1 GRADABLE (FAR = 1/4 = 0.25)
    # GT=1: 1 UNGRADABLE (hard FRR = 1/4 = 0.25), 1 REVIEW_REQUIRED (strict FRR = 2/4 = 0.50), 2 GRADABLE
    preds = [
        "UNGRADABLE",
        "UNGRADABLE",
        "REVIEW_REQUIRED",
        "GRADABLE",
        "UNGRADABLE",
        "REVIEW_REQUIRED",
        "GRADABLE",
        "GRADABLE",
    ]
    scores = [0.10, 0.20, 0.50, 0.80, 0.25, 0.60, 0.85, 0.92]

    res = compute_iqa_metrics(y_true=y_true, pred_statuses=preds, quality_scores=scores)

    assert res["rates"]["false_acceptance_rate_far"] == pytest.approx(0.25)
    assert res["rates"]["strict_false_rejection_rate_frr"] == pytest.approx(0.50)
    assert res["rates"]["hard_reject_false_rejection_rate_frr"] == pytest.approx(0.25)
    assert res["rates"]["gradability_sensitivity_true_accept_rate"] == pytest.approx(0.50)
    assert res["rates"]["gradability_specificity_true_stop_rate"] == pytest.approx(0.75)
    assert res["rates"]["review_required_rate_overall"] == pytest.approx(0.25)
    assert res["rates"]["review_required_rate_within_gt0"] == pytest.approx(0.25)
    assert res["rates"]["review_required_rate_within_gt1"] == pytest.approx(0.25)

    assert res["confusion_matrix_2x2"]["matrix"] == [[3, 1], [2, 2]]
    assert res["confusion_matrix_2x3"]["matrix"] == [[2, 1, 1], [1, 1, 2]]

    ranking = res["ranking_metrics"]
    assert ranking["available"] is True
    assert ranking["auroc_gradable"] > 0.75
    assert "higher quality_score => more likely GT=1" in ranking["gradable_spec"]["score_direction"]
    assert "higher (1.0 - quality_score) => more likely GT=0" in ranking["ungradable_spec"]["score_direction"]


def test_compute_iqa_metrics_handles_single_class_auroc_safely():
    res = compute_iqa_metrics(
        y_true=[1, 1, 1],
        pred_statuses=["GRADABLE", "REVIEW_REQUIRED", "GRADABLE"],
        quality_scores=[0.9, 0.6, 0.85],
    )
    assert res["ranking_metrics"]["available"] is False
    assert res["ranking_metrics"]["reason"] == "single_ground_truth_class_in_subset"


def test_duplicate_hash_and_patient_overlap_audit(tmp_path: Path):
    img1 = tmp_path / "img1.png"
    img1_copy = tmp_path / "img1_copy.png"
    img1_reencoded = tmp_path / "img1_reenc.jpg"
    img2_diff = tmp_path / "img2_diff.png"

    _make_textured_fundus(img1, radius=200, brightness=125.0, blur=False)
    img1_copy.write_bytes(img1.read_bytes())
    # Slight JPEG compression & minor brightness offset should stay near-duplicate
    cv2.imwrite(str(img1_reencoded), cv2.imread(str(img1)), [cv2.IMWRITE_JPEG_QUALITY, 75])
    # Very different dark blurred image with shifted circle
    _make_textured_fundus(img2_diff, radius=110, brightness=35.0, blur=True)

    sha1 = compute_sha256(img1)
    sha1c = compute_sha256(img1_copy)
    assert sha1 == sha1c

    records = []
    for sid, p, split in [
        ("s1", img1, "train"),
        ("s1c", img1_copy, "val"),
        ("s1r", img1_reencoded, "val"),
        ("s2", img2_diff, "test"),
    ]:
        ph, err_p = compute_phash(p)
        dh, err_d = compute_dhash(p)
        assert err_p is None and err_d is None
        records.append(
            {
                "sample_id": sid,
                "dataset": "synth",
                "split": split,
                "patient_id": sid,
                "rel_path": p.name,
                "sha256": compute_sha256(p),
                "phash": ph,
                "dhash": dh,
            }
        )

    exact_groups = compute_exact_duplicate_groups(records)
    assert len(exact_groups) == 1
    assert exact_groups[0]["count"] == 2

    near_pairs = find_near_duplicate_pairs(records, hash_key="phash", max_hamming=4)
    pair_ids = {(p["id_a"], p["id_b"]) for p in near_pairs}
    assert ("s1", "s1r") in pair_ids or ("s1r", "s1") in pair_ids
    assert all("s2" not in (p["id_a"], p["id_b"]) for p in near_pairs)

    clusters = cluster_duplicate_indices(len(records), [(0, 1), (0, 2)])
    assert clusters[0] == clusters[1] == clusters[2]
    assert clusters[3] != clusters[0]

    disjoint, overlaps = verify_disjoint_patient_splits({"train": ["p1", "p2"], "val": ["p3"], "eval": ["p4"]})
    assert disjoint is True
    assert all(o.overlap_count == 0 for o in overlaps)

    leaked, leak_res = verify_disjoint_patient_splits({"train": ["p1", "p2"], "val": ["p2", "p3"]})
    assert leaked is False
    assert leak_res[0].overlapping_patients == ("p2",)


def test_run_baseline_evaluation_end_to_end_and_duplicate_skip(tmp_path: Path):
    good_img = tmp_path / "good.png"
    bad_img = tmp_path / "bad.png"
    dup_img = tmp_path / "good_dup.png"
    missing_img = tmp_path / "does_not_exist.png"

    _make_textured_fundus(good_img, radius=210, brightness=125.0, blur=False)
    _make_textured_fundus(bad_img, radius=200, brightness=25.0, blur=True)
    dup_img.write_bytes(good_img.read_bytes())

    manifest_path = tmp_path / "manifest.csv"
    rows = [
        {
            "sample_id": "synth_1",
            "dataset": "deepdrid",
            "split": "validation",
            "patient_id": "p1",
            "modality": "CFP",
            "device": "unknown",
            "source_cohort": "Nicheng",
            "image_path": str(good_img),
            "gt_overall_quality": "1",
            "clarity": "10",
            "artifact": "0",
            "field_definition": "8",
            "is_canonical_unique": "True",
            "duplicate_cluster_id": "dd_c0001",
            "is_cross_split_duplicate": "True",
        },
        {
            "sample_id": "synth_2",
            "dataset": "deepdrid",
            "split": "evaluation",
            "patient_id": "p2",
            "modality": "CFP",
            "device": "unknown",
            "source_cohort": "Shanghai",
            "image_path": str(bad_img),
            "gt_overall_quality": "0",
            "clarity": "1",
            "artifact": "8",
            "field_definition": "4",
            "is_canonical_unique": "True",
            "duplicate_cluster_id": "dd_c0001",
            "is_cross_split_duplicate": "True",
        },
        {
            "sample_id": "synth_dup_skip",
            "dataset": "deepdrid",
            "split": "validation",
            "patient_id": "p1",
            "modality": "CFP",
            "device": "unknown",
            "source_cohort": "Nicheng",
            "image_path": str(dup_img),
            "gt_overall_quality": "1",
            "clarity": "10",
            "artifact": "0",
            "field_definition": "8",
            "is_canonical_unique": "False",
            "duplicate_cluster_id": "dd_c0001",
            "is_cross_split_duplicate": "False",
        },
        {
            "sample_id": "synth_missing",
            "dataset": "mshf",
            "split": "external",
            "patient_id": "",
            "modality": "UWF",
            "device": "Optos",
            "source_cohort": "UWF-mosaic",
            "image_path": str(missing_img),
            "gt_overall_quality": "0",
            "clarity": "",
            "artifact": "",
            "field_definition": "",
            "is_canonical_unique": "True",
            "duplicate_cluster_id": "dd_c0002",
            "is_cross_split_duplicate": "False",
        },
    ]

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "out"
    report = run_baseline_evaluation([manifest_path], out_dir, project_root=tmp_path)

    assert (out_dir / "predictions.csv").is_file()
    assert (out_dir / "metrics.json").is_file()
    assert (out_dir / "confusion_matrices.png").is_file()

    # Duplicate row skipped -> 3 canonical rows evaluated
    assert report["benchmark_metadata"]["total_evaluated_rows"] == 3
    # Relative POSIX manifest path (no machine-local drive prefixes)
    assert report["benchmark_metadata"]["manifest_files"] == ["manifest.csv"]
    # Missing file fails closed as FILE_NOT_FOUND UNGRADABLE and is recorded in image_errors
    assert report["benchmark_metadata"]["image_error_count"] == 1
    assert report["by_dataset"]["deepdrid"]["n_samples"] == 2
    assert report["by_dataset"]["mshf"]["n_samples"] == 1

    dup_ctrl = report["duplicate_controlled_evaluation"]
    assert dup_ctrl["eval_cross_split_dedup"]["excluded_sample_ids"] == ["synth_2"]
    assert dup_ctrl["eval_cross_split_dedup"]["combined"]["n_samples"] == 2
    assert dup_ctrl["symmetric_cross_split_dedup"]["excluded_sample_ids"] == ["synth_1", "synth_2"]
    assert dup_ctrl["symmetric_cross_split_dedup"]["combined"]["n_samples"] == 1
    assert dup_ctrl["all_verified_cluster_dedup"]["excluded_count"] == 1
    assert dup_ctrl["all_verified_cluster_dedup"]["combined"]["n_samples"] == 2

    saved = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert saved["benchmark_metadata"]["production_pil_fallback_bypassed"] is True
