"""
Read-only post-extraction dataset audit for EyeQ test cohort (Task 2.4.5).

Verifies:
1. Exact 16,249 extracted images vs required & extracted manifests (0 missing, 0 unexpected, 0 duplicates).
2. Readability, RGB mode, JPEG format, dimensions, file sizes, quality labels, and patient/eye grouping.
3. Within-EyeQ exact SHA-256 duplicates and perceptual near-duplicates (pHash <= 4 + central-ROI r >= 0.96, MAE <= 5.0).
4. Cross-dataset leakage audit against DeepDRiD (`data/manifests/iqa/deepdrid_manifest.csv`).
"""

from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from scripts.iqa.audit_utils import (
    compute_dhash,
    compute_exact_duplicate_groups,
    compute_phash,
    compute_sha256,
    find_near_duplicate_pairs,
    verify_visual_near_duplicates,
)


def _hash_one(rec: dict[str, Any]) -> dict[str, Any]:
    p = rec["image_path"]
    ph, ph_err = compute_phash(p)
    dh, dh_err = compute_dhash(p)
    # Also verify PIL decode & RGB/JPEG metadata on disk
    pil_err = None
    w, h, fmt, mode = None, None, None, None
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im2:
            w, h = im2.size
            fmt = str(im2.format or "")
            mode = str(im2.mode or "")
    except Exception as exc:
        pil_err = str(exc)

    return {
        **rec,
        "phash": ph,
        "dhash": dh,
        "hash_error": ph_err or dh_err or pil_err,
        "disk_width": w,
        "disk_height": h,
        "disk_format": fmt,
        "disk_mode": mode,
    }


def run_post_extraction_audit(
    images_dir: str | Path = "data/external/eyeq/images",
    required_manifest_csv: str | Path = "research/iqa/external_validation/eyeq_required_images_manifest.csv",
    extracted_manifest_csv: str | Path = "research/iqa/external_validation/eyeq_extracted_images_manifest.csv",
    deepdrid_manifest_csv: str | Path = "data/manifests/iqa/deepdrid_manifest.csv",
    out_dup_csv: str | Path = "research/iqa/external_validation/eyeq_duplicate_audit.csv",
    out_cross_csv: str | Path = "research/iqa/external_validation/eyeq_deepdrid_cross_dataset_audit.csv",
    max_workers: int = 8,
) -> dict[str, Any]:
    img_dir = Path(images_dir)
    req_df = pd.read_csv(required_manifest_csv)
    ext_df = pd.read_csv(extracted_manifest_csv)
    dd_df = pd.read_csv(deepdrid_manifest_csv)

    disk_files = sorted(p.name for p in img_dir.iterdir() if p.is_file())
    req_names = set(req_df["eyeq_image_filename"].astype(str))
    ext_names = set(ext_df["eyeq_image_filename"].astype(str))
    disk_set = set(disk_files)

    missing_on_disk = sorted(req_names - disk_set)
    unexpected_on_disk = sorted(disk_set - req_names)
    manifest_mismatch = sorted(req_names ^ ext_names)

    eyeq_records = [
        {
            "sample_id": str(r["sample_id"]),
            "dataset": "eyeq_test",
            "split": "test",
            "patient_id": str(r["patient_id"]),
            "eye_side": str(r["eye_side"]),
            "quality_id": int(r["quality_id"]),
            "quality_label": str(r["quality_label"]),
            "dr_grade": int(r["dr_grade"]),
            "rel_path": str(r["relative_image_path"]),
            "image_path": str(img_dir / str(r["eyeq_image_filename"])),
            "sha256": str(r["sha256"]),
            "file_size_bytes": int(r["file_size_bytes"]),
        }
        for _, r in ext_df.iterrows()
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        hashed_eyeq = list(ex.map(_hash_one, eyeq_records))

    err_count = sum(1 for r in hashed_eyeq if r["hash_error"] is not None)
    non_rgb = sum(1 for r in hashed_eyeq if r["disk_mode"] != "RGB")
    non_jpeg = sum(1 for r in hashed_eyeq if r["disk_format"] != "JPEG")

    # Within-EyeQ exact SHA-256 duplicates
    eyeq_sha_groups = compute_exact_duplicate_groups(hashed_eyeq, sha_key="sha256", id_key="sample_id")
    # Within-EyeQ perceptual near-duplicates (pHash Hamming <= 4 -> central-ROI verify)
    eyeq_phash_cands = find_near_duplicate_pairs(hashed_eyeq, hash_key="phash", max_hamming=4, id_key="sample_id")
    eyeq_verified_dups = verify_visual_near_duplicates(
        hashed_eyeq, eyeq_phash_cands, min_center_corr=0.96, max_mae_128=5.0
    )

    # Save within-EyeQ duplicate audit CSV (exact + verified perceptual + unverified summary)
    dup_rows: list[dict[str, Any]] = []
    for grp in eyeq_sha_groups:
        m = grp["members"]
        for i in range(len(m)):
            for j in range(i + 1, len(m)):
                dup_rows.append(
                    {
                        "duplicate_type": "exact_sha256",
                        "sample_id_a": m[i]["id"],
                        "sample_id_b": m[j]["id"],
                        "patient_a": m[i]["patient_id"],
                        "patient_b": m[j]["patient_id"],
                        "same_patient": m[i]["patient_id"] == m[j]["patient_id"],
                        "hamming_distance": 0,
                        "center_corr": 1.0,
                        "mae_128": 0.0,
                        "sha256_match": grp["sha256"],
                    }
                )
    for vp in eyeq_verified_dups:
        dup_rows.append(
            {
                "duplicate_type": "verified_perceptual_phash",
                "sample_id_a": vp["id_a"],
                "sample_id_b": vp["id_b"],
                "patient_a": vp["patient_a"],
                "patient_b": vp["patient_b"],
                "same_patient": vp["patient_a"] == vp["patient_b"],
                "hamming_distance": vp["hamming_distance"],
                "center_corr": vp["center_corr"],
                "mae_128": vp["mae_128"],
                "sha256_match": "",
            }
        )
    dup_cols = [
        "duplicate_type",
        "sample_id_a",
        "sample_id_b",
        "patient_a",
        "patient_b",
        "same_patient",
        "hamming_distance",
        "center_corr",
        "mae_128",
        "sha256_match",
    ]
    pd.DataFrame(dup_rows, columns=dup_cols).to_csv(out_dup_csv, index=False)

    # Cross-dataset EyeQ vs DeepDRiD
    dd_records = [
        {
            "sample_id": str(r["sample_id"]),
            "dataset": "deepdrid",
            "split": str(r["split"]),
            "patient_id": str(r["patient_id"]),
            "rel_path": str(r["image_path"]),
            "image_path": str(r["image_path"]),
            "sha256": str(r["sha256"]),
            "phash": str(r["phash"]),
            "dhash": str(r["dhash"]),
        }
        for _, r in dd_df.iterrows()
    ]
    eyeq_shas = {r["sha256"]: r for r in hashed_eyeq}
    dd_shas = {r["sha256"]: r for r in dd_records}
    cross_sha_matches = sorted(set(eyeq_shas.keys()) & set(dd_shas.keys()))

    # Vectorized cross-dataset pHash comparison (max_hamming=6 for extra conservative sensitivity)
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    eyeq_hashes = np.array([int(r["phash"], 16) for r in hashed_eyeq], dtype=np.uint64)
    dd_hashes = np.array([int(r["phash"], 16) for r in dd_records], dtype=np.uint64)
    cross_cands: list[dict[str, Any]] = []
    for i, dh_val in enumerate(dd_hashes):
        xor_arr = np.bitwise_xor(dh_val, eyeq_hashes).view(np.uint8).reshape(-1, 8)
        dists = pop_lut[xor_arr].sum(axis=1)
        hits = np.where(dists <= 6)[0]
        for j in hits:
            cross_cands.append(
                {
                    "id_a": dd_records[i]["sample_id"],
                    "id_b": hashed_eyeq[j]["sample_id"],
                    "dataset_a": "deepdrid",
                    "dataset_b": "eyeq_test",
                    "split_a": dd_records[i]["split"],
                    "split_b": "test",
                    "patient_a": dd_records[i]["patient_id"],
                    "patient_b": hashed_eyeq[j]["patient_id"],
                    "hamming_distance": int(dists[j]),
                    "hash_type": "phash",
                }
            )
    combined_for_verify = hashed_eyeq + dd_records
    cross_verified = verify_visual_near_duplicates(
        combined_for_verify, cross_cands, min_center_corr=0.96, max_mae_128=5.0
    )

    cross_rows: list[dict[str, Any]] = []
    for sh in cross_sha_matches:
        er, dr = eyeq_shas[sh], dd_shas[sh]
        cross_rows.append(
            {
                "leakage_type": "exact_sha256",
                "deepdrid_sample_id": dr["sample_id"],
                "deepdrid_split": dr["split"],
                "eyeq_sample_id": er["sample_id"],
                "eyeq_patient_id": er["patient_id"],
                "hamming_distance": 0,
                "center_corr": 1.0,
                "mae_128": 0.0,
                "sha256": sh,
            }
        )
    for cv in cross_verified:
        cross_rows.append(
            {
                "leakage_type": "verified_perceptual_phash",
                "deepdrid_sample_id": cv["id_a"],
                "deepdrid_split": cv["split_a"],
                "eyeq_sample_id": cv["id_b"],
                "eyeq_patient_id": cv["patient_b"],
                "hamming_distance": cv["hamming_distance"],
                "center_corr": cv["center_corr"],
                "mae_128": cv["mae_128"],
                "sha256": "",
            }
        )
    cross_cols = [
        "leakage_type",
        "deepdrid_sample_id",
        "deepdrid_split",
        "eyeq_sample_id",
        "eyeq_patient_id",
        "hamming_distance",
        "center_corr",
        "mae_128",
        "sha256",
    ]
    pd.DataFrame(cross_rows, columns=cross_cols).to_csv(out_cross_csv, index=False)

    # Distributions
    widths = np.array([r["disk_width"] for r in hashed_eyeq], dtype=np.int64)
    heights = np.array([r["disk_height"] for r in hashed_eyeq], dtype=np.int64)
    sizes = np.array([r["file_size_bytes"] for r in hashed_eyeq], dtype=np.int64)
    pt_counts = ext_df.groupby("patient_id").size()

    return {
        "counts": {
            "required_rows": int(len(req_df)),
            "extracted_manifest_rows": int(len(ext_df)),
            "disk_file_count": int(len(disk_files)),
            "missing_on_disk": len(missing_on_disk),
            "unexpected_on_disk": len(unexpected_on_disk),
            "manifest_mismatch": len(manifest_mismatch),
            "decode_or_pil_errors": err_count,
            "non_rgb_count": non_rgb,
            "non_jpeg_count": non_jpeg,
        },
        "quality_distribution": ext_df["quality_label"].value_counts().to_dict(),
        "patient_and_eye": {
            "unique_patients": int(ext_df["patient_id"].nunique()),
            "single_eye_patients": int((pt_counts == 1).sum()),
            "two_eye_patients": int((pt_counts == 2).sum()),
            "patients_gt2_images": int((pt_counts > 2).sum()),
            "eye_side_counts": ext_df["eye_side"].value_counts().to_dict(),
        },
        "dimensions_and_size": {
            "width_min_p25_med_p75_max": [int(widths.min()), int(np.percentile(widths, 25)), int(np.median(widths)), int(np.percentile(widths, 75)), int(widths.max())],
            "height_min_p25_med_p75_max": [int(heights.min()), int(np.percentile(heights, 25)), int(np.median(heights)), int(np.percentile(heights, 75)), int(heights.max())],
            "size_bytes_min_p25_med_p75_max_total": [int(sizes.min()), int(np.percentile(sizes, 25)), int(np.median(sizes)), int(np.percentile(sizes, 75)), int(sizes.max()), int(sizes.sum())],
        },
        "within_eyeq_duplicates": {
            "exact_sha256_groups": len(eyeq_sha_groups),
            "exact_sha256_pairs": sum(len(g["members"]) * (len(g["members"]) - 1) // 2 for g in eyeq_sha_groups),
            "phash_hamming_le4_candidates": len(eyeq_phash_cands),
            "verified_visual_near_duplicate_pairs": len(eyeq_verified_dups),
            "verified_pairs": eyeq_verified_dups[:20],
        },
        "cross_dataset_vs_deepdrid": {
            "deepdrid_rows_checked": int(len(dd_records)),
            "exact_sha256_matches": len(cross_sha_matches),
            "phash_hamming_le6_candidates": len(cross_cands),
            "verified_visual_near_duplicate_pairs": len(cross_verified),
        },
    }


if __name__ == "__main__":
    summary = run_post_extraction_audit()
    print(json.dumps(summary, indent=2))
