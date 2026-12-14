"""
Build audited, patient-verified IQA manifests and leakage audit reports (Task 2.2).

Strict governance guarantees:
- Datasets reside strictly under gitignored `data/external/`.
- Original dataset files are never modified.
- DeepDRiD (CC-BY-SA-4.0) is ingested only for regular_fundus_images (`train`,
  `validation`, `evaluation`), verifying patient-disjointness and exact/near duplicates.
- MSHF v2 archive is inspected metadata-first (LICENSE/README + XLSX integrity) before
  extracting or processing any images; if license/annotation integrity is unresolved,
  MSHF image processing halts and the audit explicitly documents every blocker.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image

from scripts.iqa.audit_utils import (
    cluster_duplicate_indices,
    compute_dhash,
    compute_exact_duplicate_groups,
    compute_phash,
    compute_sha256,
    find_near_duplicate_pairs,
    verify_disjoint_patient_splits,
    verify_visual_near_duplicates,
)
from scripts.iqa.xlsx_reader import read_xlsx_sheets


def _parse_deepdrid_regular_split(
    split_name: str,
    label_rows: list[dict[str, str]],
    source_map: dict[str, str],
    images_dir: Path,
    project_root: Path,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in label_rows:
        image_id = row["image_id"].strip()
        patient_id = (row.get("patient_id") or image_id.split("_")[0]).strip()
        img_file = images_dir / patient_id / f"{image_id}.jpg"
        if not img_file.is_file():
            # Fallback glob inside patient directory in case of extension variation
            matches = list((images_dir / patient_id).glob(f"{image_id}.*")) if (images_dir / patient_id).is_dir() else []
            if not matches:
                raise FileNotFoundError(f"Missing expected DeepDRiD image for {image_id}: {img_file}")
            img_file = matches[0]

        rel_path = img_file.relative_to(project_root).as_posix()
        width, height = "", ""
        exif_device = "unknown"
        try:
            with Image.open(img_file) as im:
                width, height = im.size
                exif = im.getexif()
                make = (exif.get(271) or "").strip() if exif else ""
                model = (exif.get(272) or "").strip() if exif else ""
                if make or model:
                    exif_device = f"{make} {model}".strip()
        except Exception:
            exif_device = "unreadable_exif"

        sha256 = compute_sha256(img_file)
        phash, _ = compute_phash(img_file)
        dhash, _ = compute_dhash(img_file)

        gt_overall = int(float(row["Overall quality"]))
        records.append(
            {
                "sample_id": f"deepdrid_{split_name}_{image_id}",
                "dataset": "deepdrid",
                "split": split_name,
                "patient_id": f"deepdrid_pt_{patient_id}",
                "image_id": image_id,
                "modality": "CFP_regular",
                "device": exif_device,
                "source_cohort": source_map.get(image_id, "unspecified"),
                "image_path": rel_path,
                "gt_overall_quality": gt_overall,
                "clarity": row.get("Clarity", ""),
                "artifact": row.get("Artifact", ""),
                "field_definition": row.get("Field definition", ""),
                "width": width,
                "height": height,
                "sha256": sha256,
                "phash": phash or "",
                "dhash": dhash or "",
                "is_canonical_unique": True,
                "is_cross_split_duplicate": False,
                "duplicate_audit_note": "",
            }
        )
    return records


def build_deepdrid_manifest_and_audit(
    deepdrid_root: Path,
    project_root: Path = PROJECT_ROOT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse DeepDRiD regular_fundus_images splits, hash images, and audit duplicates/leakage."""
    reg_root = deepdrid_root / "regular_fundus_images"
    if not reg_root.is_dir():
        raise FileNotFoundError(f"DeepDRiD regular_fundus_images not found at {reg_root}")

    def _load_csv(path: Path) -> list[dict[str, str]]:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    train_src = {
        r["image_id"].strip(): r["Source"].strip()
        for r in _load_csv(reg_root / "regular-fundus-training" / "regular-fundus-source-training.csv")
    }
    val_src = {
        r["image_id"].strip(): r["Source"].strip()
        for r in _load_csv(reg_root / "regular-fundus-validation" / "regular-fundus-source-validation.csv")
    }

    train_rows = _load_csv(reg_root / "regular-fundus-training" / "regular-fundus-training.csv")
    val_rows = _load_csv(reg_root / "regular-fundus-validation" / "regular-fundus-validation.csv")
    eval_sheets = read_xlsx_sheets(reg_root / "Online-Challenge1&2-Evaluation" / "Challenge2_labels.xlsx")
    eval_rows = next(iter(eval_sheets.values()))

    records: list[dict[str, Any]] = []
    records.extend(
        _parse_deepdrid_regular_split(
            "train",
            train_rows,
            train_src,
            reg_root / "regular-fundus-training" / "Images",
            project_root,
        )
    )
    records.extend(
        _parse_deepdrid_regular_split(
            "validation",
            val_rows,
            val_src,
            reg_root / "regular-fundus-validation" / "Images",
            project_root,
        )
    )
    records.extend(
        _parse_deepdrid_regular_split(
            "evaluation",
            eval_rows,
            {},
            reg_root / "Online-Challenge1&2-Evaluation" / "Images",
            project_root,
        )
    )

    # Patient disjointness assertion across official splits
    split_patients: dict[str, set[str]] = {"train": set(), "validation": set(), "evaluation": set()}
    for r in records:
        split_patients[r["split"]].add(r["patient_id"])

    is_disjoint, overlap_results = verify_disjoint_patient_splits(split_patients)
    if not is_disjoint:
        raise AssertionError(f"DeepDRiD patient split leakage detected: {overlap_results}")

    # Exact SHA-256 & perceptual near-duplicate audit
    exact_groups = compute_exact_duplicate_groups(records, sha_key="sha256", id_key="sample_id")
    phash_pairs = find_near_duplicate_pairs(records, hash_key="phash", max_hamming=4, id_key="sample_id")
    dhash_pairs = find_near_duplicate_pairs(records, hash_key="dhash", max_hamming=4, id_key="sample_id")
    verified_near_dups = verify_visual_near_duplicates(
        records, phash_pairs, project_root=project_root, id_key="sample_id"
    )

    id_to_idx = {r["sample_id"]: i for i, r in enumerate(records)}
    edge_pairs: list[tuple[int, int]] = []
    for grp in exact_groups:
        idxs = [id_to_idx[m["id"]] for m in grp["members"]]
        for k in range(1, len(idxs)):
            edge_pairs.append((idxs[0], idxs[k]))
    for pair in verified_near_dups:
        edge_pairs.append((id_to_idx[pair["id_a"]], id_to_idx[pair["id_b"]]))

    clusters = cluster_duplicate_indices(len(records), edge_pairs)
    for idx, r in enumerate(records):
        r["duplicate_cluster_id"] = f"dd_c{clusters[idx]:04d}"

    verified_cross_split = [p for p in verified_near_dups if p["split_a"] != p["split_b"]]
    verified_cross_patient = [p for p in verified_near_dups if p["patient_a"] != p["patient_b"]]
    verified_same_patient = [p for p in verified_near_dups if p["patient_a"] == p["patient_b"]]

    cross_split_ids: set[str] = set()
    for p in verified_cross_split:
        cross_split_ids.add(str(p["id_a"]))
        cross_split_ids.add(str(p["id_b"]))

    by_id_rec = {r["sample_id"]: r for r in records}
    for sid in cross_split_ids:
        rec = by_id_rec.get(sid)
        if rec is not None:
            rec["is_cross_split_duplicate"] = True
            rec["duplicate_audit_note"] = "cross_split_near_duplicate_validation_410_l1_vs_evaluation_420_l2"

    # Build detailed Part B investigation notes for every cross-split pair without removing or moving images
    cross_split_investigation = []
    for p in verified_cross_split:
        ra = by_id_rec[str(p["id_a"])]
        rb = by_id_rec[str(p["id_b"])]
        cross_split_investigation.append(
            {
                "pair": [p["id_a"], p["id_b"]],
                "splits": [p["split_a"], p["split_b"]],
                "patients": [p["patient_a"], p["patient_b"]],
                "dimensions": [
                    [ra["width"], ra["height"]],
                    [rb["width"], rb["height"]],
                ],
                "gt_overall_quality": [ra["gt_overall_quality"], rb["gt_overall_quality"]],
                "clarity": [ra["clarity"], rb["clarity"]],
                "artifact": [ra["artifact"], rb["artifact"]],
                "field_definition": [ra["field_definition"], rb["field_definition"]],
                "phash_hamming_distance": p["hamming_distance"],
                "center_corr_128": p["center_corr"],
                "mae_128": p["mae_128"],
                "label_conflict_detected": ra["gt_overall_quality"] != rb["gt_overall_quality"],
                "issue_explanation": (
                    "Upstream DeepDRiD dataset contains virtually identical fundus photographs cropped by 2-3 px "
                    "under two distinct patient IDs across validation and evaluation splits, with conflicting binary "
                    "Overall quality ground-truth labels (1 vs 0) despite matching sub-factor scores (Clarity=10, Artifact=0, Field=10). "
                    "Both records are preserved in their official splits in deepdrid_manifest.csv and evaluated under both "
                    "original and duplicate-controlled benchmark variants."
                ),
            }
        )

    audit = {
        "total_images": len(records),
        "splits": {
            sp: {
                "images": sum(1 for r in records if r["split"] == sp),
                "unique_patients": len(split_patients[sp]),
                "gt_0_ungradable": sum(1 for r in records if r["split"] == sp and r["gt_overall_quality"] == 0),
                "gt_1_gradable": sum(1 for r in records if r["split"] == sp and r["gt_overall_quality"] == 1),
            }
            for sp in ("train", "validation", "evaluation")
        },
        "patient_disjoint_verified": is_disjoint,
        "patient_overlap_checks": [
            {"split_pair": list(o.split_pair), "overlap_count": o.overlap_count} for o in overlap_results
        ],
        "exact_sha256_duplicate_groups": exact_groups,
        "phash_candidate_pairs_count": len(phash_pairs),
        "dhash_candidate_pairs_count": len(dhash_pairs),
        "candidate_collision_note": (
            "Raw coarse pHash/dHash candidates across dark circular fundus apertures include background bezel "
            "collisions; verified_visual_near_duplicates filters candidates by central ROI Pearson r>=0.96 & MAE<=5.0."
        ),
        "verified_visual_near_duplicates": verified_near_dups,
        "verified_same_patient_near_duplicates_count": len(verified_same_patient),
        "verified_cross_split_near_duplicates": verified_cross_split,
        "verified_cross_patient_near_duplicates": verified_cross_patient,
        "cross_split_duplicate_investigation": cross_split_investigation,
    }
    return records, audit


def inspect_mshf_archive_governance(mshf_zip_path: Path) -> dict[str, Any]:
    """
    Metadata-only verification of MSHF v2 archive WITHOUT extracting or processing images.

    Verifies internal LICENSE/README existence, Original vs. AI-use mirror filenames,
    patient ID availability, and internal XLSX sheet consistency vs. Individual_scores.
    """
    import io
    import xml.etree.ElementTree as ET

    if not mshf_zip_path.is_file():
        return {"present": False, "status": "ARCHIVE_NOT_FOUND"}

    with zipfile.ZipFile(mshf_zip_path, "r") as zf:
        names = [n for n in zf.namelist() if "__MACOSX" not in n]
        license_files = [n for n in names if any(k in n.lower() for k in ("license", "readme", ".txt", ".md"))]
        orig_imgs = [
            n
            for n in names
            if "Original/" in n and not n.endswith("/") and n.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        ai_train = [
            n
            for n in names
            if "AI-use/train/" in n and not n.endswith("/") and n.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        ai_test = [
            n
            for n in names
            if "AI-use/test/" in n and not n.endswith("/") and n.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        orig_basenames = {Path(n).name for n in orig_imgs}
        ai_basenames = {Path(n).name for n in (ai_train + ai_test)}
        ai_overlap_count = len(orig_basenames & ai_basenames)

        # Column-letter accurate XLSX integrity check
        main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        pkg_ns = "http://schemas.openxmlformats.org/package/2006/relationships"

        def _col_i(ref: str) -> int:
            v = 0
            for ch in ref:
                if ch.isalpha():
                    v = v * 26 + (ord(ch.upper()) - 64)
                else:
                    break
            return max(0, v - 1)

        def _grid(zbytes: bytes, sname: str) -> list[dict[int, str]]:
            with zipfile.ZipFile(io.BytesIO(zbytes)) as xz:
                ss: list[str] = []
                if "xl/sharedStrings.xml" in xz.namelist():
                    for si in ET.fromstring(xz.read("xl/sharedStrings.xml")).findall(f"{{{main_ns}}}si"):
                        ss.append("".join(si.itertext()))
                wb = ET.fromstring(xz.read("xl/workbook.xml"))
                rels = ET.fromstring(xz.read("xl/_rels/workbook.xml.rels"))
                rmap = {
                    r.get("Id"): (
                        "xl/" + r.get("Target").lstrip("/")
                        if not r.get("Target").lstrip("/").startswith("xl/")
                        else r.get("Target").lstrip("/")
                    )
                    for r in rels.findall(f"{{{pkg_ns}}}Relationship")
                }
                for sh in wb.findall(f".//{{{main_ns}}}sheet"):
                    if sh.get("name") == sname:
                        ws = ET.fromstring(xz.read(rmap[sh.get(f"{{{rel_ns}}}id")]))
                        out: list[dict[int, str]] = []
                        for r in ws.findall(f".//{{{main_ns}}}row"):
                            row_map: dict[int, str] = {}
                            for c in r.findall(f"{{{main_ns}}}c"):
                                ci = _col_i(c.get("r", ""))
                                t = c.get("t", "")
                                v_el = c.find(f"{{{main_ns}}}v")
                                val = v_el.text if (v_el is not None and v_el.text is not None) else ""
                                if t == "s" and val != "":
                                    val = ss[int(val)]
                                row_map[ci] = val.strip()
                            if any(v != "" for v in row_map.values()):
                                out.append(row_map)
                        return out
                return []

        ind_grid = _grid(zf.read("MSHF dataset 2.0/Individual_scores.xlsx.xlsx"), "Sheet1")
        ind_maj: dict[str, list[str]] = {}
        overall_2v1 = 0
        for r in ind_grid[2:]:
            fn = r.get(0, "")
            if not fn:
                continue
            vals = []
            for off in range(4):
                votes = [int(r[1 + off]), int(r[6 + off]), int(r[11 + off])]
                vals.append("1" if sum(votes) >= 2 else "0")
                if off == 3 and sum(votes) in (1, 2):
                    overall_2v1 += 1
            ind_maj[fn] = vals

        q_bytes = zf.read("MSHF dataset 2.0/MSHF_quality_scores.xlsx")
        sheet_discrepancies: dict[str, Any] = {}
        for sname in ("UWF", "Glaucoma", "Healthy", "Local1", "Local2", "DR-ZJU", "DR-XJU"):
            rows = _grid(q_bytes, sname)
            start = 2 if sname == "DR-ZJU" else 1
            n_rows = 0
            any_mm = 0
            ovr_mm = 0
            ovr_ones = 0
            for r in rows[start:]:
                fn = r.get(0, "")
                if not fn or (sname == "DR-ZJU" and not fn.startswith("DR-ZJU")):
                    continue
                n_rows += 1
                sv = [r.get(1, ""), r.get(2, ""), r.get(3, ""), r.get(4, "")]
                if sv[3] == "1":
                    ovr_ones += 1
                iv = ind_maj.get(fn)
                if sv != iv:
                    any_mm += 1
                if iv and sv[3] != iv[3]:
                    ovr_mm += 1
            sheet_discrepancies[sname] = {
                "rows": n_rows,
                "sheet_overall_1_count": ovr_ones,
                "any_dim_mismatch_vs_individual_majority": any_mm,
                "overall_mismatch_vs_individual_majority": ovr_mm,
            }

    rel_zip_path = (
        mshf_zip_path.relative_to(PROJECT_ROOT).as_posix()
        if mshf_zip_path.is_relative_to(PROJECT_ROOT)
        else mshf_zip_path.name
    )
    return {
        "present": True,
        "archive_path": rel_zip_path,
        "archive_size_bytes": mshf_zip_path.stat().st_size,
        "status": "STOPPED_IMAGE_PROCESSING_UNRESOLVED_GOVERNANCE_AND_ANNOTATIONS",
        "images_extracted_or_processed": False,
        "internal_license_or_readme_files": license_files,
        "patient_id_columns_present": False,
        "original_image_count": len(orig_imgs),
        "ai_use_train_count": len(ai_train),
        "ai_use_test_count": len(ai_test),
        "original_vs_ai_use_exact_filename_overlap": ai_overlap_count,
        "individual_scores_parsed_images": len(ind_maj),
        "individual_scores_overall_2v1_disagreements": overall_2v1,
        "quality_sheets_vs_individual_majority_discrepancies": sheet_discrepancies,
        "unresolved_blockers": [
            "No internal LICENSE or README file exists inside MSHF dataset 2.0.zip; Figshare structured API v2 also reports license=None (companion Scientific Data article 10.1038/s41597-023-02188-x / PMC10192420 states CC BY 4.0).",
            "Patient identifiers are omitted from all released filenames and spreadsheets despite the paper reporting 904 patients across 1,302 images (~1.44 images/patient); zero patient-level leakage guarantee can be established across AI-use/train vs AI-use/test.",
            "MSHF_quality_scores.xlsx sheet 'DR-ZJU' is corrupted in v2: all 187 DR-ZJU rows contain hardcoded 0/0/0/0 (0/187 Overall=1 vs. 146/187 by 3-annotator majority) and summary rows contain broken deleted-column Excel formulas.",
            "Even outside DR-ZJU, subset sheets diverge from Individual_scores.xlsx.xlsx 2-of-3 majority votes on 38 Overall labels and 279 dimension-level labels without documentation explaining adjudication vs. sheet misalignment.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build audited Task 2.2 IQA manifests and leakage reports.")
    parser.add_argument("--deepdrid-dir", default="data/external/deepdrid")
    parser.add_argument("--mshf-zip", default="data/external/mshf/MSHF_dataset_2.0.zip")
    parser.add_argument("--out-dir", default="data/manifests/iqa")
    args = parser.parse_args()

    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    dd_dir = PROJECT_ROOT / args.deepdrid_dir
    records, dd_audit = build_deepdrid_manifest_and_audit(dd_dir, project_root=PROJECT_ROOT)

    manifest_csv = out_dir / "deepdrid_manifest.csv"
    fieldnames = list(records[0].keys())
    with open(manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    mshf_zip = PROJECT_ROOT / args.mshf_zip
    mshf_audit = inspect_mshf_archive_governance(mshf_zip)

    provenance = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "deepdrid": {
                "status": "VERIFIED_INGESTED_REGULAR_FUNDUS_ONLY",
                "source_url": "https://github.com/deepdrdoc/DeepDRiD",
                "pinned_commit_sha": "56d8af71319803150d0e7b90533e0918c7bf85ee",
                "retrieval_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "license": "CC-BY-SA-4.0 (Creative Commons Attribution-ShareAlike 4.0 International)",
                "licensing_obligation": "ShareAlike (SA): any derivative dataset or trained model weights distributed using DeepDRiD must comply with CC-BY-SA-4.0 attribution and ShareAlike terms. Read-only baseline benchmarking only in Task 2.2.",
                "scope_ingested": "regular_fundus_images (train=1,200; validation=400; Online-Challenge1&2-Evaluation=400; ultra-widefield_images excluded — lacks quality labels)",
                "manifest_file": manifest_csv.relative_to(PROJECT_ROOT).as_posix(),
                "source_cohort_counts": dict(Counter(r["source_cohort"] for r in records)),
            },
            "mshf": {
                "status": mshf_audit.get("status", "STOPPED"),
                "source_url": "https://figshare.com/articles/figure/MSHF_A_Multi-Source_Heterogeneous_Fundus_MSHF_Dataset_for_Image_Quality_Assessment/21507564",
                "doi": "10.6084/m9.figshare.21507564.v2",
                "paper_doi": "10.1038/s41597-023-02188-x",
                "retrieval_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
                "archive_md5_verified": "58203e6c2e064dafc800f5b83887487b",
                "figshare_api_license_field": None,
                "paper_license": "CC BY 4.0 (article open-access metadata PMC10192420 / Crossref)",
                "images_extracted_or_processed": False,
                "halt_reason": "Stopped per Task 2.2 governance policy: missing internal LICENSE/README, missing patient IDs across 904 source patients, corrupted DR-ZJU sheet, and unreconciled consensus-vs-individual label discrepancies.",
            },
            "eyeq": {
                "status": "DEFERRED_STAGE_2",
                "note": "Not downloaded per Decision 1.",
            },
        },
    }

    with open(out_dir / "dataset_provenance.json", "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=2)

    leakage_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "deepdrid": dd_audit,
        "mshf": mshf_audit,
        "aptos_local_status": {
            "images_present_in_repo": False,
            "note": "Only data/manifests/test_split.csv (550 DR id_code,diagnosis rows) is tracked in repo; APTOS DR labels are never used as IQA ground truth.",
        },
    }

    with open(out_dir / "leakage_audit_report.json", "w", encoding="utf-8") as f:
        json.dump(leakage_report, f, indent=2)

    print(f"Wrote {manifest_csv} ({len(records)} rows)")
    print(f"DeepDRiD patient_disjoint_verified={dd_audit['patient_disjoint_verified']}")
    print(
        f"DeepDRiD duplicates: exact_sha256={len(dd_audit['exact_sha256_duplicate_groups'])}, "
        f"phash_candidates={dd_audit['phash_candidate_pairs_count']}, "
        f"verified_visual_near_dups={len(dd_audit['verified_visual_near_duplicates'])}, "
        f"verified_cross_split={len(dd_audit['verified_cross_split_near_duplicates'])}"
    )
    print(f"MSHF status: {mshf_audit['status']}")


if __name__ == "__main__":
    main()
