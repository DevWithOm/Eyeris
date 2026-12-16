"""
DeepDRiD IQA manifest loader, validator, Google Drive/Colab path mapper, and Dataset.

Label mapping verified directly against official DeepDRiD `Readme.docx`:
- `Overall quality = 0` -> 0 (`UNGRADABLE`: "Quality is not good enough for the diagnosis of retinal diseases")
- `Overall quality = 1` -> 1 (`GRADABLE`: "Quality is good enough for the diagnosis of retinal diseases")

Never creates random splits, never uses DR disease levels (`left_eye_DR_Level`,
`right_eye_DR_Level`, `patient_DR_Level`) as IQA labels, and enforces zero
patient-level split leakage across official train / validation / evaluation folds.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from research.iqa.config import IQADataConfig


IQA_CLASS_NAMES: dict[int, str] = {
    0: "UNGRADABLE",
    1: "GRADABLE",
}

OFFICIAL_SPLITS = ("train", "validation", "evaluation")
REQUIRED_MANIFEST_COLUMNS = (
    "sample_id",
    "dataset",
    "split",
    "patient_id",
    "image_path",
    "gt_overall_quality",
)


class ManifestValidationError(ValueError):
    """Raised when an IQA manifest violates integrity, label, duplicate, or leakage rules."""


def resolve_manifest_image_path(
    raw_image_path: str,
    cfg: IQADataConfig,
    project_root: Path,
) -> Path:
    """
    Resolve a manifest `image_path` cleanly for both local runs and Google Colab / Drive.

    If `cfg.data_root_override` is set and `raw_image_path` starts with
    `cfg.manifest_path_prefix` (e.g. `data/external/deepdrid`), that prefix is swapped
    with `cfg.data_root_override`. Otherwise resolves relative to `data_root_override`
    or `project_root`.
    """
    normalized = raw_image_path.replace("\\", "/").lstrip("./")
    p = Path(normalized)
    if p.is_absolute():
        return p

    if cfg.data_root_override:
        base = Path(cfg.data_root_override)
        prefix = cfg.manifest_path_prefix.replace("\\", "/").strip("/")
        if prefix and (normalized == prefix or normalized.startswith(prefix + "/")):
            rel_sub = normalized[len(prefix) :].lstrip("/")
            return base / rel_sub
        return base / normalized

    return project_root / normalized


def load_leakage_report_summary(
    cfg: IQADataConfig,
    project_root: Path,
) -> dict[str, Any]:
    """Load the Task 2.2 leakage audit summary so evaluation reports retain duplicate context."""
    lp = Path(cfg.leakage_report_path)
    if not lp.is_absolute():
        lp = project_root / lp
    if not lp.is_file():
        return {"available": False, "path": cfg.leakage_report_path}

    with open(lp, "r", encoding="utf-8") as f:
        raw = json.load(f)
    dd = raw.get("deepdrid", {})
    return {
        "available": True,
        "path": cfg.leakage_report_path,
        "patient_disjoint_verified": dd.get("patient_disjoint_verified"),
        "exact_sha256_duplicate_count": len(dd.get("exact_sha256_duplicate_groups", [])),
        "verified_same_patient_near_duplicates_count": dd.get("verified_same_patient_near_duplicates_count"),
        "cross_split_duplicate_investigation": dd.get("cross_split_duplicate_investigation", []),
    }


def load_and_validate_manifest(
    cfg: IQADataConfig,
    project_root: Path,
    verify_images_exist: bool = True,
) -> dict[str, Any]:
    """
    Load manifest CSV, verify schema, labels, patient disjointness, duplicate integrity,
    and image readability paths. Returns split-grouped validated records plus an audit dict.
    """
    cfg.validate()
    manifest_file = Path(cfg.manifest_path)
    if not manifest_file.is_absolute():
        manifest_file = project_root / manifest_file
    if not manifest_file.is_file():
        raise ManifestValidationError(f"Manifest CSV not found: {manifest_file}")

    with open(manifest_file, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise ManifestValidationError(f"Manifest missing required columns: {missing_cols}")
        raw_rows = list(reader)

    if not raw_rows:
        raise ManifestValidationError(f"Manifest CSV is empty: {manifest_file}")

    seen_sample_ids: set[str] = set()
    path_to_splits: dict[str, set[str]] = {}
    sha_to_splits: dict[str, set[str]] = {}
    patient_to_splits: dict[str, set[str]] = {}
    split_records: dict[str, list[dict[str, Any]]] = {sp: [] for sp in OFFICIAL_SPLITS}
    missing_files: list[str] = []
    excluded_cross_split_ids: list[str] = []

    for idx, row in enumerate(raw_rows, start=2):
        sample_id = (row.get("sample_id") or "").strip()
        split = (row.get("split") or "").strip()
        patient_id = (row.get("patient_id") or "").strip()
        raw_path = (row.get("image_path") or "").strip()
        raw_label = (row.get("gt_overall_quality") or "").strip()

        if not sample_id:
            raise ManifestValidationError(f"Row {idx}: empty sample_id")
        if sample_id in seen_sample_ids:
            raise ManifestValidationError(f"Row {idx}: duplicate sample_id {sample_id!r}")
        seen_sample_ids.add(sample_id)

        if split not in OFFICIAL_SPLITS:
            raise ManifestValidationError(
                f"Row {idx} ({sample_id}): invalid split {split!r}; expected {OFFICIAL_SPLITS}"
            )
        if not patient_id:
            raise ManifestValidationError(f"Row {idx} ({sample_id}): missing patient_id")
        if not raw_path:
            raise ManifestValidationError(f"Row {idx} ({sample_id}): missing image_path")

        # Parse binary IQA label strictly (reject DR grades 2/3/4, NaN, empty strings)
        try:
            label_int = int(raw_label)
        except ValueError as exc:
            raise ManifestValidationError(
                f"Row {idx} ({sample_id}): invalid non-integer gt_overall_quality={raw_label!r}"
            ) from exc
        if label_int not in (0, 1):
            raise ManifestValidationError(
                f"Row {idx} ({sample_id}): gt_overall_quality must be 0 or 1, got {label_int}"
            )

        # Duplicate & leakage assertions across splits
        resolved = resolve_manifest_image_path(raw_path, cfg=cfg, project_root=project_root)
        norm_resolved = str(resolved)
        path_to_splits.setdefault(norm_resolved, set()).add(split)
        if len(path_to_splits[norm_resolved]) > 1:
            raise ManifestValidationError(
                f"Image path duplicated across splits {sorted(path_to_splits[norm_resolved])}: {norm_resolved}"
            )

        sha = (row.get("sha256") or "").strip()
        if sha:
            sha_to_splits.setdefault(sha, set()).add(split)
            if len(sha_to_splits[sha]) > 1:
                raise ManifestValidationError(
                    f"Exact SHA-256 duplicate {sha} spans splits {sorted(sha_to_splits[sha])}"
                )

        patient_to_splits.setdefault(patient_id, set()).add(split)
        if len(patient_to_splits[patient_id]) > 1:
            raise ManifestValidationError(
                f"Patient {patient_id!r} appears across multiple splits: {sorted(patient_to_splits[patient_id])}"
            )

        is_canonical = str(row.get("is_canonical_unique", "True")).strip().lower() not in ("false", "0", "no")
        if not is_canonical:
            continue

        is_cross_dup = str(row.get("is_cross_split_duplicate", "False")).strip().lower() in ("true", "1", "yes")
        if is_cross_dup:
            if cfg.cross_split_duplicate_policy == "exclude_eval_cross_split_leak" and split == "evaluation":
                excluded_cross_split_ids.append(sample_id)
                continue
            if cfg.cross_split_duplicate_policy == "exclude_symmetric_cross_split_leak":
                excluded_cross_split_ids.append(sample_id)
                continue

        if verify_images_exist and not resolved.is_file():
            missing_files.append(f"{sample_id} -> {resolved}")

        split_records[split].append(
            {
                **row,
                "sample_id": sample_id,
                "split": split,
                "patient_id": patient_id,
                "gt_overall_quality": label_int,
                "resolved_path": resolved,
                "is_cross_split_duplicate": is_cross_dup,
            }
        )

    if missing_files:
        preview = "; ".join(missing_files[:5])
        raise ManifestValidationError(
            f"Missing {len(missing_files)} dataset image file(s). First examples: {preview}"
        )

    # Record whether any cross-split duplicate rows remain active under current policy
    remaining_cross_dups = [
        r["sample_id"]
        for recs in split_records.values()
        for r in recs
        if r.get("is_cross_split_duplicate")
    ]

    summary = {
        "manifest_path": cfg.manifest_path,
        "dataset_version": cfg.dataset_version,
        "cross_split_duplicate_policy": cfg.cross_split_duplicate_policy,
        "excluded_cross_split_ids": excluded_cross_split_ids,
        "remaining_flagged_cross_split_ids": remaining_cross_dups,
        "split_counts": {
            sp: {
                "images": len(split_records[sp]),
                "patients": len({r["patient_id"] for r in split_records[sp]}),
                "class_counts": dict(Counter(r["gt_overall_quality"] for r in split_records[sp])),
            }
            for sp in OFFICIAL_SPLITS
        },
        "patient_disjoint_verified": True,
        "leakage_audit_summary": load_leakage_report_summary(cfg, project_root),
    }

    return {"splits": split_records, "summary": summary}


def compute_binary_class_weights(labels: Sequence[int]) -> torch.Tensor:
    """
    Compute balanced inverse-frequency weights `[w_0, w_1]` for CrossEntropyLoss.

    Normalized so sum == 2.0 (mean weight == 1.0): `w_c = N / (2 * count_c)`.
    """
    counts = Counter(int(y) for y in labels)
    if counts.get(0, 0) == 0 or counts.get(1, 0) == 0:
        raise ValueError(f"Both classes 0 and 1 must be present to compute class weights; got {dict(counts)}")
    total = counts[0] + counts[1]
    w0 = total / (2.0 * counts[0])
    w1 = total / (2.0 * counts[1])
    return torch.tensor([w0, w1], dtype=torch.float32)


class DeepDRiDIQADataset(Dataset):
    """
    PyTorch Dataset returning `(image_tensor, binary_label, record_metadata)`.

    Optionally accepts `base_resize_transform` to cache the deterministic
    pre-resized RGB PIL image in memory across epochs without altering pixel values.
    """

    def __init__(
        self,
        records: Sequence[dict[str, Any]],
        transform: Callable[[Image.Image], torch.Tensor],
        base_resize_transform: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.base_resize_transform = base_resize_transform
        self._resized_cache: dict[int, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, dict[str, Any]]:
        rec = self.records[index]
        if self.base_resize_transform is not None:
            cached_im = self._resized_cache.get(index)
            if cached_im is None:
                img_path = Path(rec["resolved_path"])
                with Image.open(img_path) as im:
                    cached_im = self.base_resize_transform(im.convert("RGB"))
                self._resized_cache[index] = cached_im
            tensor = self.transform(cached_im)
        else:
            img_path = Path(rec["resolved_path"])
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
                tensor = self.transform(rgb)
        label = int(rec["gt_overall_quality"])
        meta = {
            "sample_id": rec["sample_id"],
            "split": rec["split"],
            "patient_id": rec["patient_id"],
            "image_id": str(rec.get("image_id", "")),
            "source_cohort": str(rec.get("source_cohort", "")),
            "clarity": str(rec.get("clarity", "")),
            "artifact": str(rec.get("artifact", "")),
            "field_definition": str(rec.get("field_definition", "")),
            "image_path": str(rec["image_path"]),
            "is_cross_split_duplicate": bool(rec.get("is_cross_split_duplicate", False)),
        }
        return tensor, label, meta
