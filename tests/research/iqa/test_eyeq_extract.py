"""Unit tests for single-pass streaming selective EyeQ archive extractor."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest
from PIL import Image

from research.iqa.eyeq_extract import (
    ExtractionError,
    stream_selective_extract,
    validate_safe_archive_entry,
)


def _make_jpeg_bytes(color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="JPEG")
    return buf.getvalue()


def test_validate_safe_archive_entry_rejects_traversal():
    assert validate_safe_archive_entry("test/") is None
    assert validate_safe_archive_entry("test/1_right.jpeg") == "1_right.jpeg"
    for bad in ("../evil.jpeg", "test/../evil.jpeg", "/etc/passwd", "test\\1_right.jpeg", "other/1_right.jpeg"):
        with pytest.raises(ExtractionError):
            validate_safe_archive_entry(bad)


def test_stream_selective_extract_across_multipart_wrappers(tmp_path: Path):
    # Build an inner ZIP with a directory entry + 3 JPEGs (2 targets + 1 skipped), split mid-stream across 3 wrappers
    inner_buf = io.BytesIO()
    img1 = _make_jpeg_bytes((200, 10, 10), (40, 30))
    img_skip = _make_jpeg_bytes((10, 200, 10), (40, 30))
    img2 = _make_jpeg_bytes((10, 10, 200), (48, 36))
    with zipfile.ZipFile(inner_buf, "w") as izf:
        izf.writestr("test/", b"")
        izf.writestr("test/1_right.jpeg", img1, compress_type=zipfile.ZIP_DEFLATED)
        izf.writestr("test/99_skip.jpeg", img_skip, compress_type=zipfile.ZIP_DEFLATED)
        izf.writestr("test/2_left.jpeg", img2, compress_type=zipfile.ZIP_STORED)

    raw_split = inner_buf.getvalue()
    # Split deliberately at non-entry byte boundaries into 3 parts wrapped inside outer .zip files
    c1 = len(raw_split) // 3
    c2 = (2 * len(raw_split)) // 3
    slices = [raw_split[:c1], raw_split[c1:c2], raw_split[c2:]]
    part_specs: list[tuple[Path, str]] = []
    for idx, sl in enumerate(slices, start=1):
        outer = tmp_path / f"test.zip.00{idx}.zip"
        inner_name = f"test.zip.00{idx}"
        with zipfile.ZipFile(outer, "w", compression=zipfile.ZIP_DEFLATED) as ozf:
            ozf.writestr(inner_name, sl)
        part_specs.append((outer, inner_name))

    targets = {
        "1_right.jpeg": {
            "sample_id": "eyeq_test_1_right",
            "eyeq_image_filename": "1_right.jpeg",
            "patient_id": "eyepacs_pt_1",
            "eye_side": "right",
            "quality_id": 1,
            "quality_label": "Usable",
            "dr_grade": 0,
        },
        "2_left.jpeg": {
            "sample_id": "eyeq_test_2_left",
            "eyeq_image_filename": "2_left.jpeg",
            "patient_id": "eyepacs_pt_2",
            "eye_side": "left",
            "quality_id": 0,
            "quality_label": "Good",
            "dr_grade": 2,
        },
    }
    out_dir = tmp_path / "images"
    res = stream_selective_extract(part_specs=part_specs, target_filenames=targets, output_dir=out_dir)
    assert res["extracted_count"] == 2
    assert res["skipped_non_target_entries"] == 1
    assert (out_dir / "1_right.jpeg").read_bytes() == img1
    assert (out_dir / "2_left.jpeg").read_bytes() == img2
    assert not (out_dir / "99_skip.jpeg").exists()
    assert all(r["crc_status"] == "PASS" and r["pil_verify_status"] == "PASS" for r in res["records"])
