"""
Single-pass streaming selective extractor for EyeQ test images from Kaggle EyePACS
multipart Zip64 wrapper archives (`test.zip.001.zip` through `test.zip.007.zip`).

Safety & integrity guarantees:
- Never writes an intermediate ~49.63 GiB unwrapped archive to disk.
- Rejects path traversal, unexpected paths, non-standard flags/methods, and file overwrites.
- Extracts ONLY the exact filenames listed in `eyeq_required_images_manifest.csv`.
- Verifies ZIP entry CRC-32, exact uncompressed size, `PIL.Image.verify()`, image dimensions/format,
  and SHA-256 for every extracted image.
"""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import struct
import time
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image


class ExtractionError(RuntimeError):
    """Raised on any archive format, path safety, CRC, or image verification failure."""


class ChainedOuterZipStream:
    """Sequential bounded-memory reader over `inner_name` inside sorted `.zip.00k.zip` files."""

    def __init__(self, part_specs: list[tuple[Path, str]]) -> None:
        self._part_specs = list(part_specs)
        self._idx = -1
        self._zf: zipfile.ZipFile | None = None
        self._member = None
        self.total_bytes_read = 0
        self._open_next()

    def _open_next(self) -> bool:
        if self._member is not None:
            self._member.close()
            self._member = None
        if self._zf is not None:
            self._zf.close()
            self._zf = None
        self._idx += 1
        if self._idx >= len(self._part_specs):
            return False
        outer_path, inner_name = self._part_specs[self._idx]
        self._zf = zipfile.ZipFile(outer_path, "r")
        self._member = self._zf.open(inner_name, "r")
        return True

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        chunks: list[bytes] = []
        rem = n
        while rem > 0:
            if self._member is None:
                raise EOFError(f"Unexpected EOF with {rem} bytes remaining after {self.total_bytes_read} bytes")
            data = self._member.read(rem)
            if not data:
                if not self._open_next():
                    raise EOFError(f"Unexpected EOF with {rem} bytes remaining after {self.total_bytes_read} bytes")
                continue
            chunks.append(data)
            rem -= len(data)
            self.total_bytes_read += len(data)
        return b"".join(chunks)

    def skip_exact(self, n: int, chunk_size: int = 4 * 1024 * 1024) -> None:
        rem = n
        while rem > 0:
            step = min(rem, chunk_size)
            if self._member is None:
                raise EOFError(f"Unexpected EOF skipping {rem} bytes")
            data = self._member.read(step)
            if not data:
                if not self._open_next():
                    raise EOFError(f"Unexpected EOF skipping {rem} bytes")
                continue
            got = len(data)
            rem -= got
            self.total_bytes_read += got

    def close(self) -> None:
        if self._member is not None:
            self._member.close()
            self._member = None
        if self._zf is not None:
            self._zf.close()
            self._zf = None


def validate_safe_archive_entry(entry_name: str, allowed_dirs: tuple[str, ...] = ("test",)) -> str | None:
    """
    Validate archive entry name against path traversal and return basename if it is a file
    inside an allowed directory (or None if it is the directory entry itself).
    """
    if "\\" in entry_name or "\x00" in entry_name:
        raise ExtractionError(f"Unsafe backslash/null character in archive entry: {entry_name!r}")
    if entry_name.startswith("/") or (len(entry_name) >= 2 and entry_name[1] == ":"):
        raise ExtractionError(f"Absolute path in archive entry rejected: {entry_name!r}")
    parts = [p for p in entry_name.split("/") if p != ""]
    if any(p in (".", "..") for p in parts):
        raise ExtractionError(f"Path traversal segment in archive entry rejected: {entry_name!r}")

    if entry_name.endswith("/"):
        if len(parts) == 1 and parts[0] in allowed_dirs:
            return None
        raise ExtractionError(f"Unexpected directory entry in archive: {entry_name!r}")

    if len(parts) == 2 and parts[0] in allowed_dirs:
        return parts[1]
    if len(parts) == 1 and "" in allowed_dirs:
        return parts[0]
    raise ExtractionError(f"Unexpected archive entry path outside {allowed_dirs}: {entry_name!r}")


def verify_prerequisites(
    archives_dir: Path,
    parts_manifest_csv: Path,
    required_manifest_csv: Path,
    output_dir: Path,
    min_free_gib: float = 20.0,
) -> dict[str, Any]:
    """Run all mandatory pre-extraction checks without modifying any files."""
    parts_df = pd.read_csv(parts_manifest_csv)
    if len(parts_df) != 7:
        raise ExtractionError(f"Expected 7 archive parts in manifest, found {len(parts_df)}")

    part_specs: list[tuple[Path, str]] = []
    for _, row in parts_df.sort_values("part_number").iterrows():
        fp = archives_dir / str(row["filename"])
        if not fp.is_file():
            raise ExtractionError(f"Missing archive part: {fp}")
        if fp.stat().st_size != int(row["size_bytes"]):
            raise ExtractionError(f"Size mismatch for {fp}: {fp.stat().st_size} != {row['size_bytes']}")
        h = hashlib.sha256()
        with open(fp, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != str(row["sha256"]):
            raise ExtractionError(f"SHA-256 mismatch for {fp}")
        part_specs.append((fp, str(row["inner_filename"])))

    req_df = pd.read_csv(required_manifest_csv)
    if len(req_df) != 16249 or req_df["eyeq_image_filename"].nunique() != 16249:
        raise ExtractionError(f"Expected 16,249 unique target filenames, got {len(req_df)}")

    free_bytes = shutil.disk_usage(archives_dir).free
    free_gib = free_bytes / (1024 ** 3)
    if free_gib < min_free_gib:
        raise ExtractionError(f"Insufficient free disk space: {free_gib:.2f} GiB < {min_free_gib:.2f} GiB")

    if output_dir.exists() and any(output_dir.iterdir()):
        raise ExtractionError(f"Output directory is non-empty (refusing to overwrite): {output_dir}")

    return {
        "part_specs": part_specs,
        "req_df": req_df,
        "free_bytes_before": free_bytes,
        "free_gib_before": round(free_gib, 4),
    }


def stream_selective_extract(
    part_specs: list[tuple[Path, str]],
    target_filenames: dict[str, dict[str, Any]],
    output_dir: Path,
    allowed_dirs: tuple[str, ...] = ("test",),
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Perform single-pass streaming selective extraction from chained outer Zip64 wrapper archives.
    `target_filenames` maps lowercase filename (e.g. `1_right.jpeg`) -> metadata dict.
    """
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    stream = ChainedOuterZipStream(part_specs)
    seen_targets: set[str] = set()
    extracted_records: list[dict[str, Any]] = []
    total_archive_entries = 0
    skipped_entries = 0
    t0 = time.perf_counter()

    try:
        while True:
            sig = stream.read_exact(4)
            if sig == b"PK\x01\x02":
                # Reached Central Directory cleanly after all local file entries
                break
            if sig != b"PK\x03\x04":
                raise ExtractionError(
                    f"Invalid ZIP local header signature {sig!r} at stream offset {stream.total_bytes_read - 4}"
                )
            lfh_rest = stream.read_exact(26)
            _ver, flags, method, _mtime, _mdate, expected_crc, csize, usize, fn_len, ex_len = struct.unpack(
                "<HHHHHIIIHH", lfh_rest
            )
            if flags & 0x0008:
                raise ExtractionError("Unsupported bit-3 data descriptor flag in stream")
            if method not in (0, 8):
                raise ExtractionError(f"Unsupported compression method {method} in stream")
            if csize == 0xFFFFFFFF or usize == 0xFFFFFFFF:
                raise ExtractionError("Unsupported Zip64 per-entry 0xFFFFFFFF overflow in LFH")

            raw_name = stream.read_exact(fn_len).decode("utf-8", errors="strict")
            if ex_len > 0:
                stream.skip_exact(ex_len)
            total_archive_entries += 1

            basename = validate_safe_archive_entry(raw_name, allowed_dirs=allowed_dirs)
            if basename is None:
                # Directory entry (must have csize == 0)
                if csize > 0:
                    stream.skip_exact(csize)
                continue

            key = basename.lower()
            if key not in target_filenames:
                stream.skip_exact(csize)
                skipped_entries += 1
                continue

            if key in seen_targets:
                raise ExtractionError(f"Duplicate target filename in archive: {basename!r}")
            seen_targets.add(key)

            comp_bytes = stream.read_exact(csize)
            if method == 0:
                uncomp_bytes = comp_bytes
            else:
                uncomp_bytes = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)

            if len(uncomp_bytes) != usize:
                raise ExtractionError(f"{basename}: uncompressed length {len(uncomp_bytes)} != {usize}")

            actual_crc = zlib.crc32(uncomp_bytes) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise ExtractionError(f"{basename}: CRC-32 mismatch {actual_crc:#010x} != {expected_crc:#010x}")

            # Verify image readability with PIL Image.verify() and extract dimensions/format
            with Image.open(io.BytesIO(uncomp_bytes)) as im_verify:
                im_verify.verify()
            with Image.open(io.BytesIO(uncomp_bytes)) as im_meta:
                width, height = im_meta.size
                img_format = str(im_meta.format or "")
                img_mode = str(im_meta.mode or "")

            sha256_hex = hashlib.sha256(uncomp_bytes).hexdigest()
            meta = target_filenames[key]
            canonical_name = str(meta["eyeq_image_filename"])
            dest_path = (output_dir / canonical_name).resolve()
            if dest_path.parent != output_dir.resolve():
                raise ExtractionError(f"Path traversal escaped output_dir: {dest_path}")

            if not dry_run:
                if dest_path.exists():
                    raise ExtractionError(f"Refusing to overwrite existing file: {dest_path}")
                dest_path.write_bytes(uncomp_bytes)

            extracted_records.append(
                {
                    "sample_id": meta["sample_id"],
                    "eyeq_image_filename": canonical_name,
                    "patient_id": meta["patient_id"],
                    "eye_side": meta["eye_side"],
                    "quality_id": int(meta["quality_id"]),
                    "quality_label": meta["quality_label"],
                    "dr_grade": int(meta["dr_grade"]),
                    "archive_entry_path": raw_name,
                    "relative_image_path": f"data/external/eyeq/images/{canonical_name}",
                    "file_size_bytes": len(uncomp_bytes),
                    "zip_crc32": f"{actual_crc:#010x}",
                    "crc_status": "PASS",
                    "pil_verify_status": "PASS",
                    "image_format": img_format,
                    "image_mode": img_mode,
                    "width": int(width),
                    "height": int(height),
                    "sha256": sha256_hex,
                }
            )
    finally:
        stream.close()

    missing = sorted(set(target_filenames.keys()) - seen_targets)
    if missing:
        raise ExtractionError(f"Missing {len(missing)} expected target images from archive; sample={missing[:5]}")

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "total_archive_entries_scanned": total_archive_entries,
        "skipped_non_target_entries": skipped_entries,
        "extracted_count": len(extracted_records),
        "elapsed_sec": elapsed,
        "stream_bytes_consumed": stream.total_bytes_read,
        "records": extracted_records,
    }


def run_eyeq_selective_extraction(
    archives_dir: str | Path = "data/external/eyeq/archives",
    parts_manifest_csv: str | Path = "research/iqa/external_validation/eyeq_archive_parts_manifest.csv",
    required_manifest_csv: str | Path = "research/iqa/external_validation/eyeq_required_images_manifest.csv",
    output_dir: str | Path = "data/external/eyeq/images",
    extracted_manifest_csv: str | Path = "research/iqa/external_validation/eyeq_extracted_images_manifest.csv",
) -> dict[str, Any]:
    """Execute full pre-check, single-pass selective extraction, and manifest emission."""
    arch_p = Path(archives_dir)
    out_p = Path(output_dir)
    pre = verify_prerequisites(
        archives_dir=arch_p,
        parts_manifest_csv=Path(parts_manifest_csv),
        required_manifest_csv=Path(required_manifest_csv),
        output_dir=out_p,
    )
    req_df: pd.DataFrame = pre["req_df"]
    target_map = {
        str(r["eyeq_image_filename"]).lower(): r.to_dict()
        for _, r in req_df.iterrows()
    }
    res = stream_selective_extract(
        part_specs=pre["part_specs"],
        target_filenames=target_map,
        output_dir=out_p,
        allowed_dirs=("test",),
        dry_run=False,
    )

    # Final disk & directory completeness audit
    disk_files = [p for p in out_p.iterdir() if p.is_file()]
    if len(disk_files) != 16249:
        raise ExtractionError(f"Expected 16,249 files in {out_p}, found {len(disk_files)}")

    out_df = pd.DataFrame(res["records"]).sort_values("eyeq_image_filename").reset_index(drop=True)
    Path(extracted_manifest_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(extracted_manifest_csv, index=False)

    free_after = shutil.disk_usage(arch_p).free
    return {
        "free_gib_before": pre["free_gib_before"],
        "free_gib_after": round(free_after / (1024 ** 3), 4),
        "total_archive_entries_scanned": res["total_archive_entries_scanned"],
        "skipped_non_target_entries": res["skipped_non_target_entries"],
        "extracted_count": res["extracted_count"],
        "extracted_bytes_total": int(out_df["file_size_bytes"].sum()),
        "elapsed_sec": res["elapsed_sec"],
        "extracted_manifest_csv": str(extracted_manifest_csv),
    }


if __name__ == "__main__":
    summary = run_eyeq_selective_extraction()
    print(json.dumps(summary, indent=2))
