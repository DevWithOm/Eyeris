"""
Dataset duplicate, perceptual-hash, and leakage audit utilities for EYERIS 2.0 IQA.

This module is strictly isolated to research manifests and never alters or uploads
raw retinal images.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


def compute_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute exact SHA-256 hex digest of a file without loading it entirely into RAM."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> tuple[str | None, str | None]:
    """
    Compute a 64-bit difference hash (dHash) using OpenCV.

    Returns (hex_digest, error_message).
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None, f"Failed to decode image for dHash: {image_path}"
    resized = cv2.resize(img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    width = (hash_size * hash_size) // 4
    return f"{val:0{width}x}", None


def compute_phash(image_path: str | Path, hash_size: int = 8, highfreq_factor: int = 4) -> tuple[str | None, str | None]:
    """
    Compute a 64-bit DCT perceptual hash (pHash) via OpenCV.

    Returns (hex_digest, error_message).
    """
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None, f"Failed to decode image for pHash: {image_path}"
    img_size = hash_size * highfreq_factor
    resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size].flatten()
    # Exclude DC component (index 0) when computing median to remain illumination-invariant
    ac = dct_low[1:]
    med = float(np.median(ac)) if ac.size > 0 else float(np.median(dct_low))
    bits = (dct_low > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    width = (hash_size * hash_size) // 4
    return f"{val:0{width}x}", None


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute bit Hamming distance between two hex-encoded equal-length hashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def find_near_duplicate_pairs(
    records: Sequence[dict],
    hash_key: str = "phash",
    max_hamming: int = 4,
    id_key: str = "sample_id",
) -> list[dict]:
    """
    Find all pairs of records whose perceptual hashes are within `max_hamming` bits.

    Uses vectorized uint64 XOR via numpy when hashes are 64-bit (16 hex chars).
    """
    valid = [(idx, r) for idx, r in enumerate(records) if r.get(hash_key)]
    if len(valid) < 2:
        return []

    hashes_int = np.array([int(r[hash_key], 16) for _, r in valid], dtype=np.uint64)
    # Precompute byte popcount table (0..255) for fast vectorized Hamming distance
    pop_lut = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    pairs: list[dict] = []
    n = len(valid)
    for i in range(n - 1):
        xor_arr = np.bitwise_xor(hashes_int[i], hashes_int[i + 1 :]).view(np.uint8).reshape(-1, 8)
        dists = pop_lut[xor_arr].sum(axis=1)
        matches = np.where(dists <= max_hamming)[0]
        rec_i = valid[i][1]
        for offset in matches:
            j = i + 1 + int(offset)
            rec_j = valid[j][1]
            pairs.append(
                {
                    "id_a": rec_i.get(id_key),
                    "id_b": rec_j.get(id_key),
                    "dataset_a": rec_i.get("dataset"),
                    "dataset_b": rec_j.get("dataset"),
                    "split_a": rec_i.get("split"),
                    "split_b": rec_j.get("split"),
                    "patient_a": rec_i.get("patient_id"),
                    "patient_b": rec_j.get("patient_id"),
                    "hamming_distance": int(dists[offset]),
                    "hash_type": hash_key,
                }
            )
    return pairs


def verify_visual_near_duplicates(
    records: Sequence[dict],
    candidate_pairs: Sequence[dict],
    project_root: Path | None = None,
    id_key: str = "sample_id",
    min_center_corr: float = 0.96,
    max_mae_128: float = 5.0,
) -> list[dict]:
    """
    Filter coarse perceptual-hash candidate pairs via pixel-level 128x128 MAE and
    central-ROI Pearson correlation to eliminate dark circular bezel collisions.
    """
    by_id = {r[id_key]: r for r in records}
    cache: dict[str, np.ndarray] = {}
    verified: list[dict] = []

    def _load_gray_128(sid: str) -> np.ndarray | None:
        if sid in cache:
            return cache[sid]
        rec = by_id.get(sid)
        if rec is None:
            return None
        p = Path(rec["image_path"])
        if not p.is_absolute() and project_root is not None:
            p = project_root / p
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None or im.size == 0:
            return None
        resized = cv2.resize(im, (128, 128), interpolation=cv2.INTER_AREA).astype(np.float32)
        cache[sid] = resized
        return resized

    seen: set[tuple[str, str]] = set()
    for p in candidate_pairs:
        id_a, id_b = str(p["id_a"]), str(p["id_b"])
        key = (min(id_a, id_b), max(id_a, id_b))
        if key in seen:
            continue
        seen.add(key)

        ia = _load_gray_128(id_a)
        ib = _load_gray_128(id_b)
        if ia is None or ib is None:
            continue
        mae = float(np.mean(np.abs(ia - ib)))
        ca = ia[32:96, 32:96].ravel()
        cb = ib[32:96, 32:96].ravel()
        if np.std(ca) <= 2.0 or np.std(cb) <= 2.0:
            continue
        corr = float(np.corrcoef(ca, cb)[0, 1])
        if corr >= min_center_corr and mae <= max_mae_128:
            verified.append(
                {
                    **p,
                    "center_corr": round(corr, 4),
                    "mae_128": round(mae, 3),
                }
            )
    return verified


def cluster_duplicate_indices(num_items: int, index_pairs: Iterable[tuple[int, int]]) -> list[int]:
    """Union-Find clustering assigning a deterministic cluster_id (min index) to each item."""
    parent = list(range(num_items))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b in index_pairs:
        union(a, b)
    return [find(i) for i in range(num_items)]


def compute_exact_duplicate_groups(
    records: Sequence[dict],
    sha_key: str = "sha256",
    id_key: str = "sample_id",
) -> list[dict]:
    """Group records sharing identical SHA-256 digests."""
    by_hash: dict[str, list[dict]] = {}
    for rec in records:
        digest = rec.get(sha_key)
        if digest:
            by_hash.setdefault(digest, []).append(rec)

    groups: list[dict] = []
    for digest, items in by_hash.items():
        if len(items) > 1:
            groups.append(
                {
                    "sha256": digest,
                    "count": len(items),
                    "members": [
                        {
                            "id": it.get(id_key),
                            "dataset": it.get("dataset"),
                            "split": it.get("split"),
                            "patient_id": it.get("patient_id"),
                            "rel_path": it.get("rel_path"),
                        }
                        for it in items
                    ],
                }
            )
    return groups


@dataclass(frozen=True)
class PatientOverlapResult:
    """Summary of patient overlap across dataset splits."""

    split_pair: tuple[str, str]
    overlap_count: int
    overlapping_patients: tuple[str, ...]


def verify_disjoint_patient_splits(
    split_to_patients: dict[str, Iterable[str]],
) -> tuple[bool, list[PatientOverlapResult]]:
    """Verify pairwise zero patient overlap across named splits."""
    names = sorted(split_to_patients.keys())
    sets = {name: {str(p) for p in split_to_patients[name] if p not in (None, "")} for name in names}
    overlaps: list[PatientOverlapResult] = []
    is_disjoint = True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s1, s2 = names[i], names[j]
            inter = sorted(sets[s1] & sets[s2])
            if inter:
                is_disjoint = False
            overlaps.append(
                PatientOverlapResult(
                    split_pair=(s1, s2),
                    overlap_count=len(inter),
                    overlapping_patients=tuple(inter),
                )
            )
    return is_disjoint, overlaps
