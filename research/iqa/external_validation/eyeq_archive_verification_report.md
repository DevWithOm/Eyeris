# EYERIS IQA — Task 2.4.4: Pre-Extraction Archive Verification Report

**Project:** `DevWithOm/Eyeris` | **Branch:** `eyeris-v2`  
**Archive Location:** `E:\Minor project redesign\Eyeris\data\external\eyeq\archives\`  
**Strict Restrictions Honored:** Read-only archive inspection only; zero files renamed, unwrapped, deleted, or extracted to disk; zero model/threshold/production changes; zero commits/pushes.

---

## Pre-Extraction Decision: **`GO` (Via Streaming Selective Extraction Only) / `NO-GO` for Two-Stage Disk Unwrapping Without Freeing Space**

* **Archive Integrity & Completeness:** **PASSED (`100%`)** — all 7 outer Zip64 archives passed `7z t` (`Everything is Ok`), and inner split-archive metadata matches **`16,249 / 16,249`** entries in `eyeq_required_images_manifest.csv` (`17,336,495,017` bytes = **`16.1459 GiB`** uncompressed).
* **Why Filename Stripping Is Forbidden:** The `.zip` suffix on `test.zip.001.zip..007.zip` is **NOT** a cosmetic browser-appended extension; each file is an actual **single-member Zip64 outer wrapper archive** containing one inner file (`test.zip.001..007`). **Do NOT rename `test.zip.00k.zip -> test.zip.00k`!**
* **Storage Feasibility on `E:\` (`49.18 GiB` Free):**
  * **Two-stage disk unwrapping (`test.zip.001.zip..007.zip` → `test.zip.001..007` on disk → `7z x`):** **`NO-GO`** on current disk space (`49.6298 GiB` unwrapped parts + `16.1459 GiB` extracted JPEGs = **`65.7757 GiB` needed** while preserving original `.zip` parts, exceeding `E:\`'s `49.18 GiB` free space by `16.60 GiB` — even unwrapping `test.zip.001..007` alone exceeds `49.18 GiB` by `0.45 GiB`). Would require freeing **`>= 25 GiB`** on `E:\` first.
  * **Single-pass Streaming Selective Extraction (Recommended):** **`GO`** — Because all 7 outer `.zip` files passed `7z t` and the inner split-ZIP stream has `flags = 0x0` (`0` data descriptors, standard Store/Deflate methods `{0, 8}`), streaming `test.zip.001..007` sequentially in Python RAM (`~8 MB` buffer) directly extracts **only the `16,249` EyeQ JPEGs (`16.1459 GiB`)** with inline CRC-32 verification while keeping **all 7 original `.zip` archives untouched** (`~33 GiB` remaining free on `E:\`!).

---

## 1. Seven-Part Presence, Sizes & SHA-256 Hashes (`eyeq_archive_parts_manifest.csv`)

Verified directly in `E:\Minor project redesign\Eyeris\data\external\eyeq\archives\`:

| Part | Outer Filename | Outer Size (Bytes / GiB) | Inner Filename | Inner Uncompressed (Bytes / GiB) | Inner CRC-32 | Outer Archive SHA-256 |
| :---: | :--- | :---: | :--- | :---: | :---: | :--- |
| 1 | `test.zip.001.zip` | 8,391,158,403 (7.8149) | `test.zip.001` | 8,388,608,000 (7.8125) | `0x8967761a` | `fe5179f862a066ac6c2f12951f3b267a75c27d649682f0868d33fea46a890e98` |
| 2 | `test.zip.002.zip` | 8,391,159,180 (7.8149) | `test.zip.002` | 8,388,608,000 (7.8125) | `0x777f1671` | `3399b0ca93612249530f15c4c8df8f0bb08a1c0882360dd09fc03042bfe94c56` |
| 3 | `test.zip.003.zip` | 8,391,159,660 (7.8149) | `test.zip.003` | 8,388,608,000 (7.8125) | `0xf5a7e0b6` | `0a36dbd5536ddd86f4201b0477a2bea1eb6a8ded5e5da924957e94fe45467340` |
| 4 | `test.zip.004.zip` | 8,391,159,945 (7.8149) | `test.zip.004` | 8,388,608,000 (7.8125) | `0xa6dbeccf` | `3986a85a46a2d45d1547035162092dae1364341f3134d9953482294fee448c4d` |
| 5 | `test.zip.005.zip` | 8,391,159,792 (7.8149) | `test.zip.005` | 8,388,608,000 (7.8125) | `0x3cf3236d` | `63de8bda3413785c9e13f3a2e464ce7d003d712f7a1e6ec87cab4982057d01b8` |
| 6 | `test.zip.006.zip` | 8,391,159,176 (7.8149) | `test.zip.006` | 8,388,608,000 (7.8125) | `0x54c8a118` | `15c2689713883c520b27d1bfb2d599b4f5fbb3b10f5faa1111030cc16d135608` |
| 7 | `test.zip.007.zip` | 2,955,860,512 (2.7529) | `test.zip.007` | 2,957,950,430 (2.7548) | `0x2cf2e213` | `f6afb4b74c8f15904e11a411e60514f6f3f858471fd076fc6943d47ef546f07c` |
| **Total** | **7 parts** | **53,302,816,668 (49.6421 GiB)** | `test.zip.001..007` | **53,289,598,430 (49.6298 GiB)** | — | — |

* Zero missing, zero-byte, or truncated parts (`test.zip.001..006` are uniform `8,000 MiB = 8,388,608,000` byte inner chunks; `test.zip.007` is the final `2.7548 GiB` segment).

---

## 2. Binary Format & Multipart Structure Verification

1. **Outer File Headers & Footers (`test.zip.001.zip..007.zip`):**
   * All 7 begin with Zip64 Local File Header (`50 4b 03 04 2d 00 00 00 08 00`, deflate method `8`) and end with single-entry EOCD (`50 4b 05 06 00 00 00 00 01 00 01 00 4e 00 00 00`).
   * **Conclusion:** Browser did **not** misname raw split pieces — Kaggle serves each split segment inside a valid Zip64 wrapper. Renaming is inappropriate; each wrapper must be decoded/streamed.
2. **Inner Split-Archive Signature & Central Directory (Read-Only Memory Inspection):**
   * `test.zip.001` inner header begins cleanly with `50 4b 03 04 14 03 ... 74 65 73 74 2f` (`PK\x03\x04 ... test/`).
   * `test.zip.002` inner header continues mid-compressed stream (`2e 19 76 a7 ...`).
   * `test.zip.007` ends with a standard ZIP End-of-Central-Directory (`50 4b 05 06`, `total_entries = 53,577` [`test/` + `53,576` JPEGs], `cd_size = 4,140,743` bytes = `3.95 MiB`, `zip64_size_records = 0`).
   * All `53,577` inner records use `flags = 0x0` (zero data descriptors; inline header sizes match Central Directory) and compression methods `{0: Store, 8: Deflate}`.
   * **Exact Inner Manifest Match:** **`16,249 / 16,249` (`100.0000%`)** of [eyeq_required_images_manifest.csv](./eyeq_required_images_manifest.csv) entries are indexed under `test/<stem>.jpeg` inside the inner Central Directory, totaling **`17,336,495,017` bytes (`16.1459 GiB` uncompressed / `14.8527 GiB` compressed)**.

---

## 3. 7-Zip (`26.06 x64`) Integrity Test Output

Command executed: `C:\Program Files\7-Zip\7z.exe t "E:\Minor project redesign\Eyeris\data\external\eyeq\archives\*.zip" -bb0`
* Exit code: **`0`**
* Summary output:
  * `Archives: 7`
  * `OK archives: 7`
  * `Files: 7`
  * `Size: 53289598430`
  * `Compressed: 53302816668`
  * Every single archive (`test.zip.001.zip` through `test.zip.007.zip`) reported **`Everything is Ok`**.

---

## 4. Storage Feasibility & Safe Next Execution Options

* **Measured Disk Capacity Now:** **`E:\` = `49.18 GiB` free**; `C:\` = `5.69 GiB` free.
* **Manifest Verification:** [eyeq_required_images_manifest.csv](./eyeq_required_images_manifest.csv) confirmed present (`1,988,792` bytes, `16,249` target entries).

| Extraction Strategy | Additional Disk Space Needed Before Archive Cleanup | Preserves Original `.zip`s Until Image Verification Passes? | Safe on Current `E:\` (`49.18 GiB` Free)? |
| :--- | :---: | :---: | :---: |
| Standard 2-step disk unwrap (`test.zip.001..007` + `16,249` JPEGs) | `49.63 + 16.15 = 65.78 GiB` (~`72 GiB` w/ margin) | Yes | **NO** (short by `~16.6–23 GiB`) |
| Bulk extraction of all `53,576` images | `~105+ GiB` | Yes | **NO** (prohibited & out-of-space) |
| **Streaming selective extraction in Python (read `.zip.001.zip..007.zip` directly in RAM -> write only `16,249` JPEGs)** | **`16.1459 GiB` (~`17 GiB` w/ NTFS overhead)** | **Yes (100% untouched)** | **YES (`~32 GiB` buffer remains free!)** |

### Safe Proceed Recommendation for Selective Extraction (Task 2.4.4 Execution)
1. **Recommended:** Proceed with **in-memory streaming selective extraction** directly over the verified `test.zip.001.zip..007.zip` chain, writing **only the `16,249` manifest JPEGs** (`16.1459 GiB`) under `data/external/eyeq/test_images/`, verifying exact `CRC-32`, exact uncompressed byte size, `PIL.Image.verify()`, and SHA-256 hashes while leaving all 7 `.zip` archives untouched until post-extraction verification succeeds (**`GO`**).
2. *(Alternative if you explicitly prefer `7z.exe` disk unwrapping of `test.zip.001..007` first):* Pause extraction until **`>= 25 GiB`** additional free space is cleared on `E:\` (raising free space to `>= 74 GiB`), then unwrap with `7z x` and selectively extract `@eyeq_list.txt`.
