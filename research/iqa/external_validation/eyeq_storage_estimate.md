# EyeQ External Validation — Storage & Disk Space Estimate

**Measured Local Disk Capacity:**
* **`E:\` (Active Workspace Drive):** **`98.82 GB` free** (`101.18 GB` used)
* **`C:\` (OS Drive):** `50.82 GB` free (`224.60 GB` used)

> **Methodology Note:** Kaggle archive byte sizes (`train.zip`, `test.zip`) reflect documented values from *Diabetic Retinopathy Detection* references because Kaggle competition files are gated behind terms acceptance. Because `.jpeg` images are already entropy-compressed, ZIP inflation/deflation overhead is typically minimal (`~1%–5%`), and **selective extraction of only EyeQ-listed filenames** changes storage needs drastically compared to bulk extraction.

---

## 1. Documented Kaggle EyePACS Archive Sizes

| Archive | Images | Documented Compressed Size | Estimated Full Extracted Size (1.02–1.05× JPEG overhead) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **`train.zip` (`.001–.005`)** | 35,126 | ~35 GB | ~36–37 GB | Covers Kaggle training subjects (`trainLabels.csv`) |
| **`test.zip` (`.001–.007`)** | 53,576 | ~50–53 GB | ~52–56 GB | Covers Kaggle test subjects (`sampleSubmission.csv`) |
| **Combined `train + test`** | 88,702 | **~85–88 GB** | **~88–93 GB** | Full raw Kaggle repository |
| **EyeQ Test Subset Only (`Label_EyeQ_test.csv`, selective)** | **16,249** | *(Still inside `.zip` parts)* | **~16–18 GB** *(estimated proportionally `16,249 / 53,576 × 53 GB`, unverified until extracted)* | **Zero need to keep non-EyeQ Kaggle frames on disk** |

*(Optional `EyeQ_process_main.py` 800×800 PNG outputs would add ~`15–20 GB`, **not required** because EYERIS checkpoints require uncropped raw frames `crop_borders=False`.)*

---

## 2. Peak Free-Space Calculations (With Temp Space & Safety Margin)

Assume standard Windows NTFS + 7-Zip multi-part `.00x` reassembly/extraction buffers and a **15%–20% OS/filesystem safety margin (~15–20 GB)** so `E:\` never fills to 0% during extraction:

### Scenario A — Full Bulk Download & Extraction (`train.zip + test.zip`, Both Extracted)
* Downloaded archives (`train.zip.* + test.zip.*`): `~88 GB`
* Uncompressed JPEGs (`88,702` files): `~93 GB`
* Multi-part reassembly/staging temp overhead (if `copy /b` or temp extraction used instead of direct `7z x *.zip.001`): `+0–35 GB`
* 20% safety margin: `~18 GB`
* **Total Required Free Space:** **~199–234 GB** (simultaneous)
* **Vs `98.82 GB` Free on `E:\`:** **FAIL — Exceeds capacity by >100 GB.**

### Scenario B — Evaluation Archive Only (`test.zip.*`, Bulk Extraction of 53,576 JPEGs)
*(Applies if metadata check confirms all `16,249` `Label_EyeQ_test.csv` filenames live in `test.zip`.)*
* Downloaded archives (`test.zip.001..007`): `~53 GB`
* Uncompressed all `53,576` JPEGs while `.zip.*` parts still exist: `~55 GB`
* **Peak Simultaneous Payload:** `~108 GB` (plus ~15 GB safety margin = **~123 GB**).
* **Vs `98.82 GB` Free on `E:\`:** **BORDERLINE / UNSAFE for bulk extraction** unless `.zip` archives reside on an external/other drive OR `>= 25–35 GB` is freed first.

### Scenario C — Evaluation Archive (`test.zip.*` Only) + **Selective Extraction of Only 16,249 Listed EyeQ-Test JPEGs** *(Recommended Workspace Strategy if Test-Only Confirmed)*
* Downloaded `test.zip.001..007`: `~53 GB`
* Selective extraction of ONLY the `16,249` EyeQ-test filenames (e.g., via `7z x test.zip.001 @eyeq_test_files.txt`): `~16–18 GB`
* **Peak Simultaneous Usage (Archive + Selective Subset):** `~53 + 18 = 71 GB` (leaving **`~27.8 GB` buffer** on `E:\`'s `98.82 GB`, comfortably safe!).
* Post-verification cleanup (removing `test.zip.*` parts after SHA-256 verification, if policy permits): **final steady-state footprint ~`16–18 GB`**!

### Scenario D — Worst-Case Mixed `Label_EyeQ_test.csv` Across Both `train.zip` and `test.zip` (Sequential Processing)
*(Applies if `Label_EyeQ_test.csv` turns out to draw partially from `train.zip` AND partially from `test.zip`.)*
1. Download `train.zip.*` (`~35 GB`) → selectively extract only matched `Label_EyeQ_test.csv` JPEGs (`<18 GB`) → delete `train.zip.*` (`~35 GB` freed) → footprint `<= 18 GB` (`>= 80 GB` free).
2. Download `test.zip.*` (`~53 GB`) → selectively extract remaining `Label_EyeQ_test.csv` JPEGs → peak usage `~53 + 18 = 71 GB` (`~27.8 GB` buffer remaining) → delete `test.zip.*` → **final footprint ~`16–18 GB`**.
*(Requires checking `Label_EyeQ_test.csv` against Kaggle metadata FIRST so exact part files and matching subsets are known before any download.)*

---

## 3. Summary Decision vs Current `E:\` (`98.82 GB` Free)

| Strategy | Peak Space Needed (incl. Safety Margin) | Fits on Current `E:\` (`98.82 GB`)? |
| :--- | :---: | :---: |
| Full Kaggle `train + test` bulk download + extract | ~200–234 GB | **No** |
| Bulk `test.zip` download + bulk extract (all 53,576) | ~123 GB | **No** (short by ~25 GB) |
| **`test.zip` (or sequential `train`→`test`) + selective EyeQ-test extraction** | **~85 GB peak (~71 GB data + margin)** | **Yes** (`~27.8 GB` headroom; `~18 GB` steady-state) |
