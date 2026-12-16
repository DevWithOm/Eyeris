# External Retinal IQA Datasets — Access, Provenance & Licensing Notes

> **Status:** Feasibility audit only. No datasets were downloaded, extracted, or evaluated during Task 2.4. All URLs and licensing summaries reflect direct local verification (for DeepDRiD / MSHF) or documented repository/platform disclosures verified prior to acquisition.

---

## 1. EyeQ (Eye-Quality Assessment Dataset)

* **Metadata & Label Repository:** `https://github.com/hzfu/EyeQ` (Fu et al., *Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces*, MICCAI 2019).
* **Underlying Imagery Source:** EyePACS / Kaggle *Diabetic Retinopathy Detection* competition archives (~82–88 GB raw image download). EyeQ distributes **labels and preprocessing scripts only**, not the raw fundus photographs.
* **Licensing & Legal Constraints:**
  * `hzfu/EyeQ` repository metadata and Hugging Face mirror notices reference **CC BY-NC-SA 4.0** (`Attribution-NonCommercial-ShareAlike 4.0 International`) for EyeQ annotations and code.
  * Underlying EyePACS photographs are governed by the **Kaggle Diabetic Retinopathy Detection competition terms / EyePACS data agreement** (non-commercial research and educational use; prohibition against unauthorized clinical or commercial redistribution).
* **Access Procedure:**
  1. Clone/inspect `hzfu/EyeQ` (`data/Label_EyeQ_train.csv`, `data/Label_EyeQ_test.csv`) — open access, no credential gate.
  2. Obtain raw EyePACS imagery via Kaggle account + explicit acceptance of competition/data-use rules (or verified institutional EyePACS access).
* **Known Governance / Provenance Items to Verify Before Evaluation:**
  * `hzfu/EyeQ` README lists `Label_EyeQ_train.csv` = `12,543` images while class subtotals (`8,347 + 1,896 + 2,320`) sum to `12,563` (20-image discrepancy) — exact row counts must be checked directly on CSV ingestion.
  * Because this project uses zero-shot external validation (`Label_EyeQ_test.csv` or patient-deduplicated cohort), Kaggle/EyePACS terms permit read-only academic evaluation without redistributing weights derived from EyePACS.

---

## 2. mBRSET (Mobile Brazilian Retinal Dataset) & BRSET (Brazilian Multilabel Ophthalmological Dataset)

* **Official Host:** PhysioNet (`https://physionet.org/`), maintained by the BRSET / mBRSET clinical research group (São Paulo / Itabuna, Brazil; Phelcom / UNIFESP collaborations).
* **Licensing:** **PhysioNet Credentialed Health Data License** (restricted clinical human-subject data license).
* **Access Requirements (Mandatory Gate):**
  1. Registered PhysioNet account.
  2. Valid completion certificate for human-subjects research protection training (**CITI Program** *Data or Specimens Only Research* or approved equivalent).
  3. Signed **Data Use Agreement (DUA)** prohibiting re-identification, unauthorized sharing, or commercial redistribution, and requiring secure local/encrypted storage (`data/external/` gitignored, never uploaded to external web APIs or public repositories).
* **Operational Notes:**
  * Both datasets remain **not downloaded** as of Task 2.4. Acquisition latency depends on PhysioNet CITI verification and credential approval turnaround.

---

## 3. MSHF v2.0 (Multi-Source Heterogeneous Fundus Dataset)

* **Official Host & Identifiers:** Figshare (`https://figshare.com/articles/figure/MSHF_A_Multi-Source_Heterogeneous_Fundus_MSHF_Dataset_for_Image_Quality_Assessment/21507564`, DOI `10.6084/m9.figshare.21507564.v2`), companion paper in *Scientific Data* (Jin et al., 2023, DOI `10.1038/s41597-023-02188-x`).
* **Local Archive State:** Quarantined locally (not extracted/processed) at `data/external/mshf/MSHF_dataset_2.0.zip` (`1,136,891,149` bytes, MD5 `58203e6c2e064dafc800f5b83887487b`), audited via read-only zipfile inspection in [dataset_provenance.json](file:///e:/Minor%20project%20redesign/Eyeris/data/manifests/iqa/dataset_provenance.json) and [leakage_audit_report.json](file:///e:/Minor%20project%20redesign/Eyeris/data/manifests/iqa/leakage_audit_report.json).
* **Unresolved License & Governance Blockers (Verified):**
  1. **Missing Dataset License Inside Archive & API:** `internal_license_or_readme_files = []` inside `MSHF_dataset_2.0.zip`, and Figshare v2 structured API returns `license = null`. While the companion *Scientific Data* manuscript is `CC BY 4.0`, the raw multi-hospital/UWF image archive lacks an explicit embedded license file.
  2. **Missing Patient Identifiers:** Paper documents 904 patients across 1,302 images, but released spreadsheets and filenames omit `patient_id`.
  3. **Annotation Workbook Corruption:** Sheet `DR-ZJU` (187 rows) in `MSHF_quality_scores.xlsx` is corrupted with `0/0/0/0` (0/187 `Overall=1` vs. 146/187 in `Individual_scores.xlsx.xlsx`), alongside 38 additional `Overall` mismatches and 279 sub-dimension mismatches across other sheets.
* **Policy Status:** **ON HOLD / BLOCKED.** Image extraction and benchmarking must not resume unless licensing is explicitly clarified and annotation/patient-linkage anomalies are formally adjudicated.

---

## 4. DRIMDB (Diabetic Retinopathy Images Database)

* **Origin:** Sevik et al., 2014 (*Automated identification of retinal blood vessels and quality testing of retinal images*; Canon CF-60UVi, 216 images).
* **Distribution Channels:** No canonical institutional primary server verified; publicly accessible via mirrors such as Kaggle (*"DRIMDB (Diabetic Retinopathy Images Database)"*) and Academic Torrents / ResearchGate (`DRIMDB.rar`, ~16 MB).
* **Licensing Uncertainty:**
  * The Kaggle mirror lists **Community Data License Agreement – Permissive – Version 1.0 (CDLA-Permissive-1.0)**, but because Kaggle hosts a third-party re-upload rather than an official signed release from the original Turkish clinical authors, **original institutional redistribution rights remain unverified**.
  * Suitable strictly for private internal OOD/sanity research checks with citation; not recommended as a primary publishable external benchmark without canonical provenance confirmation.

---

## 5. Additional Investigated Public Datasets (OIA-DDR & AIROGS)

* **OIA-DDR (`https://github.com/nkicsl/DDR-dataset`):**
  * **License:** **CC BY-NC-SA 4.0** for data (`Attribution-NonCommercial-ShareAlike 4.0`); MIT for code.
  * **Access:** Multi-part Google Drive / Baidu Drive archives listed in the GitHub repository README. Must remain strictly non-commercial (`NC`) and isolated from production model weights if ShareAlike/NC constraints apply.
* **Rotterdam EyePACS AIROGS (`Zenodo` / `Grand Challenge`):**
  * **License:** **CC BY-NC-ND 4.0** (NoDerivatives). Requires manual Zenodo access request approval.
  * **Access Note:** Publicly downloadable training split lacks `ungradable` labels (`100% gradable`); the mixed-quality test set is held on the Grand Challenge evaluation server — **unusable for local binary IQA FAR/Specificity benchmarking**.

---

## 6. Storage & Data Privacy Governance (All External Datasets)

1. Any future external dataset downloads must reside strictly under gitignored `data/external/<dataset>/`.
2. Raw fundus images, patient metadata CSVs, and credentialed archives must **never** be committed to Git, pushed to GitHub, uploaded to third-party web endpoints, or baked into Docker images.
3. Frozen models (`best_model.pt`) and frozen validation thresholds from Task 2.3.4 must remain strictly read-only during any future external evaluation (no fine-tuning, calibration refitting, or threshold adjustment on external data).
