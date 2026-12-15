# Part B — Evidence Graph, GNN & Safe Reasoning Integration

## 1. Overall Architecture & Module Responsibilities
- **Clinical Graph:** `clinical_schema.py`, `clinical_graph_builder.py` (extends the 5-stage `graph_builder.py` with `PATIENT`, `EYE`, `EXAMINATION`, `MEDICAL_IMAGE`, `CLINICAL_FINDING`, `DISEASE`, `PREDICTION`, `EVIDENCE_REQUIREMENT`, `MISSING_EVIDENCE`, and `ProvenanceRecord`).
- **Reasoning Models:** `rule_baseline.py` (`RuleBasedGraphReasoner`), `graphsage_model.py` (`ClinicalGraphSAGE`), `rgcn_model.py` (`ClinicalRGCN`), `hgt_model.py` (`ClinicalHGT`).
- **Evaluation:** `evaluator.py` (`ModelEvaluator` with patient-level splitting and probabilistic/classification metrics).
- **Completeness & Safe Abstention:** `evidence_requirements.py`, `completeness.py`, `abstention.py`, `completeness_pipeline.py`.
- **Next-Best-Examination & Feedback:** `next_best_exam.py`, `clinician_feedback.py`, `nbe_pipeline.py`.

## 2. Unified Data Flow
1. `ClinicalEvidenceGraphBuilder.build(pipeline_output)` → validated `ClinicalEvidenceGraph` with provenance.
2. `RuleBasedGraphReasoner` and/or GNN models (`ClinicalGraphSAGE`, `ClinicalRGCN`, `ClinicalHGT`) produce predictions/uncertainty.
3. `EvidenceCompletenessPipeline.run(graph, ...)` produces `EvidenceAssessment`s, `AdequacySummary`, and `AbstentionDecision`.
4. `NextBestExamPipeline.run(graph, ...)` produces constrained, ranked `NextBestExamRecommendation`s without overriding `SafeAbstentionEngine`.
5. `ClinicianFeedbackStore.record_feedback(...)` logs clinician decisions without marking exams completed or gaps resolved.

## 3. Evaluation Metrics & Patient-Level Splitting
- `ModelEvaluator.split_by_patient()` requires at least two distinct patients (`ValueError` otherwise) and guarantees zero patient overlap between train and test splits.
- Metrics: `accuracy`, `macro_f1`, `weighted_f1`, `referral_accuracy`, plus binary referral `referral_auroc`, `referral_auprc`, `referral_brier_score`, and `referral_ece` (10-bin uniform-width ECE over `[0.0, 1.0]`). Undefined metrics (e.g., single-class test sets or missing probabilities) return `None` with explicit `metric_notes`.

## 4. Limitations & Validation Requirements
- **Synthetic testing only:** All current tests use synthetic fixtures and randomly initialized or smoke-tested GNNs.
- **Required before clinical use:** Training on a real, patient-split retinal dataset; external multi-center validation; and expert ophthalmology validation of requirement profiles, thresholds, and NBE action catalogs.
