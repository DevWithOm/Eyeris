# Next-Best-Examination (NBE) Engine & Clinician Feedback

## 1. Architecture
- `ai_models/evidence_graph/next_best_exam.py`: `NextBestExaminationEngine`, `ExaminationConstraintConfig`, `ExamActionSpec`, `NextBestExamRecommendation`.
- `ai_models/evidence_graph/clinician_feedback.py`: `ClinicianDecisionType` (`APPROVED`, `REJECTED`, `MODIFIED`, `DEFERRED`), `ClinicianFeedbackRecord`, `ClinicianFeedbackStore`.
- `ai_models/evidence_graph/nbe_pipeline.py`: `NextBestExamPipeline`, `NBEPipelineResult`.

## 2. Evidence-Gap Mapping & Ranking
`NextBestExaminationEngine` maps unsatisfied `EvidenceAssessment` items (missing, low-quality, inconclusive, conflicting) and elevated model uncertainty (`> 0.35`) to candidate actions in `ExamActionSpec`.
Ranking is deterministic and transparent (`rank_score`), prioritizing:
1. Mandatory requirement resolution (`+50.0`)
2. Conflict or elevated uncertainty resolution (`+30.0`)
3. Low-quality (`+25.0`) and inconclusive (`+20.0`) evidence
4. Number of matched gaps (`+10.0` each) minus cost penalty (`0.5 * cost_units`)

> **Important:** `rank_score` is a software priority score, NOT a medical probability.

## 3. Supported Constraints
`ExaminationConstraintConfig` enforces:
- `already_performed`
- `unavailable_exams`
- `unavailable_equipment`
- `declined_exams`
- `satisfied_prerequisites`
- `max_cost_units`
- `max_recommendations` and duplicate action prevention

## 4. Clinician Feedback
`ClinicianFeedbackStore` records `APPROVED`, `REJECTED`, `MODIFIED`, and `DEFERRED` decisions with provenance and preserves `original_recommendation`.
- `APPROVED` does **not** mark an examination as performed.
- `REJECTED` does **not** mark a missing requirement as satisfied.
- `NextBestExamPipeline` never overrides `SafeAbstentionEngine`.

## 5. Safety Limitations & Clinical Validation
Default examination catalogs and ranking weights are unvalidated engineering examples for software testing only and require expert clinical validation before any clinical use.
