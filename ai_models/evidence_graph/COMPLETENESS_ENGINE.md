# Evidence Completeness Engine & Safe Abstention

## 1. Requirement Profile Structure
Defined in `ai_models/evidence_graph/evidence_requirements.py` via `EvidenceRequirement` and `EvidenceRequirementProfile`:
- `requirement_id`: Unique identifier (e.g., `req:gradable_fundus`).
- `disease_context`: Clinical context (e.g., `diabetic_retinopathy_screening`).
- `required_evidence_type`: Node/evidence type (`medical_image`, `prediction`, `clinical_finding`, `explainability`).
- `mandatory`: Boolean indicating whether missing/failing evidence blocks proceeding.
- `min_quality`: Optional minimum quality/confidence threshold in `[0.0, 1.0]`.
- `substitutable_by`: Optional list of substitute evidence node IDs.
- `abstain_if_missing`: Whether absence should trigger abstention.

> **Note:** `get_default_dr_profile()` is an unvalidated example profile for software testing only.

## 2. Evidence Status Definitions
Implemented in `ai_models/evidence_graph/completeness.py` (`EvidenceStatus`):
- `PRESENT`: Evidence exists, is available, and meets quality thresholds.
- `MISSING`: Required evidence is absent from the graph.
- `NOT_PERFORMED`: The underlying examination was never performed.
- `UNAVAILABLE`: Evidence was expected but could not be accessed.
- `INCONCLUSIVE`: Evidence exists but cannot support a reliable conclusion.
- `LOW_QUALITY`: Evidence exists but fails its configured `min_quality` or gradability check.
- `CONFLICTING`: Two or more evidence sources disagree (both sources are preserved).
- `UNKNOWN`: Evidence status cannot be established.

## 3. Adequacy Scoring
`AdequacySummary` reports:
- Counts of total, satisfied, missing, unavailable, inconclusive, conflicting, low-quality, not-performed, and unknown requirements.
- `mandatory_completion_rate` and `all_mandatory_satisfied` (never hidden by the overall score).
- `overall_adequacy_score`: configurable weighted combination (`mandatory_weight * mandatory_rate + optional_weight * optional_rate`). This is a software completeness metric, not a medical certainty measure.

## 4. Abstention & Escalation Rules
Implemented in `ai_models/evidence_graph/abstention.py` (`SafeAbstentionEngine`):
1. **Conflicting evidence** → `ESCALATE` to clinician review.
2. **Low-quality or unavailable mandatory evidence** → `ABSTAIN`.
3. **Missing or not-performed mandatory evidence** → `REQUEST_EVIDENCE`.
4. **High model uncertainty (`> max_uncertainty_threshold`) or low confidence (`< min_confidence_threshold`)** → `ESCALATE`.
5. **All mandatory requirements and reliability thresholds met** → `PROCEED` (with clinician-review disclaimer).

GNN predictions alone can never override missing or failed mandatory evidence requirements.

## 5. Input / Output Example
```python
from ai_models.evidence_graph.completeness_pipeline import EvidenceCompletenessPipeline

pipeline = EvidenceCompletenessPipeline()
result = pipeline.run(graph, model_prediction={"confidence": 0.90}, uncertainty=0.10)
print(result.to_dict()["abstention_decision"]["action"])  # "proceed"
```

## 6. Limitations & Clinical Validation Requirements
- Requirement profiles, quality thresholds, and uncertainty cutoffs are engineering defaults for software testing.
- Expert ophthalmology validation, prospective clinical calibration, and regulatory review are required before any clinical deployment.
