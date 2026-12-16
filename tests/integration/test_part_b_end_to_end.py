import unittest

import torch

from ai_models.evidence_graph.abstention import AbstentionAction
from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinician_feedback import (
    ClinicianDecisionType,
    ClinicianFeedbackStore,
)
from ai_models.evidence_graph.graphsage_model import ClinicalGraphSAGE
from ai_models.evidence_graph.hgt_model import ClinicalHGT
from ai_models.evidence_graph.nbe_pipeline import NextBestExamPipeline
from ai_models.evidence_graph.next_best_exam import ExaminationConstraintConfig
from ai_models.evidence_graph.rgcn_model import ClinicalRGCN
from ai_models.evidence_graph.rule_baseline import RuleBasedGraphReasoner
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestPartBEndToEndIntegration(unittest.TestCase):
    """
    Unified end-to-end software integration test for Part B.
    Uses synthetic fixtures and randomly initialized GNNs strictly for
    interface and execution verification (not clinical validation).
    """

    def test_complete_part_b_sequence(self):
        # 1. Construct & validate ClinicalEvidenceGraph with provenance
        builder = ClinicalEvidenceGraphBuilder()
        pipeline_output = _sample_pipeline_output(
            is_gradable=True,
            predicted_grade=2,
            lesions_detected=False,  # Deliberate conflict: Grade 2 without lesions
            has_segmentation=True,
            has_gradcam=True,
        )
        graph = builder.build(
            pipeline_output,
            patient_id="PT-E2E-001",
            eye_laterality="OS",
            image_path="storage/cases/EYE-TEST-001/fundus_input.jpg",
        )
        graph.validate()
        self.assertTrue(all(n.provenance.case_id == "EYE-TEST-001" for n in graph.nodes))

        # 2. Execute Rule-Based Baseline
        rule_out = RuleBasedGraphReasoner().reason(graph)
        self.assertEqual(rule_out.predicted_grade, 2)
        self.assertGreaterEqual(len(rule_out.conflicts), 1)

        # 3. Execute randomly initialized GNN models (interface/execution check only)
        torch.manual_seed(0)
        sage_out = ClinicalGraphSAGE(in_features=12, hidden_dim=16).predict(graph)
        rgcn_out = ClinicalRGCN(in_features=12, hidden_dim=16).predict(graph)
        hgt_out = ClinicalHGT(in_features=12, hidden_dim=16, num_heads=4).predict(graph)
        for out in (sage_out, rgcn_out, hgt_out):
            self.assertIn("predicted_grade", out)
            self.assertIn("referral_probability", out)

        # 4. Run Completeness + Abstention + NBE Pipeline
        feedback_store = ClinicianFeedbackStore()
        nbe_pipeline = NextBestExamPipeline(feedback_store=feedback_store)
        nbe_res = nbe_pipeline.run(
            graph=graph,
            model_prediction={"confidence": sage_out["referral_probability"]},
            uncertainty=0.20,
            constraints=ExaminationConstraintConfig(satisfied_prerequisites={"gradable_fundus"}),
        )

        # Conflicting evidence -> SafeAbstentionEngine must ESCALATE
        self.assertEqual(nbe_res.abstention_decision.action, AbstentionAction.ESCALATE)
        self.assertFalse(nbe_res.abstention_decision.can_proceed)
        self.assertGreater(len(nbe_res.recommendations), 0)

        # 5. Record Clinician Feedback and confirm it does not resolve gaps or bypass abstention
        rec = nbe_res.recommendations[0]
        fb = feedback_store.record_feedback(
            recommendation=rec,
            case_id=graph.case_id,
            decision=ClinicianDecisionType.APPROVED,
            reason="Approved additional clinical exam.",
            clinician_id="CLIN-E2E",
        )
        self.assertFalse(fb.provenance["exam_completed"])
        self.assertFalse(fb.provenance["requirement_satisfied"])

        nbe_after = nbe_pipeline.run(
            graph=graph,
            model_prediction={"confidence": sage_out["referral_probability"]},
            uncertainty=0.20,
            constraints=ExaminationConstraintConfig(satisfied_prerequisites={"gradable_fundus"}),
        )
        self.assertEqual(nbe_after.abstention_decision.action, AbstentionAction.ESCALATE)
        payload = nbe_after.to_dict()
        self.assertEqual(payload["clinician_feedback_status"]["total_feedback"], 1)
        self.assertGreater(len(payload["unresolved_evidence_gaps"]), 0)


if __name__ == "__main__":
    unittest.main()
