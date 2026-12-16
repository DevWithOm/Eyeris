import unittest

from ai_models.evidence_graph.abstention import AbstentionAction
from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinical_schema import ClinicalNodeType
from ai_models.evidence_graph.completeness_pipeline import EvidenceCompletenessPipeline
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestSafeAbstention(unittest.TestCase):
    def setUp(self):
        self.builder = ClinicalEvidenceGraphBuilder()
        self.pipeline = EvidenceCompletenessPipeline()

    def test_proceed_when_complete_and_confident(self):
        graph = self.builder.build(
            _sample_pipeline_output(is_gradable=True, predicted_grade=2, lesions_detected=True, has_segmentation=True, has_gradcam=True)
        )
        res = self.pipeline.run(
            graph,
            model_prediction={"predicted_grade": 2, "confidence": 0.90},
            uncertainty=0.10,
        )
        self.assertEqual(res.abstention_decision.action, AbstentionAction.PROCEED)
        self.assertTrue(res.abstention_decision.can_proceed)
        self.assertGreater(len(res.abstention_decision.reasons), 0)

    def test_high_gnn_confidence_cannot_override_missing_mandatory_evidence(self):
        graph = self.builder.build(_sample_pipeline_output())
        graph.nodes = [n for n in graph.nodes if n.node_type != ClinicalNodeType.PREDICTION]
        res = self.pipeline.run(
            graph,
            model_prediction={"predicted_grade": 2, "confidence": 0.99},
            uncertainty=0.01,
        )
        self.assertEqual(res.abstention_decision.action, AbstentionAction.REQUEST_EVIDENCE)
        self.assertFalse(res.abstention_decision.can_proceed)
        self.assertIn("req:dr_classification", res.abstention_decision.missing_evidence_ids)

    def test_low_gnn_confidence_or_high_uncertainty_escalates(self):
        graph = self.builder.build(_sample_pipeline_output())
        res_unc = self.pipeline.run(
            graph,
            model_prediction={"predicted_grade": 2, "confidence": 0.85},
            uncertainty=0.65,
        )
        self.assertEqual(res_unc.abstention_decision.action, AbstentionAction.ESCALATE)
        self.assertFalse(res_unc.abstention_decision.can_proceed)
        self.assertGreater(len(res_unc.abstention_decision.escalation_reasons), 0)

        res_low_conf = self.pipeline.run(
            graph,
            model_prediction={"predicted_grade": 2, "confidence": 0.40},
            uncertainty=0.15,
        )
        self.assertEqual(res_low_conf.abstention_decision.action, AbstentionAction.ESCALATE)

    def test_poor_quality_image_abstains(self):
        graph = self.builder.build(_sample_pipeline_output(is_gradable=False))
        res = self.pipeline.run(graph, model_prediction={"confidence": 0.95}, uncertainty=0.05)
        self.assertEqual(res.abstention_decision.action, AbstentionAction.ABSTAIN)
        self.assertFalse(res.abstention_decision.can_proceed)

    def test_conflicting_findings_escalate(self):
        graph = self.builder.build(
            _sample_pipeline_output(predicted_grade=2, lesions_detected=False, has_segmentation=True)
        )
        res = self.pipeline.run(graph, model_prediction={"confidence": 0.90}, uncertainty=0.10)
        self.assertEqual(res.abstention_decision.action, AbstentionAction.ESCALATE)
        self.assertGreater(len(res.abstention_decision.escalation_reasons), 0)


if __name__ == "__main__":
    unittest.main()
