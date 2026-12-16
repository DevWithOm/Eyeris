import unittest

from ai_models.evidence_graph.abstention import AbstentionAction
from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinical_schema import ClinicalEvidenceGraph, ClinicalNodeType
from ai_models.evidence_graph.completeness import EvidenceStatus
from ai_models.evidence_graph.nbe_pipeline import NextBestExamPipeline
from ai_models.evidence_graph.next_best_exam import ExaminationConstraintConfig
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestNextBestExam(unittest.TestCase):
    def setUp(self):
        self.builder = ClinicalEvidenceGraphBuilder()
        self.pipeline = NextBestExamPipeline()

    def test_missing_mandatory_evidence_and_ranking(self):
        graph = self.builder.build(_sample_pipeline_output(has_segmentation=False))
        graph.nodes = [n for n in graph.nodes if n.node_type != ClinicalNodeType.PREDICTION]
        res = self.pipeline.run(
            graph,
            constraints=ExaminationConstraintConfig(satisfied_prerequisites={"gradable_fundus"}),
        )
        self.assertEqual(res.abstention_decision.action, AbstentionAction.REQUEST_EVIDENCE)
        self.assertGreaterEqual(len(res.recommendations), 1)
        # Mandatory requirement resolution should rank first
        self.assertTrue(res.recommendations[0].resolves_mandatory_requirement)
        self.assertIn("req:dr_classification", res.recommendations[0].relevant_requirement_ids)

    def test_inconclusive_and_conflicting_evidence(self):
        graph = self.builder.build(
            _sample_pipeline_output(predicted_grade=2, lesions_detected=False, has_segmentation=True)
        )
        res = self.pipeline.run(
            graph,
            uncertainty=0.20,
            constraints=ExaminationConstraintConfig(satisfied_prerequisites={"gradable_fundus"}),
        )
        self.assertEqual(res.abstention_decision.action, AbstentionAction.ESCALATE)
        self.assertTrue(any("conflicting" in g for g in res.unresolved_evidence_gaps))

        # Inconclusive evidence
        graph2 = self.builder.build(_sample_pipeline_output())
        pred = next(n for n in graph2.nodes if n.node_type == ClinicalNodeType.PREDICTION)
        pred.attributes["status"] = EvidenceStatus.INCONCLUSIVE.value
        res2 = self.pipeline.run(
            graph2,
            constraints=ExaminationConstraintConfig(satisfied_prerequisites={"gradable_fundus"}),
        )
        self.assertGreater(len(res2.recommendations), 0)

    def test_poor_image_quality_recommends_recapture_and_keeps_abstention(self):
        graph = self.builder.build(_sample_pipeline_output(is_gradable=False))
        res = self.pipeline.run(graph)
        self.assertEqual(res.abstention_decision.action, AbstentionAction.ABSTAIN)
        self.assertEqual(res.recommendations[0].exam_name, "Repeat Retinal Fundus Photography")

    def test_constraints_block_performed_unavailable_equipment_declined_prereqs_cost(self):
        graph = self.builder.build(
            _sample_pipeline_output(is_gradable=False, has_segmentation=False, has_gradcam=False)
        )
        cam = graph.get_node("gradcam_explainability")
        if cam is not None:
            cam.available = False
        cfg = ExaminationConstraintConfig(
            already_performed={"exam_run_dr_classifier"},
            unavailable_exams={"exam_lesion_segmentation"},
            unavailable_equipment={"fundus_camera"},
            declined_exams={"exam_dilated_ophthalmology_consult"},
            satisfied_prerequisites=set(),  # gradcam prereq unsatisfied
            max_cost_units=0.1,
        )
        res = self.pipeline.run(graph, uncertainty=0.50, constraints=cfg)
        self.assertEqual(len(res.recommendations), 0)
        self.assertGreaterEqual(len(res.constraints_encountered), 3)

    def test_max_recommendations_limit_and_duplicate_prevention(self):
        graph = self.builder.build(_sample_pipeline_output(is_gradable=False, has_segmentation=False, has_gradcam=False))
        cfg = ExaminationConstraintConfig(
            satisfied_prerequisites={"gradable_fundus"},
            max_recommendations=2,
        )
        res = self.pipeline.run(graph, uncertainty=0.50, constraints=cfg)
        self.assertLessEqual(len(res.recommendations), 2)
        rec_ids = [r.recommendation_id for r in res.recommendations]
        self.assertEqual(len(rec_ids), len(set(rec_ids)))

    def test_empty_graph_and_incomplete_inputs(self):
        empty_graph = ClinicalEvidenceGraph(case_id="EYE-EMPTY-NBE", nodes=[], edges=[])
        res = self.pipeline.run(empty_graph)
        self.assertFalse(res.abstention_decision.can_proceed)
        self.assertGreater(len(res.unresolved_evidence_gaps), 0)


if __name__ == "__main__":
    unittest.main()
