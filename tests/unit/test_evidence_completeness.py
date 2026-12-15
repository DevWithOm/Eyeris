import unittest

from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinical_schema import (
    ClinicalEvidenceGraph,
    ClinicalNode,
    ClinicalNodeType,
    ProvenanceRecord,
)
from ai_models.evidence_graph.completeness import (
    EvidenceCompletenessEngine,
    EvidenceStatus,
)
from ai_models.evidence_graph.evidence_requirements import (
    EvidenceRequirement,
    EvidenceRequirementProfile,
    get_default_dr_profile,
)
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestEvidenceCompleteness(unittest.TestCase):
    def setUp(self):
        self.builder = ClinicalEvidenceGraphBuilder()
        self.engine = EvidenceCompletenessEngine()
        self.profile = get_default_dr_profile()

    def test_complete_evidence_graph(self):
        graph = self.builder.build(
            _sample_pipeline_output(is_gradable=True, predicted_grade=2, lesions_detected=True, has_segmentation=True, has_gradcam=True)
        )
        assessments, summary = self.engine.assess(graph, self.profile)
        self.assertEqual(summary.total_requirements, 4)
        self.assertEqual(summary.satisfied_requirements, 4)
        self.assertTrue(summary.all_mandatory_satisfied)
        self.assertEqual(summary.overall_adequacy_score, 1.0)
        self.assertTrue(all(a.status == EvidenceStatus.PRESENT for a in assessments))

    def test_missing_mandatory_and_optional_evidence(self):
        graph = self.builder.build(
            _sample_pipeline_output(has_segmentation=False, has_gradcam=False)
        )
        # Remove prediction node to simulate missing mandatory prediction
        # and mark gradcam unavailable so it cannot substitute for segmentation
        graph.nodes = [n for n in graph.nodes if n.node_type != ClinicalNodeType.PREDICTION]
        cam = graph.get_node("gradcam_explainability")
        if cam is not None:
            cam.available = False
        assessments, summary = self.engine.assess(graph, self.profile)
        status_map = {a.requirement_id: a.status for a in assessments}
        self.assertEqual(status_map["req:dr_classification"], EvidenceStatus.MISSING)
        self.assertEqual(status_map["req:lesion_segmentation"], EvidenceStatus.MISSING)
        self.assertFalse(summary.all_mandatory_satisfied)
        self.assertGreaterEqual(summary.missing_requirements, 2)

    def test_examination_not_performed(self):
        graph = ClinicalEvidenceGraph(
            case_id="EYE-NP-1",
            nodes=[
                ClinicalNode(
                    node_id="exam:EYE-NP-1",
                    node_type=ClinicalNodeType.EXAMINATION,
                    label="Exam",
                    features=[0.0] * 12,
                    provenance=ProvenanceRecord("intake", "intake", "EYE-NP-1"),
                    attributes={"status": "not_performed"},
                )
            ],
            edges=[],
        )
        assessments, summary = self.engine.assess(graph, self.profile)
        self.assertTrue(all(a.status == EvidenceStatus.NOT_PERFORMED for a in assessments))
        self.assertEqual(summary.not_performed_requirements, 4)

    def test_unavailable_inconclusive_unknown_and_low_quality(self):
        graph = self.builder.build(_sample_pipeline_output(is_gradable=False))
        # Mark prediction as inconclusive
        pred = next(n for n in graph.nodes if n.node_type == ClinicalNodeType.PREDICTION)
        pred.attributes["status"] = EvidenceStatus.INCONCLUSIVE.value

        # Mark segmentation node as unavailable
        seg = graph.get_node("lesion_segmenter")
        seg.available = False

        # Mark gradcam as unknown
        cam = graph.get_node("gradcam_explainability")
        cam.attributes["status"] = EvidenceStatus.UNKNOWN.value

        assessments, summary = self.engine.assess(graph, self.profile)
        status_map = {a.requirement_id: a.status for a in assessments}
        self.assertEqual(status_map["req:gradable_fundus"], EvidenceStatus.LOW_QUALITY)
        self.assertEqual(status_map["req:dr_classification"], EvidenceStatus.INCONCLUSIVE)
        self.assertEqual(status_map["req:gradcam_explanation"], EvidenceStatus.UNKNOWN)
        self.assertEqual(summary.low_quality_requirements, 1)
        self.assertEqual(summary.inconclusive_requirements, 1)
        self.assertEqual(summary.unknown_requirements, 1)

    def test_conflicting_findings_preserved(self):
        # Referable DR predicted (grade 2) while segmentation ran and found 0 lesions
        graph = self.builder.build(
            _sample_pipeline_output(predicted_grade=2, lesions_detected=False, has_segmentation=True)
        )
        assessments, summary = self.engine.assess(graph, self.profile)
        pred_assessment = next(a for a in assessments if a.requirement_id == "req:dr_classification")
        self.assertEqual(pred_assessment.status, EvidenceStatus.CONFLICTING)
        self.assertFalse(pred_assessment.satisfied)
        self.assertEqual(summary.conflicting_requirements, 1)
        self.assertGreater(len(pred_assessment.provenance), 0)

    def test_empty_graph_and_invalid_profile(self):
        empty_graph = ClinicalEvidenceGraph(case_id="EYE-EMPTY", nodes=[], edges=[])
        assessments, summary = self.engine.assess(empty_graph, self.profile)
        self.assertEqual(summary.missing_requirements, 4)
        self.assertEqual(summary.overall_adequacy_score, 0.0)

        invalid_profile = EvidenceRequirementProfile(profile_id="", disease_context="dr", requirements=[])
        with self.assertRaises(ValueError):
            self.engine.assess(empty_graph, invalid_profile)

        bad_req_profile = EvidenceRequirementProfile(
            profile_id="bad",
            disease_context="dr",
            requirements=[
                EvidenceRequirement("r1", "dr", "prediction", "desc", min_quality=1.5)
            ],
        )
        with self.assertRaises(ValueError):
            self.engine.assess(empty_graph, bad_req_profile)

    def test_deterministic_results_and_provenance_preservation(self):
        graph = self.builder.build(_sample_pipeline_output())
        a1, s1 = self.engine.assess(graph, self.profile)
        a2, s2 = self.engine.assess(graph, self.profile)
        self.assertEqual([x.to_dict() for x in a1], [x.to_dict() for x in a2])
        self.assertEqual(s1.to_dict(), s2.to_dict())
        for item in a1:
            self.assertGreater(len(item.provenance), 0)


if __name__ == "__main__":
    unittest.main()
