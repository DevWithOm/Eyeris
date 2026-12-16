import unittest

from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinical_schema import (
    ClinicalEdge,
    ClinicalNodeType,
    ClinicalRelationType,
)
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestClinicalEvidenceGraph(unittest.TestCase):
    def test_complete_clinical_graph_contains_all_entity_and_stage_nodes(self):
        builder = ClinicalEvidenceGraphBuilder()
        graph = builder.build(
            _sample_pipeline_output(has_segmentation=True, has_gradcam=True),
            patient_id="PT-1001",
            eye_laterality="OD",
            image_path="storage/cases/EYE-TEST-001/fundus_input.jpg",
        )
        node_types = {n.node_type for n in graph.nodes}
        expected_present = {
            ClinicalNodeType.PATIENT,
            ClinicalNodeType.EYE,
            ClinicalNodeType.EXAMINATION,
            ClinicalNodeType.MEDICAL_IMAGE,
            ClinicalNodeType.CLINICAL_FINDING,
            ClinicalNodeType.DISEASE,
            ClinicalNodeType.PREDICTION,
            ClinicalNodeType.EVIDENCE_REQUIREMENT,
            ClinicalNodeType.PROCESSING_STAGE,
        }
        self.assertTrue(expected_present.issubset(node_types))
        for node in graph.nodes:
            self.assertIsNotNone(node.provenance)
            self.assertEqual(node.provenance.case_id, "EYE-TEST-001")

    def test_missing_evidence_nodes_created_when_stages_absent(self):
        builder = ClinicalEvidenceGraphBuilder()
        graph = builder.build(
            _sample_pipeline_output(has_segmentation=False, has_gradcam=False),
            patient_id="PT-1002",
        )
        missing_nodes = [n for n in graph.nodes if n.node_type == ClinicalNodeType.MISSING_EVIDENCE]
        self.assertEqual(len(missing_nodes), 2)

    def test_relation_direction_and_compatibility_validation(self):
        builder = ClinicalEvidenceGraphBuilder()
        graph = builder.build(_sample_pipeline_output())
        # Invalid direction: EYE -> PATIENT with HAS_EYE must fail validation
        graph.edges.append(
            ClinicalEdge(
                source="eye:PT-EYE-TEST-001:OS",
                target="patient:PT-EYE-TEST-001",
                relation=ClinicalRelationType.HAS_EYE,
            )
        )
        with self.assertRaises(ValueError):
            graph.validate()


if __name__ == "__main__":
    unittest.main()
