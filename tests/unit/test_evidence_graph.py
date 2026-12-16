import unittest

import torch

from ai_models.evidence_graph import (
    AdaptiveExaminationEngine,
    EvidenceGNN,
    EvidenceGraphBuilder,
    EvidenceReasoningPipeline,
    ExamActionType,
)


def _sample_pipeline_output(
    is_gradable: bool = True,
    predicted_grade: int = 2,
    lesions_detected: bool = True,
    uncertainty_score: float = 0.12,
    has_segmentation: bool = True,
    has_gradcam: bool = True,
) -> dict:
    probs = [0.05, 0.10, 0.70, 0.10, 0.05] if predicted_grade == 2 else [0.85, 0.08, 0.04, 0.02, 0.01]
    return {
        "case_id": "EYE-TEST-001",
        "status": "completed" if is_gradable else "rejected_quality",
        "quality": {
            "is_gradable": is_gradable,
            "overall_quality_score": 0.91 if is_gradable else 0.35,
            "metrics": {
                "sharpness_score": 0.90,
                "illumination_score": 0.88,
                "contrast_score": 0.89,
                "field_definition_score": 0.95,
            },
            "rejection_reasons": [] if is_gradable else ["blur"],
        },
        "classification": {
            "predicted_grade": predicted_grade,
            "grade_name": "Moderate" if predicted_grade == 2 else "No DR",
            "probabilities": probs,
            "raw_probabilities": {str(i): p for i, p in enumerate(probs)},
            "referable_dr": predicted_grade >= 2,
        },
        "segmentation": (
            {
                "lesions_detected": lesions_detected,
                "lesion_areas": {
                    "hard_exudates_pixels": 620 if lesions_detected else 0,
                    "hemorrhages_pixels": 410 if lesions_detected else 0,
                    "microaneurysms_pixels": 95 if lesions_detected else 0,
                    "cotton_wool_spots_pixels": 0,
                },
            }
            if has_segmentation
            else None
        ),
        "explainability": {
            "calibrated_confidence": 0.88,
            "uncertainty_score": uncertainty_score,
            "is_uncertain": uncertainty_score > 0.35,
            "gradcam_heatmap_path": "storage/cases/EYE-TEST-001/gradcam_heatmap.png" if has_gradcam else None,
        },
        "clinical_decision": {
            "referral_recommended": predicted_grade >= 2,
            "urgency": "within_4_weeks" if predicted_grade >= 2 else "routine",
        },
    }


class TestEvidenceGraphPipeline(unittest.TestCase):
    def test_graph_builder_nodes_and_edges(self):
        builder = EvidenceGraphBuilder()
        graph = builder.build(_sample_pipeline_output())
        self.assertEqual(len(graph.nodes), 5)
        self.assertGreaterEqual(len(graph.edges), 6)
        self.assertEqual(graph.feature_dim, builder.FEATURE_DIM)
        self.assertAlmostEqual(graph.consistency_score, 1.0, places=4)
        for node in graph.nodes:
            self.assertEqual(len(node.features), builder.FEATURE_DIM)

    def test_gnn_forward_shapes_and_attributions(self):
        torch.manual_seed(0)
        builder = EvidenceGraphBuilder()
        graph = builder.build(_sample_pipeline_output())
        model = EvidenceGNN(in_features=builder.FEATURE_DIM, hidden_dim=32, num_classes=5)
        x, adj = EvidenceGNN.graph_to_tensors(graph)
        out = model(x, adj)

        self.assertEqual(tuple(out["grade_logits"].shape), (5,))
        self.assertTrue(0.0 <= float(out["referral_prob"].item()) <= 1.0)
        self.assertTrue(0.0 <= float(out["uncertainty"].item()) <= 1.0)
        self.assertAlmostEqual(float(out["node_weights"].sum().item()), 1.0, places=4)

    def test_adaptive_exam_requests_recapture_when_ungradable(self):
        builder = EvidenceGraphBuilder()
        engine = AdaptiveExaminationEngine()
        graph = builder.build(_sample_pipeline_output(is_gradable=False))
        actions = engine.recommend(graph=graph, predicted_grade=0, uncertainty=0.5)
        self.assertEqual(actions[0].action, ExamActionType.REQUEST_RECAPTURE)

    def test_adaptive_exam_requests_segmentation_when_missing_for_referable(self):
        builder = EvidenceGraphBuilder()
        engine = AdaptiveExaminationEngine()
        graph = builder.build(_sample_pipeline_output(predicted_grade=2, has_segmentation=False))
        actions = engine.recommend(graph=graph, predicted_grade=2, uncertainty=0.15)
        action_types = [a.action for a in actions]
        self.assertIn(ExamActionType.RUN_SEGMENTATION_REFINEMENT, action_types)

    def test_end_to_end_reasoning_pipeline_serialization(self):
        torch.manual_seed(42)
        pipeline = EvidenceReasoningPipeline()
        result = pipeline.reason(_sample_pipeline_output())
        payload = result.to_dict()
        self.assertEqual(payload["case_id"], "EYE-TEST-001")
        self.assertEqual(len(payload["grade_probabilities"]), 5)
        self.assertAlmostEqual(sum(payload["grade_probabilities"]), 1.0, places=3)
        self.assertGreaterEqual(len(payload["recommended_actions"]), 1)
        self.assertEqual(payload["graph_summary"]["num_nodes"], 5)


if __name__ == "__main__":
    unittest.main()
