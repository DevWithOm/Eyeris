import math
import unittest

from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.evaluator import ModelEvaluator
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestEvaluatorImprovements(unittest.TestCase):
    def setUp(self):
        self.builder = ClinicalEvidenceGraphBuilder()
        self.evaluator = ModelEvaluator()

    def _make_graphs(self, pids: list[str], grades: list[int]):
        graphs = []
        for i, (pid, g) in enumerate(zip(pids, grades)):
            out = _sample_pipeline_output(predicted_grade=g, lesions_detected=(g >= 2))
            out["case_id"] = f"EYE-EV-{i}"
            graphs.append(self.builder.build(out, patient_id=pid))
        return graphs

    def test_split_zero_and_one_patient_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.evaluator.split_by_patient([], [], [])

        g1 = self._make_graphs(["PT-1", "PT-1"], [0, 2])
        with self.assertRaises(ValueError):
            self.evaluator.split_by_patient(g1, [0, 2], ["PT-1", "PT-1"])

    def test_split_two_and_multiple_patients_no_overlap(self):
        # Two patients
        g2 = self._make_graphs(["PT-A", "PT-B"], [0, 2])
        (tr_g, tr_y), (te_g, te_y) = self.evaluator.split_by_patient(g2, [0, 2], ["PT-A", "PT-B"])
        self.assertEqual(len(tr_g), 1)
        self.assertEqual(len(te_g), 1)

        # Multiple patients with multiple records per patient
        pids = ["PT-1", "PT-1", "PT-2", "PT-2", "PT-3", "PT-4"]
        grades = [0, 0, 2, 2, 0, 2]
        gm = self._make_graphs(pids, grades)
        (tr_g, _), (te_g, _) = self.evaluator.split_by_patient(gm, grades, pids, train_ratio=0.5, seed=42)
        tr_pids = {g.get_node(f"patient:{pid}") is not None for pid in pids for g in tr_g if g.get_node(f"patient:{pid}")}
        # Extract patient IDs directly from patient nodes
        tr_patient_ids = {
            n.attributes["patient_id"] for g in tr_g for n in g.nodes if n.node_type.value == "patient"
        }
        te_patient_ids = {
            n.attributes["patient_id"] for g in te_g for n in g.nodes if n.node_type.value == "patient"
        }
        self.assertTrue(tr_patient_ids.isdisjoint(te_patient_ids))
        self.assertEqual(len(tr_g) + len(te_g), 6)

    def test_probabilistic_metrics_and_edge_cases(self):
        # Valid binary + multiclass
        m = self.evaluator.compute_metrics(
            "TestModel",
            y_true=[0, 0, 2, 3],
            y_pred=[0, 0, 2, 2],
            ref_pred=[False, False, True, True],
            ref_probs=[0.1, 0.2, 0.8, 0.9],
        )
        self.assertIsNotNone(m.referral_auroc)
        self.assertIsNotNone(m.referral_auprc)
        self.assertIsNotNone(m.referral_brier_score)
        self.assertIsNotNone(m.referral_ece)

        # Single-class test set -> AUROC/AUPRC undefined (None with note)
        m_single = self.evaluator.compute_metrics(
            "TestModel",
            y_true=[0, 0],
            y_pred=[0, 0],
            ref_pred=[False, False],
            ref_probs=[0.1, 0.2],
        )
        self.assertIsNone(m_single.referral_auroc)
        self.assertIsNone(m_single.referral_auprc)
        self.assertIn("referral_auroc", m_single.metric_notes)

        # Invalid / non-finite probabilities
        m_nan = self.evaluator.compute_metrics(
            "TestModel",
            y_true=[0, 2],
            y_pred=[0, 2],
            ref_pred=[False, True],
            ref_probs=[0.1, math.nan],
        )
        self.assertIsNone(m_nan.referral_auroc)
        self.assertIsNone(m_nan.referral_brier_score)
        self.assertIn("probabilistic_metrics", m_nan.metric_notes)

        # Empty input
        with self.assertRaises(ValueError):
            self.evaluator.compute_metrics("TestModel", [], [], [])


if __name__ == "__main__":
    unittest.main()
