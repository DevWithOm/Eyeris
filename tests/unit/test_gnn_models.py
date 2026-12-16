import tempfile
import unittest
from pathlib import Path

import torch

from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.evaluator import ModelEvaluator
from ai_models.evidence_graph.graphsage_model import ClinicalGraphSAGE
from ai_models.evidence_graph.hgt_model import ClinicalHGT
from ai_models.evidence_graph.rgcn_model import ClinicalRGCN
from ai_models.evidence_graph.rule_baseline import RuleBasedGraphReasoner
from tests.unit.test_evidence_graph import _sample_pipeline_output


def _build_synthetic_dataset():
    builder = ClinicalEvidenceGraphBuilder()
    samples = [
        ("PT-1", 0, False, True),
        ("PT-1", 0, False, True),
        ("PT-2", 2, True, True),
        ("PT-2", 2, True, True),
        ("PT-3", 0, False, True),
        ("PT-4", 2, True, False),
    ]
    graphs, labels, pids = [], [], []
    for idx, (pid, grade, lesions, has_seg) in enumerate(samples):
        out = _sample_pipeline_output(
            predicted_grade=grade,
            lesions_detected=lesions,
            has_segmentation=has_seg,
        )
        out["case_id"] = f"EYE-SYN-{idx}"
        graphs.append(builder.build(out, patient_id=pid))
        labels.append(grade)
        pids.append(pid)
    return graphs, labels, pids


class TestGNNModelsTask2(unittest.TestCase):
    def test_rule_based_baseline_detects_missing_and_conflicts(self):
        builder = ClinicalEvidenceGraphBuilder()
        # Referable DR without segmentation -> missing evidence + conflict
        graph = builder.build(
            _sample_pipeline_output(predicted_grade=2, has_segmentation=False, has_gradcam=False),
            patient_id="PT-RULE-1",
        )
        reasoner = RuleBasedGraphReasoner()
        out = reasoner.reason(graph)
        self.assertEqual(out.predicted_grade, 2)
        self.assertTrue(out.referable_dr)
        self.assertGreaterEqual(len(out.missing_evidence), 2)
        self.assertGreaterEqual(len(out.conflicts), 1)
        self.assertGreater(len(out.reasoning_steps), 0)

    def test_graphsage_forward_train_checkpoint_reproducibility(self):
        graphs, labels, _ = _build_synthetic_dataset()
        torch.manual_seed(123)
        model1 = ClinicalGraphSAGE(in_features=12, hidden_dim=16, num_classes=5, aggregator="mean")
        losses = model1.fit(graphs[:4], labels[:4], epochs=2, lr=1e-3, seed=123)
        self.assertEqual(len(losses), 2)
        pred1 = model1.predict(graphs[0])

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "sage.pt"
            model1.save_checkpoint(ckpt_path)
            loaded = ClinicalGraphSAGE.load_checkpoint(ckpt_path)
            pred_loaded = loaded.predict(graphs[0])
            self.assertEqual(pred1["predicted_grade"], pred_loaded["predicted_grade"])
            self.assertAlmostEqual(pred1["referral_probability"], pred_loaded["referral_probability"], places=5)

    def test_rgcn_relation_handling_train_and_checkpoint(self):
        graphs, labels, _ = _build_synthetic_dataset()
        torch.manual_seed(7)
        model = ClinicalRGCN(in_features=12, hidden_dim=16, num_classes=5)
        x, type_ids, edge_index, edge_types, edge_weights = ClinicalRGCN.graph_to_tensors(graphs[0])
        out = model(x, type_ids, edge_index, edge_types, edge_weights)
        self.assertEqual(tuple(out["grade_logits"].shape), (5,))
        self.assertEqual(out["node_embeddings"].shape[1], 16)

        losses = model.fit(graphs[:4], labels[:4], epochs=2, lr=1e-3, seed=7)
        self.assertEqual(len(losses), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "rgcn.pt"
            model.save_checkpoint(ckpt_path)
            loaded = ClinicalRGCN.load_checkpoint(ckpt_path)
            self.assertEqual(model.predict(graphs[0])["predicted_grade"], loaded.predict(graphs[0])["predicted_grade"])

    def test_hgt_heterogeneous_attention_train_and_checkpoint(self):
        graphs, labels, _ = _build_synthetic_dataset()
        torch.manual_seed(99)
        model = ClinicalHGT(in_features=12, hidden_dim=16, num_classes=5, num_heads=4)
        x, type_ids, edge_index, edge_types = ClinicalHGT.graph_to_tensors(graphs[0])
        out = model(x, type_ids, edge_index, edge_types)
        self.assertEqual(tuple(out["grade_logits"].shape), (5,))
        self.assertEqual(out["node_embeddings"].shape[1], 16)

        losses = model.fit(graphs[:4], labels[:4], epochs=2, lr=1e-3, seed=99)
        self.assertEqual(len(losses), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "hgt.pt"
            model.save_checkpoint(ckpt_path)
            loaded = ClinicalHGT.load_checkpoint(ckpt_path)
            self.assertEqual(model.predict(graphs[0])["predicted_grade"], loaded.predict(graphs[0])["predicted_grade"])

    def test_evaluator_patient_level_split_and_comparison(self):
        graphs, labels, pids = _build_synthetic_dataset()
        evaluator = ModelEvaluator()
        (train_g, train_y), (test_g, test_y) = evaluator.split_by_patient(
            graphs, labels, pids, train_ratio=0.5, seed=42
        )
        self.assertGreater(len(train_g), 0)
        self.assertGreater(len(test_g), 0)

        sage = ClinicalGraphSAGE(in_features=12, hidden_dim=16)
        rgcn = ClinicalRGCN(in_features=12, hidden_dim=16)
        hgt = ClinicalHGT(in_features=12, hidden_dim=16, num_heads=4)
        sage.fit(train_g, train_y, epochs=1, seed=42)
        rgcn.fit(train_g, train_y, epochs=1, seed=42)
        hgt.fit(train_g, train_y, epochs=1, seed=42)

        results = evaluator.evaluate_all(
            test_g,
            test_y,
            rule_baseline=RuleBasedGraphReasoner(),
            graphsage=sage,
            rgcn=rgcn,
            hgt=hgt,
        )
        self.assertEqual(len(results), 4)
        for r in results:
            self.assertTrue(0.0 <= r.accuracy <= 1.0)


if __name__ == "__main__":
    unittest.main()
