from typing import Any

import torch
import torch.nn.functional as F

from ai_models.evidence_graph.adaptive_exam import AdaptiveExaminationEngine
from ai_models.evidence_graph.gnn_model import EvidenceGNN
from ai_models.evidence_graph.graph_builder import EvidenceGraphBuilder
from ai_models.evidence_graph.schema import EvidenceReasoningResult


class EvidenceReasoningPipeline:
    """
    Isolated Part B pipeline combining EvidenceGraphBuilder, EvidenceGNN,
    and AdaptiveExaminationEngine without modifying existing team modules.
    """

    def __init__(
        self,
        model: EvidenceGNN | None = None,
        builder: EvidenceGraphBuilder | None = None,
        exam_engine: AdaptiveExaminationEngine | None = None,
    ) -> None:
        self.builder = builder or EvidenceGraphBuilder()
        self.model = model or EvidenceGNN(in_features=self.builder.FEATURE_DIM)
        self.model.eval()
        self.exam_engine = exam_engine or AdaptiveExaminationEngine()

    @torch.no_grad()
    def reason(self, pipeline_output: dict[str, Any]) -> EvidenceReasoningResult:
        graph = self.builder.build(pipeline_output)
        x, adj = EvidenceGNN.graph_to_tensors(graph)
        out = self.model(x, adj)

        gnn_probs = F.softmax(out["grade_logits"], dim=-1).tolist()
        # Blend GNN logits with upstream classifier probabilities when available
        cls_node = next((n for n in graph.nodes if n.node_id == "dr_classifier"), None)
        if cls_node and cls_node.available:
            upstream_probs = cls_node.features[:5]
            if sum(upstream_probs) > 0:
                blended = [0.6 * u + 0.4 * g for u, g in zip(upstream_probs, gnn_probs)]
                total = sum(blended) or 1.0
                probs = [p / total for p in blended]
            else:
                probs = gnn_probs
        else:
            probs = gnn_probs

        predicted_grade = int(max(range(len(probs)), key=lambda i: probs[i]))
        calibrated_conf = float(max(probs))
        uncertainty = float(out["uncertainty"].item())
        expl_node = next((n for n in graph.nodes if n.node_id == "gradcam_explainability"), None)
        if expl_node and expl_node.available:
            uncertainty = 0.5 * uncertainty + 0.5 * float(expl_node.features[1])

        node_weights = out["node_weights"].tolist()
        attributions = {
            node.node_id: float(w) for node, w in zip(graph.nodes, node_weights)
        }
        actions = self.exam_engine.recommend(
            graph=graph,
            predicted_grade=predicted_grade,
            uncertainty=uncertainty,
        )

        return EvidenceReasoningResult(
            case_id=graph.case_id,
            predicted_grade=predicted_grade,
            grade_probabilities=probs,
            referral_probability=float(out["referral_prob"].item()),
            calibrated_confidence=calibrated_conf,
            uncertainty_score=uncertainty,
            consistency_score=graph.consistency_score,
            node_attributions=attributions,
            recommended_actions=actions,
            graph_summary={
                "num_nodes": len(graph.nodes),
                "num_edges": len(graph.edges),
                "available_stages": [n.node_id for n in graph.nodes if n.available],
            },
        )

    def reason_from_image(self, image_path: str, config: dict[str, Any] | None = None) -> EvidenceReasoningResult:
        """
        Read-only adapter calling `integration.pipeline.analyse_case` and running
        evidence graph reasoning on its output.
        """
        from integration.pipeline import analyse_case

        pipeline_output = analyse_case(image_path=image_path, config=config)
        return self.reason(pipeline_output)
