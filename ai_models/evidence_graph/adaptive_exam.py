from ai_models.evidence_graph.schema import AdaptiveExamAction, EvidenceGraph, ExamActionType


class AdaptiveExaminationEngine:
    """
    Selects the next optimal examination or verification action based on the
    EvidenceGraph state, GNN uncertainty, and cross-stage consistency.
    """

    def __init__(self, uncertainty_threshold: float = 0.35, consistency_threshold: float = 0.70) -> None:
        self.uncertainty_threshold = uncertainty_threshold
        self.consistency_threshold = consistency_threshold

    def recommend(
        self,
        graph: EvidenceGraph,
        predicted_grade: int,
        uncertainty: float,
    ) -> list[AdaptiveExamAction]:
        nodes = {n.node_id: n for n in graph.nodes}
        quality_node = nodes.get("quality_gate")
        seg_node = nodes.get("lesion_segmenter")
        expl_node = nodes.get("gradcam_explainability")

        actions: list[AdaptiveExamAction] = []

        if quality_node and not quality_node.metadata.get("is_gradable", True):
            actions.append(
                AdaptiveExamAction(
                    action=ExamActionType.REQUEST_RECAPTURE,
                    priority=1,
                    rationale="Image quality gate flagged scan as ungradable; recapture required before grading.",
                    expected_information_gain=0.92,
                    target_stage="quality_gate",
                )
            )
            return actions

        if seg_node and not seg_node.available and predicted_grade >= 2:
            actions.append(
                AdaptiveExamAction(
                    action=ExamActionType.RUN_SEGMENTATION_REFINEMENT,
                    priority=1,
                    rationale="Referable DR predicted without lesion segmentation; run U-Net lesion refinement.",
                    expected_information_gain=0.78,
                    target_stage="lesion_segmenter",
                )
            )

        if expl_node and not expl_node.metadata.get("has_gradcam", False) and (
            predicted_grade >= 1 or uncertainty > 0.20
        ):
            actions.append(
                AdaptiveExamAction(
                    action=ExamActionType.RUN_GRADCAM_INSPECTION,
                    priority=2,
                    rationale="Generate Grad-CAM spatial attention map to verify anatomical focus.",
                    expected_information_gain=0.64,
                    target_stage="gradcam_explainability",
                )
            )

        if uncertainty > self.uncertainty_threshold or graph.consistency_score < self.consistency_threshold:
            actions.append(
                AdaptiveExamAction(
                    action=ExamActionType.ESCALATE_CLINICIAN_REVIEW,
                    priority=1,
                    rationale=(
                        f"Elevated uncertainty ({uncertainty:.2f}) or low cross-stage consistency "
                        f"({graph.consistency_score:.2f}); clinician review required."
                    ),
                    expected_information_gain=0.85,
                    target_stage="clinical_decision",
                )
            )

        if not actions:
            actions.append(
                AdaptiveExamAction(
                    action=ExamActionType.STOP_AND_REPORT,
                    priority=1,
                    rationale="Evidence across quality, classification, and explainability is consistent.",
                    expected_information_gain=0.05,
                    target_stage=None,
                )
            )

        actions.sort(key=lambda a: a.priority)
        return actions
