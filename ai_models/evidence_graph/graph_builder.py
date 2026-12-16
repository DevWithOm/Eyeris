import math
from typing import Any

from ai_models.evidence_graph.schema import EvidenceEdge, EvidenceGraph, EvidenceNode


class EvidenceGraphBuilder:
    """
    Non-invasive adapter that constructs a typed EvidenceGraph from the canonical
    pipeline output produced by `integration.pipeline.analyse_case`.
    """

    FEATURE_DIM = 12

    def build(self, pipeline_output: dict[str, Any]) -> EvidenceGraph:
        case_id = str(pipeline_output.get("case_id", "UNKNOWN"))
        quality = pipeline_output.get("quality") or {}
        classification = pipeline_output.get("classification") or {}
        segmentation = pipeline_output.get("segmentation") or {}
        explainability = pipeline_output.get("explainability") or {}
        decision = pipeline_output.get("clinical_decision") or {}

        nodes = [
            self._build_quality_node(quality),
            self._build_classification_node(classification),
            self._build_segmentation_node(segmentation),
            self._build_explainability_node(explainability),
            self._build_decision_node(decision),
        ]

        consistency = self._compute_cross_stage_consistency(
            quality=quality,
            classification=classification,
            segmentation=segmentation,
            explainability=explainability,
        )

        edges = self._build_edges(
            quality=quality,
            classification=classification,
            segmentation=segmentation,
            explainability=explainability,
            consistency=consistency,
        )

        return EvidenceGraph(
            case_id=case_id,
            nodes=nodes,
            edges=edges,
            feature_dim=self.FEATURE_DIM,
            consistency_score=consistency,
        )

    def _pad(self, values: list[float]) -> list[float]:
        padded = [float(v) for v in values[: self.FEATURE_DIM]]
        while len(padded) < self.FEATURE_DIM:
            padded.append(0.0)
        return padded

    def _build_quality_node(self, quality: dict[str, Any]) -> EvidenceNode:
        is_gradable = 1.0 if quality.get("is_gradable", True) else 0.0
        overall = float(quality.get("overall_quality_score", 0.0) or 0.0)
        metrics = quality.get("metrics") or {}
        sharpness = float(metrics.get("sharpness_score", overall) or 0.0)
        illum = float(metrics.get("illumination_score", overall) or 0.0)
        contrast = float(metrics.get("contrast_score", overall) or 0.0)
        fov = float(metrics.get("field_definition_score", overall) or 0.0)
        num_reasons = float(len(quality.get("rejection_reasons") or []))

        features = self._pad([is_gradable, overall, sharpness, illum, contrast, fov, min(num_reasons / 5.0, 1.0)])
        return EvidenceNode(
            node_id="quality_gate",
            node_type="quality",
            features=features,
            confidence=overall,
            available=bool(quality),
            metadata={"is_gradable": bool(is_gradable)},
        )

    def _build_classification_node(self, classification: dict[str, Any]) -> EvidenceNode:
        available = bool(classification)
        raw_probs = classification.get("raw_probabilities") or {}
        probs = [float(raw_probs.get(str(i), 0.0)) for i in range(5)]
        if sum(probs) <= 0.0 and isinstance(classification.get("probabilities"), list):
            p_list = classification["probabilities"]
            probs = [float(p_list[i]) if i < len(p_list) else 0.0 for i in range(5)]

        pred_grade = float(classification.get("predicted_grade", 0) or 0) / 4.0
        referable = 1.0 if classification.get("referable_dr", False) else 0.0
        max_prob = max(probs) if probs else 0.0
        entropy = 0.0
        if sum(probs) > 0:
            entropy = -sum(p * math.log(max(p, 1e-8)) for p in probs if p > 0) / math.log(5.0)

        features = self._pad(probs + [pred_grade, referable, max_prob, entropy, 1.0 if available else 0.0])
        return EvidenceNode(
            node_id="dr_classifier",
            node_type="classification",
            features=features,
            confidence=max_prob,
            available=available,
            metadata={"predicted_grade": classification.get("predicted_grade")},
        )

    def _build_segmentation_node(self, segmentation: dict[str, Any]) -> EvidenceNode:
        available = bool(segmentation)
        detected = 1.0 if segmentation.get("lesions_detected", False) else 0.0
        areas = segmentation.get("lesion_areas") or {}
        norm = 5000.0
        ex = min(float(areas.get("hard_exudates_pixels", 0) or 0) / norm, 1.0)
        he = min(float(areas.get("hemorrhages_pixels", 0) or 0) / norm, 1.0)
        ma = min(float(areas.get("microaneurysms_pixels", 0) or 0) / norm, 1.0)
        se = min(float(areas.get("cotton_wool_spots_pixels", 0) or 0) / norm, 1.0)
        total_burden = min((ex + he + ma + se) / 4.0, 1.0)

        features = self._pad([detected, ex, he, ma, se, total_burden, 1.0 if available else 0.0])
        return EvidenceNode(
            node_id="lesion_segmenter",
            node_type="segmentation",
            features=features,
            confidence=1.0 if available else 0.0,
            available=available,
            metadata={"lesions_detected": bool(detected)},
        )

    def _build_explainability_node(self, explainability: dict[str, Any]) -> EvidenceNode:
        available = bool(explainability)
        conf = float(explainability.get("calibrated_confidence", 0.0) or 0.0)
        unc = float(explainability.get("uncertainty_score", 0.5) or 0.5)
        is_unc = 1.0 if explainability.get("is_uncertain", False) else 0.0
        has_cam = 1.0 if (explainability.get("gradcam_heatmap_path") or explainability.get("overlay_image_path")) else 0.0

        features = self._pad([conf, unc, is_unc, has_cam, 1.0 if available else 0.0])
        return EvidenceNode(
            node_id="gradcam_explainability",
            node_type="explainability",
            features=features,
            confidence=conf,
            available=available,
            metadata={"has_gradcam": bool(has_cam)},
        )

    def _build_decision_node(self, decision: dict[str, Any]) -> EvidenceNode:
        referable = 1.0 if decision.get("referral_recommended", False) else 0.0
        urgency_map = {"routine": 0.1, "within_4_weeks": 0.5, "urgent": 0.85, "immediate": 1.0, "recapture": 0.4}
        urg = urgency_map.get(str(decision.get("urgency", "routine")).lower(), 0.25)

        features = self._pad([referable, urg, 1.0 if decision else 0.0])
        return EvidenceNode(
            node_id="clinical_decision",
            node_type="decision",
            features=features,
            confidence=1.0 if decision else 0.0,
            available=bool(decision),
        )

    def _compute_cross_stage_consistency(
        self,
        quality: dict[str, Any],
        classification: dict[str, Any],
        segmentation: dict[str, Any],
        explainability: dict[str, Any],
    ) -> float:
        score = 1.0
        if not quality.get("is_gradable", True):
            score -= 0.35

        if classification and segmentation:
            referable = bool(classification.get("referable_dr", False))
            lesions = bool(segmentation.get("lesions_detected", False))
            if referable != lesions:
                score -= 0.25

        unc = float(explainability.get("uncertainty_score", 0.0) or 0.0)
        if unc > 0.35:
            score -= 0.20

        return max(0.0, min(1.0, score))

    def _build_edges(
        self,
        quality: dict[str, Any],
        classification: dict[str, Any],
        segmentation: dict[str, Any],
        explainability: dict[str, Any],
        consistency: float,
    ) -> list[EvidenceEdge]:
        q_weight = float(quality.get("overall_quality_score", 0.5) or 0.5)
        edges = [
            EvidenceEdge("quality_gate", "dr_classifier", "gates", weight=q_weight),
            EvidenceEdge("quality_gate", "lesion_segmenter", "gates", weight=q_weight),
            EvidenceEdge("dr_classifier", "clinical_decision", "informs", weight=1.0 if classification else 0.2),
            EvidenceEdge("lesion_segmenter", "clinical_decision", "supports", weight=consistency if segmentation else 0.2),
            EvidenceEdge("gradcam_explainability", "dr_classifier", "calibrates", weight=1.0 if explainability else 0.2),
            EvidenceEdge("gradcam_explainability", "clinical_decision", "attends_to", weight=1.0 if explainability else 0.2),
        ]
        if classification and segmentation:
            edges.append(
                EvidenceEdge("lesion_segmenter", "dr_classifier", "corroborates", weight=consistency)
            )
        return edges
