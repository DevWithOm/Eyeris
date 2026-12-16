from typing import Any

from ai_models.evidence_graph.clinical_schema import (
    ClinicalEdge,
    ClinicalEvidenceGraph,
    ClinicalNode,
    ClinicalNodeType,
    ClinicalRelationType,
    ProvenanceRecord,
)
from ai_models.evidence_graph.graph_builder import EvidenceGraphBuilder


class ClinicalEvidenceGraphBuilder:
    """
    Extends the 5-stage processing graph (`EvidenceGraphBuilder`) into a complete
    clinical evidence graph containing Patient, Eye, Examination, MedicalImage,
    ClinicalFinding, Disease, Prediction, EvidenceRequirement, and MissingEvidence
    nodes with full provenance and validated typed relationships.
    """

    def __init__(self, stage_builder: EvidenceGraphBuilder | None = None) -> None:
        self.stage_builder = stage_builder or EvidenceGraphBuilder()

    def build(
        self,
        pipeline_output: dict[str, Any],
        patient_id: str | None = None,
        eye_laterality: str = "OS",
        image_path: str | None = None,
    ) -> ClinicalEvidenceGraph:
        stage_graph = self.stage_builder.build(pipeline_output)
        case_id = stage_graph.case_id
        quality = pipeline_output.get("quality") or {}
        classification = pipeline_output.get("classification") or {}
        segmentation = pipeline_output.get("segmentation") or {}
        explainability = pipeline_output.get("explainability") or {}

        nodes: list[ClinicalNode] = []
        edges: list[ClinicalEdge] = []

        # 1. Preserve the 5-stage processing nodes and edges
        for s_node in stage_graph.nodes:
            nodes.append(
                ClinicalNode(
                    node_id=s_node.node_id,
                    node_type=ClinicalNodeType.PROCESSING_STAGE,
                    label=s_node.node_id.replace("_", " ").title(),
                    features=list(s_node.features),
                    provenance=ProvenanceRecord(
                        source_module="ai_models.evidence_graph.graph_builder",
                        stage=s_node.node_type,
                        case_id=case_id,
                    ),
                    confidence=s_node.confidence,
                    available=s_node.available,
                    attributes=dict(s_node.metadata),
                )
            )
        for s_edge in stage_graph.edges:
            edges.append(
                ClinicalEdge(
                    source=s_edge.source,
                    target=s_edge.target,
                    relation=ClinicalRelationType(s_edge.relation),
                    weight=s_edge.weight,
                    provenance=ProvenanceRecord(
                        source_module="ai_models.evidence_graph.graph_builder",
                        stage="stage_link",
                        case_id=case_id,
                    ),
                )
            )

        # 2. Clinical Entity Nodes: Patient -> Eye -> Examination -> MedicalImage
        pid = patient_id or f"PT-{case_id}"
        patient_node_id = f"patient:{pid}"
        eye_node_id = f"eye:{pid}:{eye_laterality}"
        exam_node_id = f"exam:{case_id}"
        img_node_id = f"image:{case_id}"

        intake_prov = ProvenanceRecord(source_module="clinical_intake", stage="intake", case_id=case_id)

        nodes.extend([
            ClinicalNode(
                node_id=patient_node_id,
                node_type=ClinicalNodeType.PATIENT,
                label=f"Patient {pid}",
                features=self._pad([1.0]),
                provenance=intake_prov,
                attributes={"patient_id": pid},
            ),
            ClinicalNode(
                node_id=eye_node_id,
                node_type=ClinicalNodeType.EYE,
                label=f"Eye ({eye_laterality})",
                features=self._pad([1.0 if eye_laterality.upper() == "OD" else 0.0, 1.0]),
                provenance=intake_prov,
                attributes={"laterality": eye_laterality.upper()},
            ),
            ClinicalNode(
                node_id=exam_node_id,
                node_type=ClinicalNodeType.EXAMINATION,
                label=f"Screening Exam {case_id}",
                features=self._pad([1.0, stage_graph.consistency_score]),
                provenance=intake_prov,
                attributes={"status": pipeline_output.get("status", "completed")},
            ),
            ClinicalNode(
                node_id=img_node_id,
                node_type=ClinicalNodeType.MEDICAL_IMAGE,
                label="Retinal Fundus Photograph",
                features=self._pad([
                    1.0 if quality.get("is_gradable", True) else 0.0,
                    float(quality.get("overall_quality_score", 0.0) or 0.0),
                ]),
                provenance=ProvenanceRecord(source_module="computer_vision.image_quality", stage="capture", case_id=case_id),
                confidence=float(quality.get("overall_quality_score", 0.0) or 0.0),
                attributes={"image_path": image_path, "is_gradable": quality.get("is_gradable", True)},
            ),
        ])

        edges.extend([
            ClinicalEdge(patient_node_id, eye_node_id, ClinicalRelationType.HAS_EYE, 1.0, intake_prov),
            ClinicalEdge(eye_node_id, exam_node_id, ClinicalRelationType.UNDERGOES_EXAM, 1.0, intake_prov),
            ClinicalEdge(exam_node_id, img_node_id, ClinicalRelationType.CAPTURES_IMAGE, 1.0, intake_prov),
            ClinicalEdge("quality_gate", img_node_id, ClinicalRelationType.DERIVED_FROM, 1.0, intake_prov),
        ])

        # 3. Disease & Prediction Nodes
        disease_node_id = "disease:diabetic_retinopathy"
        pred_node_id = f"prediction:{case_id}"
        pred_grade = classification.get("predicted_grade")
        cls_prov = ProvenanceRecord(
            source_module="ai_models.classification.predict",
            stage="classification",
            case_id=case_id,
            model_version=classification.get("model_version"),
        )

        nodes.append(
            ClinicalNode(
                node_id=disease_node_id,
                node_type=ClinicalNodeType.DISEASE,
                label="Diabetic Retinopathy",
                features=self._pad([1.0 if classification.get("referable_dr") else 0.0]),
                provenance=cls_prov,
                attributes={"referable_dr": bool(classification.get("referable_dr", False))},
            )
        )
        nodes.append(
            ClinicalNode(
                node_id=pred_node_id,
                node_type=ClinicalNodeType.PREDICTION,
                label=classification.get("grade_name") or "Pending Classification",
                features=self._pad([
                    float(pred_grade or 0) / 4.0,
                    float(explainability.get("calibrated_confidence", 0.0) or 0.0),
                ]),
                provenance=cls_prov,
                confidence=float(explainability.get("calibrated_confidence", 0.0) or 0.0),
                available=bool(classification),
                attributes={"predicted_grade": pred_grade},
            )
        )

        edges.extend([
            ClinicalEdge(exam_node_id, pred_node_id, ClinicalRelationType.HAS_PREDICTION, 1.0, cls_prov),
            ClinicalEdge("dr_classifier", pred_node_id, ClinicalRelationType.HAS_PREDICTION, 1.0, cls_prov),
            ClinicalEdge(pred_node_id, img_node_id, ClinicalRelationType.DERIVED_FROM, 1.0, cls_prov),
            ClinicalEdge(pred_node_id, disease_node_id, ClinicalRelationType.INDICATES_DISEASE, 1.0 if classification else 0.2, cls_prov),
        ])

        # 4. Clinical Finding Nodes (from segmentation & quality)
        if segmentation and segmentation.get("lesions_detected"):
            seg_prov = ProvenanceRecord(
                source_module="ai_models.segmentation.predict",
                stage="segmentation",
                case_id=case_id,
                model_version=segmentation.get("model_version"),
            )
            finding_id = f"finding:{case_id}:retinal_lesions"
            nodes.append(
                ClinicalNode(
                    node_id=finding_id,
                    node_type=ClinicalNodeType.CLINICAL_FINDING,
                    label="Retinal Vascular Lesions",
                    features=self._pad([1.0]),
                    provenance=seg_prov,
                    attributes=dict(segmentation.get("lesion_areas") or {}),
                )
            )
            edges.extend([
                ClinicalEdge(img_node_id, finding_id, ClinicalRelationType.PRODUCES_FINDING, 1.0, seg_prov),
                ClinicalEdge("lesion_segmenter", finding_id, ClinicalRelationType.PRODUCES_FINDING, 1.0, seg_prov),
                ClinicalEdge(finding_id, disease_node_id, ClinicalRelationType.INDICATES_DISEASE, 0.9, seg_prov),
            ])

        # 5. Evidence Requirement & Missing Evidence Nodes
        req_specs = [
            ("req:gradable_fundus", "Gradable Fundus Image", bool(quality.get("is_gradable", True)), "quality_gate", "Ungradable or blurry fundus image"),
            ("req:dr_classification", "DR Severity Classification", bool(classification), "dr_classifier", "DR classifier output unavailable"),
            ("req:lesion_segmentation", "Lesion Segmentation Map", bool(segmentation), "lesion_segmenter", "Lesion segmentation not executed"),
            ("req:gradcam_explanation", "Grad-CAM Spatial Explanation", bool(explainability and (explainability.get("gradcam_heatmap_path") or explainability.get("overlay_image_path"))), "gradcam_explainability", "Grad-CAM heatmap missing"),
        ]
        req_prov = ProvenanceRecord(source_module="ai_models.evidence_graph.clinical_graph_builder", stage="requirements", case_id=case_id)

        for req_id, req_label, is_met, provider_node_id, missing_reason in req_specs:
            nodes.append(
                ClinicalNode(
                    node_id=req_id,
                    node_type=ClinicalNodeType.EVIDENCE_REQUIREMENT,
                    label=req_label,
                    features=self._pad([1.0 if is_met else 0.0]),
                    provenance=req_prov,
                    attributes={"fulfilled": is_met},
                )
            )
            edges.append(
                ClinicalEdge(exam_node_id, req_id, ClinicalRelationType.REQUIRES_EVIDENCE, 1.0, req_prov)
            )
            if is_met:
                edges.append(
                    ClinicalEdge(provider_node_id, req_id, ClinicalRelationType.FULFILLS_REQUIREMENT, 1.0, req_prov)
                )
            else:
                missing_id = f"missing:{req_id}"
                nodes.append(
                    ClinicalNode(
                        node_id=missing_id,
                        node_type=ClinicalNodeType.MISSING_EVIDENCE,
                        label=missing_reason,
                        features=self._pad([1.0]),
                        provenance=req_prov,
                        available=False,
                        attributes={"requirement_id": req_id},
                    )
                )
                edges.append(
                    ClinicalEdge(req_id, missing_id, ClinicalRelationType.MISSING_REQUIRED_EVIDENCE, 1.0, req_prov)
                )

        graph = ClinicalEvidenceGraph(
            case_id=case_id,
            nodes=nodes,
            edges=edges,
            consistency_score=stage_graph.consistency_score,
        )
        graph.validate()
        return graph

    def _pad(self, values: list[float]) -> list[float]:
        dim = self.stage_builder.FEATURE_DIM
        padded = [float(v) for v in values[:dim]]
        while len(padded) < dim:
            padded.append(0.0)
        return padded
