import unittest

from ai_models.evidence_graph.abstention import AbstentionAction
from ai_models.evidence_graph.clinical_graph_builder import ClinicalEvidenceGraphBuilder
from ai_models.evidence_graph.clinician_feedback import (
    ClinicianDecisionType,
    ClinicianFeedbackStore,
)
from ai_models.evidence_graph.nbe_pipeline import NextBestExamPipeline
from tests.unit.test_evidence_graph import _sample_pipeline_output


class TestClinicianFeedback(unittest.TestCase):
    def setUp(self):
        self.builder = ClinicalEvidenceGraphBuilder()
        self.feedback_store = ClinicianFeedbackStore()
        self.pipeline = NextBestExamPipeline(feedback_store=self.feedback_store)

    def test_approve_reject_modify_defer_and_provenance(self):
        graph = self.builder.build(_sample_pipeline_output(is_gradable=False))
        res = self.pipeline.run(graph)
        rec = res.recommendations[0]

        fb_app = self.feedback_store.record_feedback(
            rec, graph.case_id, ClinicianDecisionType.APPROVED, "Agreed with recapture.", clinician_id="DR-01"
        )
        self.assertEqual(fb_app.decision, ClinicianDecisionType.APPROVED)
        # Approval must NOT mark examination as performed or requirement satisfied
        self.assertFalse(fb_app.provenance["exam_completed"])
        self.assertFalse(fb_app.provenance["requirement_satisfied"])
        self.assertEqual(fb_app.original_recommendation["recommendation_id"], rec.recommendation_id)

        fb_rej = self.feedback_store.record_feedback(
            rec, graph.case_id, ClinicianDecisionType.REJECTED, "Patient unable to sit for recapture."
        )
        self.assertEqual(fb_rej.decision, ClinicianDecisionType.REJECTED)
        self.assertFalse(fb_rej.provenance["requirement_satisfied"])

        fb_mod = self.feedback_store.record_feedback(
            rec,
            graph.case_id,
            ClinicianDecisionType.MODIFIED,
            "Switch to dilated exam.",
            modified_recommendation={"exam_name": "Dilated Ophthalmology Exam"},
        )
        self.assertEqual(fb_mod.decision, ClinicianDecisionType.MODIFIED)
        self.assertIsNotNone(fb_mod.modified_recommendation)

        fb_def = self.feedback_store.record_feedback(
            rec, graph.case_id, ClinicianDecisionType.DEFERRED, "Defer until next visit."
        )
        self.assertEqual(fb_def.decision, ClinicianDecisionType.DEFERRED)

        # Re-running NBE pipeline still respects SafeAbstentionEngine (not overridden by approval/rejection)
        res_after = self.pipeline.run(graph)
        self.assertEqual(res_after.abstention_decision.action, AbstentionAction.ABSTAIN)
        self.assertEqual(res_after.clinician_feedback_status["total_feedback"], 4)


if __name__ == "__main__":
    unittest.main()
