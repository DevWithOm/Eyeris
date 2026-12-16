"""API tests for clinician review updates and static /storage serving."""

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.core.config import settings
from backend.app.main import app


client = TestClient(app)


def test_storage_static_mount_serves_case_files(tmp_path: Path):
    storage_dir = Path(settings.storage_root) / "cases" / "EYE-TESTSTATIC"
    storage_dir.mkdir(parents=True, exist_ok=True)
    probe = storage_dir / "probe.txt"
    probe.write_text("eyeris-storage-ok", encoding="utf-8")
    try:
        resp = client.get("/storage/cases/EYE-TESTSTATIC/probe.txt")
        assert resp.status_code == 200
        assert resp.text == "eyeris-storage-ok"
    finally:
        probe.unlink(missing_ok=True)


def test_patch_review_not_found_returns_404():
    resp = client.patch(
        "/api/v1/screenings/EYE-DOESNOTEXIST/review",
        json={"status": "completed", "referable": True, "urgency": "prompt_referral"},
    )
    assert resp.status_code == 404


def test_submit_and_update_review_workflow(monkeypatch, tmp_path: Path):
    from backend.app.services import screening_service

    def _fake_analyse(image_path: str, config=None):
        return {
            "case_id": config["case_id"],
            "timestamp": "2026-12-16T00:00:00Z",
            "status": "pending_review",
            "quality": {
                "is_gradable": True,
                "overall_quality_score": 0.88,
                "metrics": None,
                "rejection_reasons": [],
            },
            "classification": {
                "predicted_grade": 2,
                "grade_name": "Moderate",
                "raw_probabilities": {"0": 0.05, "1": 0.15, "2": 0.65, "3": 0.1, "4": 0.05},
                "raw_confidence": 0.65,
                "referable_dr": True,
                "model_version": "efficientnet-b0-test",
            },
            "segmentation": None,
            "explainability": None,
            "clinical_decision": {
                "referral_recommended": True,
                "urgency": "routine_referral",
                "rationale": "Moderate NPDR",
                "action_required": "Ophthalmology exam",
            },
        }

    monkeypatch.setattr(screening_service, "analyse_case", _fake_analyse)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    post_resp = client.post(
        "/api/v1/screenings",
        files={"file": ("retinal_scan.png", png_bytes, "image/png")},
    )
    assert post_resp.status_code == 201
    case_id = post_resp.json()["case_id"]

    detail_resp = client.get(f"/api/v1/screenings/{case_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["image_url"].endswith("fundus_input.png")

    patch_resp = client.patch(
        f"/api/v1/screenings/{case_id}/review",
        json={
            "status": "completed",
            "referable": True,
            "urgency": "urgent_referral",
            "rationale": "Clinician confirmed referable maculopathy.",
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["status"] == "completed"
    assert updated["urgency"] == "urgent_referral"
    assert updated["rationale"] == "Clinician confirmed referable maculopathy."
