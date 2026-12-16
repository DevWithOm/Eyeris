import io
import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from backend.app.main import app

client = TestClient(app)


def _textured_fundus_bytes() -> io.BytesIO:
    arr = np.zeros((600, 600, 3), dtype=np.uint8)
    center = (300, 300)
    radius = 252
    cv2.circle(arr, center, radius, (40, 108, 120), -1)
    cv2.line(arr, (center[0] - 126, center[1]), (center[0] + 126, center[1]), (20, 40, 180), 3)
    cv2.line(arr, (center[0], center[1] - 126), (center[0], center[1] + 126), (15, 35, 170), 2)
    cv2.line(arr, (center[0] - 50, center[1] - 50), (center[0] + 50, center[1] + 50), (18, 38, 175), 2)
    cv2.circle(arr, (center[0] + 84, center[1]), 22, (80, 220, 240), -1)
    cv2.circle(arr, (center[0] - 63, center[1]), 12, (10, 20, 90), -1)
    img = Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_api_v1_health():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] in ["ok", "degraded"]
    assert "version" in data
    assert "database_connected" in data


def test_cors_preflight():
    response = client.options(
        "/api/v1/screenings",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_post_screening_valid_and_retrieval():
    # 1. Valid textured fundus image upload
    img_byte_arr = _textured_fundus_bytes()

    files = {"file": ("test_fundus.jpg", img_byte_arr, "image/jpeg")}
    response = client.post("/api/v1/screenings", files=files)
    assert response.status_code == 201
    screening_data = response.json()
    assert "case_id" in screening_data
    case_id = screening_data["case_id"]
    assert screening_data["status"] in ["completed", "pending_review"]
    assert screening_data["quality"]["is_gradable"] is True
    if screening_data["status"] == "completed":
        assert screening_data["segmentation"]["status"] == "UNAVAILABLE"
        assert screening_data["segmentation"]["lesions_detected"] is None
        assert screening_data["explainability"]["calibrated_confidence"] is None
        assert screening_data["explainability"]["calibration_method"] == "uncalibrated"

    # 2. Get screening by case_id
    detail_resp = client.get(f"/api/v1/screenings/{case_id}")
    assert detail_resp.status_code == 200
    detail_data = detail_resp.json()
    assert detail_data["case_id"] == case_id
    assert detail_data["calibrated_confidence"] is None

    # 3. Get screening list
    list_resp = client.get("/api/v1/screenings?limit=10&offset=0")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert isinstance(items, list)
    assert any(item["case_id"] == case_id for item in items)

    # 4. Get screening report (must not fabricate missing quality sub-metrics or raw probabilities)
    report_resp = client.get(f"/api/v1/screenings/{case_id}/report")
    assert report_resp.status_code == 200
    report_data = report_resp.json()
    assert report_data["case_id"] == case_id
    assert "summary_markdown" in report_data
    assert report_data["screening_result"]["quality"]["metrics"] is None
    if report_data["screening_result"]["classification"] is not None:
        assert report_data["screening_result"]["classification"]["raw_probabilities"] is None

    # 5. Get screening explanation (must not fabricate calibrated confidence)
    expl_resp = client.get(f"/api/v1/screenings/{case_id}/explanation")
    assert expl_resp.status_code == 200
    expl_data = expl_resp.json()
    assert expl_data["case_id"] == case_id
    assert expl_data["calibrated_confidence"] is None
    assert expl_data["calibration_method"] == "uncalibrated"
    assert expl_data["segmentation_mask_url"] is None


def test_post_screening_blank_image_rejected():
    # Uniform blank image must be rejected by real quality gating
    img = Image.new("RGB", (512, 512), color=(150, 50, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)

    files = {"file": ("blank.jpg", buf, "image/jpeg")}
    response = client.post("/api/v1/screenings", files=files)
    assert response.status_code == 201
    data = response.json()
    assert data["status"] == "rejected_quality"
    assert data["quality"]["is_gradable"] is False
    assert data["classification"] is None
    assert data["clinical_decision"]["urgency"] == "recapture_required"


def test_post_screening_invalid_file_type():
    # Attempt to upload plain text / non-image
    fake_text_file = io.BytesIO(b"This is not a retinal fundus photograph.")
    files = {"file": ("notes.txt", fake_text_file, "text/plain")}
    response = client.post("/api/v1/screenings", files=files)
    assert response.status_code == 400
    assert "must be an image" in response.json()["detail"]


def test_post_screening_oversized_file():
    # Attempt to upload file exceeding 15MB limit
    oversized_bytes = io.BytesIO(b"0" * (16 * 1024 * 1024))
    files = {"file": ("huge_image.jpg", oversized_bytes, "image/jpeg")}
    response = client.post("/api/v1/screenings", files=files)
    # Backend responds with 413 or 500
    assert response.status_code in [413, 500]


def test_get_nonexistent_screening():
    response = client.get("/api/v1/screenings/EYE-NONEXISTENT")
    assert response.status_code == 404
