import io
import json

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.engine import FaceEmbedding
from app.main import build_app


class FakeEngine:
    loaded = True

    def load(self):
        pass

    def extract(self, _image):
        return [FaceEmbedding(np.ones(4, dtype=np.float32), (0, 0, 100, 100), 1.0)]


def image_bytes():
    output = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(output, format="JPEG")
    return output.getvalue()


def test_recognition_matches_supplied_template():
    settings = Settings(service_token="test-token")
    app = build_app(settings)
    with TestClient(app) as client:
        app.state.engine = FakeEngine()
        response = client.post(
            "/internal/v1/recognitions",
            headers={"Authorization": "Bearer test-token"},
            files={"image": ("face.jpg", image_bytes(), "image/jpeg")},
            data={
                "metadata": json.dumps({"requestId": "req-1"}),
                "templates": json.dumps([{ "templateId": "tpl-1", "personId": "person-1", "embedding": [1, 1, 1, 1] }]),
            },
        )
    assert response.status_code == 200
    assert response.json()["result"] == "MATCHED"
    assert response.json()["personId"] == "person-1"


def test_requires_internal_token():
    settings = Settings(service_token="test-token")
    app = build_app(settings)
    with TestClient(app) as client:
        response = client.get("/internal/v1/models")
    assert response.status_code == 401


def test_detection_returns_boxes_and_scores():
    settings = Settings(service_token="test-token")
    app = build_app(settings)
    with TestClient(app) as client:
        app.state.engine = FakeEngine()
        response = client.post(
            "/internal/v1/detections",
            headers={"Authorization": "Bearer test-token"},
            files={"image": ("face.jpg", image_bytes(), "image/jpeg")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["faceCount"] == 1
    assert body["faces"][0]["bbox"] == [0, 0, 100, 100]


def test_backend_compatibility_analysis_returns_contract():
    settings = Settings(service_token="test-token", min_quality_score=0.5)
    app = build_app(settings)
    with TestClient(app) as client:
        app.state.engine = FakeEngine()
        response = client.post(
            "/v1/faces/analyze",
            headers={"Authorization": "Bearer test-token", "Content-Type": "image/jpeg"},
            content=image_bytes(),
        )
    assert response.status_code == 200
    body = response.json()
    assert len(body["model"]["fingerprint"]) == 64
    assert body["image"] == {"width": 32, "height": 32}
    assert body["faces"][0]["quality"]["passed"] is True
    assert body["faces"][0]["embedding"]
