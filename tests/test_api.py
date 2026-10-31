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
