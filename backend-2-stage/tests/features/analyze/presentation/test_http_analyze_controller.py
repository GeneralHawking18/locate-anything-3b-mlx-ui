import base64
import io

import pytest
from dependency_injector import providers
from fastapi.testclient import TestClient
from PIL import Image

from src.features.analyze.domain.entities.detection import Detection


class FakeDetector:
    """Thay YoloeDetector — không load model 165MB trong test."""

    device = "cpu"

    def detect(self, image, conf=0.25):
        return [Detection("ok", 0.9, 10, 10, 60, 60)]


class FakeClassifier:
    def classify(self, crops, top_k=3, label_set=None):
        return [[{"label": "cat", "score": 0.9}] for _ in crops]


@pytest.fixture
def client():
    """TestClient với detector/classifier giả; reset override sau mỗi test."""
    from src.main import app, container

    container.detector.override(providers.Singleton(FakeDetector))
    container.classifier.override(providers.Singleton(FakeClassifier))
    try:
        with TestClient(app) as c:
            yield c
    finally:
        container.detector.reset_override()
        container.classifier.reset_override()


def _b64_image() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "blue").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_analyze_returns_legacy_contract(client):
    resp = client.post("/api/analyze", json={"image_base64": _b64_image()})
    body = resp.json()
    assert resp.status_code == 200
    assert body["success"] is True
    obj = body["objects"][0]
    assert obj["bbox"] == {"x1": 10, "y1": 10, "x2": 60, "y2": 60}
    assert obj["yoloe_label"] == "ok"
    assert obj["confidence"] == 0.9
    assert obj["imagenet_labels"] == [{"label": "cat", "score": 0.9}]
    assert body["result_image_base64"].startswith("data:image/jpeg;base64,")


def test_analyze_requires_an_image_source(client):
    resp = client.post("/api/analyze", json={})
    assert resp.status_code == 400


def test_health_reports_device(client):
    assert client.get("/health").json() == {"status": "ok", "device": "cpu"}
