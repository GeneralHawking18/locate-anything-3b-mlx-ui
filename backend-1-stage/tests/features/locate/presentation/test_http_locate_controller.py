import base64
import io

import pytest
from dependency_injector import providers
from fastapi.testclient import TestClient
from PIL import Image


class FakeEngine:
    """Thay MlxVlmEngine — không load model 7GB trong test."""

    def infer(self, image, prompt):
        return "<ref>cat</ref><box><100><200><300><400></box>"


def _b64_image() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "blue").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def client():
    """TestClient với vlm_engine giả; reset override sau mỗi test."""
    from src.main import app, container

    container.vlm_engine.override(providers.Singleton(FakeEngine))
    try:
        with TestClient(app) as c:
            yield c
    finally:
        container.vlm_engine.reset_override()


def test_locate_returns_legacy_contract(client):
    resp = client.post(
        "/api/locate",
        json={"prompt": "find: cat", "image_base64": _b64_image()},
    )
    body = resp.json()
    assert resp.status_code == 200
    assert body["success"] is True
    assert body["raw_output"] == "<ref>cat</ref><box><100><200><300><400></box>"
    assert body["objects"] == [{
        "label": "cat", "confidence": None,
        "ymin": 200, "xmin": 100, "ymax": 400, "xmax": 300,
    }]
    assert body["result_image_base64"].startswith("data:image/jpeg;base64,")


def test_locate_without_boxes_returns_success_false(client):
    from src.main import container
    container.vlm_engine.override(
        providers.Singleton(type("E", (), {"infer": lambda s, i, p: "nothing"}))
    )
    resp = client.post(
        "/api/locate",
        json={"prompt": "find: cat", "image_base64": _b64_image()},
    )
    body = resp.json()
    assert body["success"] is False
    assert body["raw_output"] == "nothing"
    assert body["error"] == "No detections found"


def test_locate_requires_an_image_source(client):
    resp = client.post("/api/locate", json={"prompt": "find: cat"})
    assert resp.status_code == 400
