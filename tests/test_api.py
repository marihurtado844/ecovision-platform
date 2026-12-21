import io

import pytest
from fastapi.testclient import TestClient

from app.api import app, get_app_settings, get_classifier
from app.config import Settings


@pytest.fixture
def client(tmp_path, fake_classifier):
    settings = Settings(database_path=tmp_path / "test.db", checkpoint_path=None, top_k=2)
    app.dependency_overrides[get_classifier] = lambda: fake_classifier
    app.dependency_overrides[get_app_settings] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()


def image_bytes(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_and_history(client, sample_image):
    response = client.post(
        "/predict", files={"file": ("bottle.png", image_bytes(sample_image), "image/png")}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "fake-model"
    assert [p["label"] for p in body["predictions"]] == ["glass", "metal"]

    history = client.get("/predictions").json()
    assert len(history) == 1
    assert history[0]["filename"] == "bottle.png"
    assert history[0]["label"] == "glass"


def test_predict_rejects_non_images(client):
    response = client.post("/predict", files={"file": ("notes.txt", b"hello", "text/plain")})

    assert response.status_code == 400
