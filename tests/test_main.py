from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import MAX_UPLOAD_BYTES, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the with-block runs the startup model load
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_reports_active_version(client):
    body = client.get("/model").json()
    assert body["version"] == "v0"
    assert len(body["metadata"]["classes"]) == 10
    assert "sha256" in body["metadata"]


FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(
    ("name", "mime"), [("red.png", "image/png"), ("gray.jpg", "image/jpeg")]
)
def test_predict_returns_top3_sorted(client, name, mime):
    with open(FIXTURES / name, "rb") as f:
        resp = client.post("/predict", files={"file": (name, f, mime)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "v0"
    preds = body["predictions"]
    assert len(preds) == 3
    probs = [p["probability"] for p in preds]
    assert probs == sorted(probs, reverse=True)
    assert all(0.0 <= p <= 1.0 for p in probs)
    classes = client.get("/model").json()["metadata"]["classes"]
    assert all(p["label"] in classes for p in preds)


def test_predict_rejects_non_image(client):
    with open(FIXTURES / "not_an_image.txt", "rb") as f:
        resp = client.post("/predict", files={"file": ("x.txt", f, "text/plain")})
    assert resp.status_code == 415


def test_predict_rejects_oversized_file(client):
    big = b"0" * (MAX_UPLOAD_BYTES + 1)
    resp = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert resp.status_code == 413


def test_predict_requires_file(client):
    assert client.post("/predict").status_code == 422


def test_metrics_counts_requests_and_predictions(client):
    with open(FIXTURES / "red.png", "rb") as f:
        client.post("/predict", files={"file": ("red.png", f, "image/png")})

    body = client.get("/metrics").text

    assert 'http_requests_total{method="POST",path="/predict",status="200"}' in body
    assert "http_request_duration_seconds_bucket" in body
    assert 'predictions_total{label="' in body and 'model_version="v0"' in body
