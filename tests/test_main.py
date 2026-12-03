import pytest
from fastapi.testclient import TestClient

from app.main import app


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
