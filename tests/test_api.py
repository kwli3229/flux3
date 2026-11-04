from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.constants import MODEL_ID
from tests.fake_engine import FakeEngine, LoadingEngine


def test_health_ok_when_ready():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": MODEL_ID}


def test_health_503_when_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}


def test_models_lists_klein():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL_ID


def test_ignores_authorization_header():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/models", headers={"Authorization": "Bearer sk-test"})
    assert response.status_code == 200
