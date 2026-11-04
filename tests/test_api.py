import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from flux3.api import create_app
from flux3.constants import MODEL_ID
from tests.fake_engine import BoomEngine, FakeEngine, LoadingEngine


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


def test_generate_returns_b64_png_and_revised_prompt():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "a red fox", "seed": 3},
    )
    assert response.status_code == 200
    body = response.json()
    png = base64.b64decode(body["data"][0]["b64_json"])
    assert Image.open(BytesIO(png)).size == (1, 1)
    assert body["data"][0]["revised_prompt"] == "upsampled: a red fox"
    assert body["size"] == "1024x1024"
    assert body["output_format"] == "png"
    assert engine.generate_calls[0]["width"] == 1024
    assert "url" not in body["data"][0]


def test_generate_rejects_n_greater_than_one():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x", "n": 2},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "n"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_generate_503_while_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_generate_500_on_pipeline_crash():
    client = TestClient(create_app(BoomEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x"},
    )
    assert response.status_code == 500
