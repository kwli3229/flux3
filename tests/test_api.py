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


def test_root_serves_html_ui():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Generate" in body
    assert "Edit" in body


def test_static_css_served():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/static/style.css")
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


def _png_bytes(size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (0, 255, 0)).save(buf, format="PNG")
    return buf.getvalue()


def test_edit_accepts_multipart_image():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "make it night"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.edit_calls[0]["n_images"] == 1
    assert engine.edit_calls[0]["width"] is None
    assert response.json()["data"][0]["revised_prompt"] == "upsampled: make it night"


def test_edit_accepts_image_bracket_name_and_two_files():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "combine"},
        files=[
            ("image[]", ("a.png", _png_bytes(), "image/png")),
            ("image[]", ("b.png", _png_bytes((80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 200
    assert engine.edit_calls[0]["n_images"] == 2


def test_edit_rejects_more_than_ten_images():
    client = TestClient(create_app(FakeEngine()))
    files = [("image", (f"{i}.png", _png_bytes(), "image/png")) for i in range(11)]
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=files,
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_edit_rejects_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_edit_requires_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/images/edits", data={"prompt": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_edit_rejects_unreadable_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=[("image", ("a.png", b"not-an-image", "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_generate_passes_lora_to_engine():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "a fox", "lora": ["film:0.6"]},
    )
    assert response.status_code == 200
    assert engine.generate_calls[0]["loras"][0].name == "film"


def test_edit_form_passes_lora():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x", "lora": "film:0.6"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.edit_calls[0]["loras"][0].name == "film"
