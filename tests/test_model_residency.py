from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.engine import GGUFEngine
from flux3.stack import load_stack

MODEL = "qwen4-35b-a3b-uncensored-nvfp4-basalt"


@pytest.fixture
def engine():
    engine = GGUFEngine()
    engine._stack = load_stack(MODEL)
    engine.stack_id = MODEL
    engine._children = SimpleNamespace(
        alive=lambda: True, maya_url="http://basalt.test", stop=lambda: None,
    )
    engine._ready = True
    yield engine
    engine.close()


def mock_health(monkeypatch, response):
    def get(url, **kwargs):
        assert url == "http://basalt.test/health"
        assert kwargs == {"timeout": 1.0, "trust_env": False}
        if isinstance(response, Exception):
            raise response
        response.request = httpx.Request("GET", url)
        return response
    monkeypatch.setattr("flux3.engine.httpx.get", get)


@pytest.mark.parametrize("resident", [False, True])
@pytest.mark.parametrize("stream", [False, True])
def test_models_residency_does_not_block_health_or_chat(engine, monkeypatch, resident, stream):
    mock_health(monkeypatch, httpx.Response(200, json={"loaded": resident}))
    original_client = httpx.AsyncClient
    requests = []

    def backend(request):
        requests.append(request)
        if stream:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
                'data: {"choices":[]}\n\ndata: [DONE]\n\n'
            ))
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: original_client(
        **kw, transport=httpx.MockTransport(backend),
    ))
    monkeypatch.setattr(engine, "switch", lambda _: pytest.fail("must reuse ready backend"))
    with TestClient(create_app(engine)) as client:
        response = client.get("/v1/models")
        assert response.status_code == 200
        rows = response.json()["data"]
        assert next(row for row in rows if row["id"] == MODEL)["loaded"] is resident
        assert all(not row["loaded"] for row in rows if row["id"] != MODEL)
        assert client.get("/health").status_code == 200
        assert engine.is_ready()
        assert engine.chat_backend() == (engine.stack, "http://basalt.test")
        for model in ({"model": MODEL}, {}):
            response = client.post("/v1/chat/completions", json={
                **model, "messages": [{"role": "user", "content": "Hello"}], "stream": stream,
            })
            assert response.status_code == 200
        assert len(requests) == 2
        # A subsequent backend reload is reflected without changing selection/readiness.
        mock_health(monkeypatch, httpx.Response(200, json={"loaded": True}))
        rows = client.get("/v1/models").json()["data"]
        assert next(row for row in rows if row["id"] == MODEL)["loaded"] is True


@pytest.mark.parametrize("response", [
    httpx.ConnectError("unreachable"),
    httpx.ReadTimeout("timed out"),
    httpx.Response(503),
    httpx.Response(200, text="not json"),
    httpx.Response(200, json=[]),
    httpx.Response(200, json={}),
])
def test_unavailable_residency_does_not_fail_model_listing(engine, monkeypatch, response):
    mock_health(monkeypatch, response)
    with TestClient(create_app(engine)) as client:
        result = client.get("/v1/models")
        assert result.status_code == 200
        assert all(not row["loaded"] for row in result.json()["data"])
        assert engine.is_ready()


def test_other_backends_use_readiness_without_health_probe(engine, monkeypatch):
    engine._stack = replace(engine.stack, engine="llama")
    monkeypatch.setattr("flux3.engine.httpx.get", lambda *a, **kw: pytest.fail("unexpected probe"))
    assert engine.is_loaded()
    engine._ready = False
    assert not engine.is_loaded()


def test_residency_probe_does_not_report_replaced_backend_as_loaded(engine, monkeypatch):
    def get(*args, **kwargs):
        engine._children = SimpleNamespace(alive=lambda: True, stop=lambda: None)
        return httpx.Response(200, json={"loaded": True}, request=httpx.Request("GET", args[0]))
    monkeypatch.setattr("flux3.engine.httpx.get", get)
    assert not engine.is_loaded()
