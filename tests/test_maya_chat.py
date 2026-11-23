import asyncio
import base64
import json
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.engine import GGUFEngine
from flux3.maya_chat import MayaChatResponse
from flux3.stack import load_stack
from tests.fake_engine import FakeEngine, tiny_png_bytes

AsyncClient = httpx.AsyncClient
MODEL = "inkling-2-mini-ud-q4-xl-maya"
CHAT = "/v1/chat/completions"
PAYLOAD = {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}


@pytest.fixture
def maya(monkeypatch):
    engine = GGUFEngine()
    children = Mock(maya_url="http://127.0.0.1:12345")
    children.alive.return_value = True
    monkeypatch.setattr("flux3.engine.start_maya", Mock(return_value=children))
    original = httpx.AsyncClient
    requests = []

    def backend(request):
        assert request.url == children.maya_url + CHAT
        payload = json.loads(request.content)
        requests.append(payload)
        if payload["stream"]:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
                'data: {"model":"private","choices":[]}\n\ndata: [DONE]\n\n'
            ))
        return httpx.Response(200, json={"model": "private", "choices": []})

    monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(backend),
    ))
    with TestClient(create_app(engine)) as client:
        assert client.post("/v1/stacks/load", json={"id": MODEL}).status_code == 200
        yield client, engine, children, requests
    children.stop.assert_called_once()


def test_chat_json_image_and_sse(maya):
    client, _, _, forwarded = maya
    assert client.get("/health").json()["input_modalities"] == ["text", "image"]
    assert client.post(CHAT, json=PAYLOAD).json()["model"] == MODEL
    url = "data:image/png;base64," + base64.b64encode(tiny_png_bytes()).decode()
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe it"},
    ]}]
    assert client.post(CHAT, json={**PAYLOAD, "messages": messages}).status_code == 200
    assert forwarded[-1]["messages"] == messages
    response = client.post(CHAT, json={**PAYLOAD, "stream": True, "max_completion_tokens": 16})
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/event-stream"
    assert json.loads(response.text.splitlines()[0][6:])["model"] == MODEL
    assert response.text.endswith("data: [DONE]\n\n")
    assert forwarded[-1]["max_tokens"] == 16


@pytest.mark.parametrize("url", ["https://example.test/image.png", "file:///tmp/image.png", "data:image/png;base64,A"])
def test_chat_rejects_invalid_image_before_proxy(maya, url):
    client, _, _, forwarded = maya
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
    result = client.post(CHAT, json={**PAYLOAD, "messages": messages})
    assert result.status_code == 400
    assert not forwarded


def test_unsupported_operations_and_switch_cleanup(maya, monkeypatch):
    client, engine, maya_children, _ = maya
    for path in ("/v1/images/generations", "/v1/images/edits", "/v1/images/captions", "/v1/videos/generations"):
        result = client.post(path, json={})
        assert result.status_code == 400
        assert "chat completions only" in result.json()["error"]["message"]
    old = Mock()
    monkeypatch.setattr("flux3.engine.download_weights", Mock())
    monkeypatch.setattr("flux3.engine.start_children", Mock(return_value=old))
    monkeypatch.setattr("flux3.engine.load_system_prompts", Mock())
    assert client.post("/v1/stacks/load", json={"id": "flux-3-klein"}).status_code == 200
    maya_children.stop.assert_called_once()
    assert engine.stack == load_stack("flux-3-klein")
    assert client.post(CHAT, json=PAYLOAD).status_code == 400


def test_chat_requires_a_maya_stack():
    with TestClient(create_app(FakeEngine())) as client:
        assert client.post(CHAT, json=PAYLOAD).status_code == 400


@pytest.mark.parametrize(("upstream_status", "expected"), [(400, 400), (500, 502), (None, 504)])
def test_backend_error_mapping(maya, monkeypatch, upstream_status, expected):
    client, _, _, _ = maya

    def backend(request):
        if upstream_status is None:
            raise httpx.ReadTimeout("backend timed out")
        return httpx.Response(upstream_status, json={"error": {"message": "rejected"}})

    # Override the fixture transport for this request.
    monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: AsyncClient(
        **kw, transport=httpx.MockTransport(backend),
    ))
    response = client.post(CHAT, json=PAYLOAD)
    assert response.status_code == expected
    assert response.json()["error"]["message"]


def test_disconnected_client_cancels_backend_prefill(monkeypatch):
    async def run():
        entered = asyncio.Event()
        closed = asyncio.Event()
        transport = httpx.AsyncClient

        async def backend(request):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                closed.set()

        monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: transport(
            **kw, transport=httpx.MockTransport(backend),
        ))

        async def receive():
            await entered.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pytest.fail(f"unexpected response: {message}")

        await asyncio.wait_for(MayaChatResponse("http://localhost", PAYLOAD)({}, receive, send), 1)
        assert closed.is_set()

    asyncio.run(run())
