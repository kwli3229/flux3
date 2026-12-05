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


def test_long_chat_history_is_forwarded(maya):
    client, _, _, forwarded = maya
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "Brief turn"}
        for i in range(257)
    ]
    response = client.post(CHAT, json={**PAYLOAD, "messages": messages})
    assert response.status_code == 200
    assert forwarded[-1]["messages"] == messages


@pytest.mark.parametrize("messages", [[], None, "hello", {}])
def test_invalid_message_container(maya, messages):
    client, _, _, forwarded = maya
    response = client.post(CHAT, json={**PAYLOAD, "messages": messages})
    assert response.status_code == 400
    assert not forwarded


TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"item":"red"}'}}
RESULT = {"role": "tool", "tool_call_id": CALL["id"], "content": "red circle"}


@pytest.mark.parametrize("stream", [False, True])
def test_function_round_trip(maya, monkeypatch, stream):
    client, _, _, forwarded = maya
    assistant = {"role": "assistant", "content": None, "tool_calls": [CALL]}
    deltas = [
        {"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                        "function": {"name": "lookup", "arguments": '{"item":'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": '"red"}'}}]},
        {},
    ]

    class FragmentedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for delta, finish in zip(deltas, (None, None, "tool_calls")):
                event = json.dumps({"model": "private", "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish},
                ]}).encode()
                yield b"da"
                yield b"ta: " + event[:21]
                yield event[21:] + b"\n\n"
            yield b"data: [DONE]\n\n"

    def backend(request):
        body = json.loads(request.content)
        forwarded.append(body)
        if body["messages"][-1]["role"] == "tool":
            return httpx.Response(200, json={"choices": [{"message": {"content": "It is a red circle."}}]})
        if body["stream"]:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=FragmentedStream())
        return httpx.Response(200, json={"model": "private", "choices": [
            {"message": assistant, "finish_reason": "tool_calls"},
        ]})

    monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: AsyncClient(
        **kw, transport=httpx.MockTransport(backend),
    ))
    choice = {"type": "function", "function": {"name": "lookup"}}
    first = client.post(CHAT, json={**PAYLOAD, "tools": [TOOL], "tool_choice": choice, "stream": stream})
    assert first.status_code == 200
    assert forwarded[-1]["tools"] == [TOOL]
    assert forwarded[-1]["tool_choice"] == choice
    if stream:
        lines = [line[6:] for line in first.text.splitlines() if line.startswith("data: ")]
        assert lines[-1] == "[DONE]"
        chunks = [json.loads(line) for line in lines[:-1]]
        assert all(chunk["model"] == MODEL for chunk in chunks)
        choices = [chunk["choices"][0] for chunk in chunks]
        assert [choice["delta"] for choice in choices] == deltas
        assert choices[-1]["finish_reason"] == "tool_calls"
        call, fragment = [choice["delta"]["tool_calls"][0] for choice in choices[:2]]
        call.pop("index")
        call["function"]["arguments"] += fragment["function"]["arguments"]
        assistant = {"role": "assistant", "tool_calls": [call]}
    else:
        assert first.json()["model"] == MODEL
        assert first.json()["choices"][0]["finish_reason"] == "tool_calls"
        assistant = first.json()["choices"][0]["message"]
    messages = [*PAYLOAD["messages"], assistant, RESULT]
    second = client.post(CHAT, json={**PAYLOAD, "messages": messages, "tools": [TOOL], "tool_choice": "none"})
    assert second.status_code == 200
    assert second.json()["choices"][0]["message"]["content"] == "It is a red circle."
    assert forwarded[-1]["messages"] == messages
    assert forwarded[-1]["tool_choice"] == "none"


@pytest.mark.parametrize(("fields", "param"), [
    ({"tools": [{"type": "web_search"}]}, "tools"),
    ({"tools": {"type": "function"}}, "tools"),
    ({"tools": [TOOL, TOOL]}, "tools"),
    ({"tools": [{"type": "function", "function": {"name": "lookup", "strict": True}}]}, "tools"),
    ({"tool_choice": "required"}, "tool_choice"),
    ({"tools": [TOOL], "tool_choice": {"type": "function", "function": {"name": "other"}}}, "tool_choice"),
    ({"messages": [RESULT]}, "messages"),
    ({"messages": [{"role": "assistant", "tool_calls": [CALL]}]}, "messages"),
    ({"messages": [{"role": "assistant", "tool_calls": [{**CALL, "function": {"name": "lookup", "arguments": "[]"}}]}, RESULT]}, "messages"),
    ({"messages": [{"role": "assistant", "tool_calls": [CALL]}, {**RESULT, "tool_call_id": "other"}]}, "messages"),
    ({"strata_mcp": True}, "strata_mcp"),
])
def test_reject_invalid_tools_before_proxy(maya, fields, param):
    client, _, _, forwarded = maya
    response = client.post(CHAT, json={**PAYLOAD, **fields})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == param
    assert not forwarded


@pytest.mark.parametrize("url", ["https://example.test/image.png", "file:///tmp/image.png", "data:image/png;base64,A"])
def test_chat_rejects_invalid_image_before_proxy(maya, url):
    client, _, _, forwarded = maya
    messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]
    result = client.post(CHAT, json={**PAYLOAD, "messages": messages})
    assert result.status_code == 400
    assert not forwarded


def test_unsupported_operations_and_switch_cleanup(maya, monkeypatch):
    client, engine, maya_children, _ = maya
    for path in ("/v1/jobs/images/generations", "/v1/jobs/images/edits", "/v1/images/captions", "/v1/videos/generations"):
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
    assert client.post(CHAT, json={"messages": PAYLOAD["messages"]}).status_code == 400


def test_chat_requires_a_maya_stack():
    with TestClient(create_app(FakeEngine())) as client:
        assert client.post(CHAT, json={"messages": PAYLOAD["messages"]}).status_code == 400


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
