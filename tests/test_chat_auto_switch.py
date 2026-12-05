import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.errors import ServerError
from flux3.jobs import JobStore
from tests.fake_engine import FakeEngine
from tests.test_stack_queue import enqueue, SDXL

AsyncClient = httpx.AsyncClient
MODEL = "inkling-2-mini-ud-q4-xl-maya"
OTHER = "qwen4-35b-a3b-uncensored-nvfp4-basalt"
CHAT = "/v1/chat/completions"
PAYLOAD = {"model": MODEL, "messages": [{"role": "user", "content": "Hello"}]}


class ChatEngine(FakeEngine):
    def chat_backend(self):
        return self.stack, "http://chat.test"


@pytest.fixture
def chat(monkeypatch):
    engine = ChatEngine()
    original = httpx.AsyncClient

    def backend(request):
        payload = json.loads(request.content)
        if payload["stream"]:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=(
                'data: {"model":"private","choices":[]}\n\ndata: [DONE]\n\n'
            ))
        return httpx.Response(200, json={"choices": []})

    monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(backend),
    ))
    with TestClient(create_app(engine)) as client:
        yield client, engine


@pytest.mark.parametrize("stream", [False, True])
def test_idle_switch_and_already_loaded(chat, stream):
    client, engine = chat
    for _ in range(2):
        result = client.post(CHAT, json={**PAYLOAD, "stream": stream})
        assert result.status_code == 200
        if stream:
            assert result.text.endswith("data: [DONE]\n\n")
            assert MODEL in result.text
        else:
            assert result.json()["model"] == MODEL
    assert engine.switch_calls == [MODEL]
    assert client.post(CHAT, json={**PAYLOAD, "model": OTHER}).status_code == 200
    assert engine.switch_calls == [MODEL, OTHER]
    assert client.post(CHAT, json={"messages": PAYLOAD["messages"]}).json()["model"] == OTHER


@pytest.mark.parametrize("model", ["unknown", "flux-3-klein", None, [], ""])
def test_invalid_target_does_not_switch(chat, model):
    client, engine = chat
    result = client.post(CHAT, json={**PAYLOAD, "model": model})
    assert result.status_code == 400
    assert result.json()["error"]["param"] == "model"
    assert not engine.switch_calls


def test_invalid_payload_does_not_switch(chat):
    client, engine = chat
    assert client.post(CHAT, json={**PAYLOAD, "messages": []}).status_code == 400
    assert not engine.switch_calls


def test_switch_failure_releases_reservation(chat, monkeypatch):
    client, engine = chat
    switch = engine.switch

    def fail(_):
        raise RuntimeError("loader failed")

    monkeypatch.setattr(engine, "switch", fail)
    result = client.post(CHAT, json=PAYLOAD)
    assert result.status_code == 503
    monkeypatch.setattr(engine, "switch", switch)
    assert client.post(CHAT, json=PAYLOAD).status_code == 200


@pytest.mark.parametrize("busy", ["engine", "chat", "queued", "running", "next"])
def test_busy_admission_never_switches(busy):
    async def run():
        store = JobStore()
        engine = ChatEngine()
        store._engine = engine
        if busy == "engine":
            store._engine_reserved = True
        elif busy == "chat":
            store._chat_requests = 1
        elif busy == "next":
            store._next_chat = True
        else:
            job = enqueue(store, SDXL)
            if busy == "running":
                assert store._take() is job
        with pytest.raises(ServerError) as error:
            async with store.reserve_chat_backend(MODEL):
                pytest.fail("busy request admitted")
        assert error.value.status_code == 409
        assert not engine.switch_calls
    asyncio.run(run())


def test_switch_and_stream_pin_backend(chat, monkeypatch):
    client, engine = chat
    loading = threading.Event()
    loaded = threading.Event()
    streaming = threading.Event()
    finish = threading.Event()
    switch = engine.switch

    def slow_switch(model):
        loading.set()
        assert loaded.wait(5)
        switch(model)

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            streaming.set()
            yield b'data: {"choices":[]}\n\n'
            while not finish.is_set():
                await asyncio.sleep(0.01)
            yield b'data: [DONE]\n\n'

    monkeypatch.setattr(engine, "switch", slow_switch)
    original = AsyncClient
    monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: original(
        **kw, transport=httpx.MockTransport(lambda request: httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Stream(),
        )),
    ))
    with ThreadPoolExecutor() as pool:
        first = pool.submit(client.post, CHAT, json={**PAYLOAD, "stream": True})
        try:
            assert loading.wait(5)
            assert client.post(CHAT, json={**PAYLOAD, "model": OTHER}).status_code == 409
            assert client.post("/v1/stacks/load", json={"id": OTHER}).status_code == 409
            loaded.set()
            assert streaming.wait(5)
            assert client.post(CHAT, json={**PAYLOAD, "model": OTHER}).status_code == 409
            assert client.post("/v1/stacks/load", json={"id": OTHER}).status_code == 409
        finally:
            loaded.set()
            finish.set()
        assert first.result(timeout=5).status_code == 200
    assert engine.switch_calls == [MODEL]
    assert client.post(CHAT, json={**PAYLOAD, "model": OTHER, "stream": True}).status_code == 200


def test_cancelled_load_keeps_reservation_until_thread_finishes():
    async def run():
        store = JobStore()
        engine = ChatEngine()
        store._engine = engine
        loading = threading.Event()
        finish = threading.Event()
        switch = engine.switch

        def slow_switch(model):
            loading.set()
            assert finish.wait(5)
            switch(model)

        engine.switch = slow_switch

        async def request():
            async with store.reserve_chat_backend(MODEL):
                pytest.fail("cancelled request admitted")

        task = asyncio.create_task(request())
        try:
            assert await asyncio.to_thread(loading.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            with pytest.raises(ServerError):
                with store.reserve_engine():
                    pass
        finally:
            finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        with store.reserve_engine():
            pass
        assert store._chat_requests == 0
    asyncio.run(run())


def test_disconnect_releases_auto_switched_backend_and_queued_work(monkeypatch):
    from contextlib import asynccontextmanager
    from flux3.maya_chat import MayaChatResponse

    async def run():
        store = JobStore()
        engine = ChatEngine()
        store._engine = engine
        entered = asyncio.Event()
        closed = asyncio.Event()

        async def backend(request):
            entered.set()
            try:
                await asyncio.Future()
            finally:
                closed.set()

        monkeypatch.setattr("flux3.maya_chat.httpx.AsyncClient", lambda **kw: AsyncClient(
            **kw, transport=httpx.MockTransport(backend),
        ))

        @asynccontextmanager
        async def guard():
            async with store.reserve_chat_backend(MODEL) as (_, url):
                yield url

        async def receive():
            await entered.wait()
            job = enqueue(store, SDXL)
            assert job.status == "queued"
            assert store._chat_requests == 1
            with pytest.raises(ServerError):
                async with store.reserve_chat_backend(MODEL):
                    pass
            return {"type": "http.disconnect"}

        async def send(message):
            pytest.fail(f"unexpected response: {message}")

        response = MayaChatResponse("", {**PAYLOAD, "stream": True}, backend_guard=guard())
        await asyncio.wait_for(response({}, receive, send), 2)
        assert closed.is_set()
        assert store._chat_requests == 0
        assert not store._engine_reserved
        assert store._take().status == "running"
        assert engine.switch_calls == [MODEL]
    asyncio.run(run())


def test_explicit_model_loads_when_engine_not_ready(chat, monkeypatch):
    client, engine = chat
    ready = False
    switch = engine.switch
    monkeypatch.setattr(engine, "is_ready", lambda: ready)

    def load(model):
        nonlocal ready
        switch(model)
        ready = True

    monkeypatch.setattr(engine, "switch", load)
    assert client.post(CHAT, json={"messages": PAYLOAD["messages"]}).status_code == 503
    assert not engine.switch_calls
    assert client.post(CHAT, json=PAYLOAD).status_code == 200
    assert engine.switch_calls == [MODEL]
