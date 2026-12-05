"""Stack selection must be serialized with rendering, including direct operations."""
import asyncio
import threading
import time

import pytest
from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.errors import ServerError
from flux3.jobs import JobStore
from flux3.maya_chat import MayaChatResponse
from tests.fake_engine import FakeEngine

KLEIN = "flux-3-klein"
SDXL = "cyberrealistic-xl-v10-dmd2"
VIDEO = "10eros-max-turbo-beta7"


def wait_done(job):
    deadline = time.monotonic() + 3
    while job.status in {"queued", "running"} and time.monotonic() < deadline:
        time.sleep(0.005)
    assert job.status not in {"queued", "running"}


def enqueue(store, stack, prompt="test"):
    return store.enqueue(kind="generate", prompt=prompt, width=64, height=64,
                         seed=1, steps=4, stack=stack)


def test_fifo_reuses_stack_and_keeps_it_resident():
    class Engine(FakeEngine):
        def __init__(self):
            super().__init__()
            self.entered = threading.Event()
            self.release = threading.Event()
            self.rendered = []

        def generate(self, prompt, **kwargs):
            self.rendered.append((prompt, self.stack_id))
            if prompt == "first":
                self.entered.set()
                assert self.release.wait(3)
            return super().generate(prompt, **kwargs)

    engine = Engine()
    store = JobStore()
    store.start_worker(engine)
    try:
        first = enqueue(store, KLEIN, "first")
        assert engine.entered.wait(2)
        jobs = [enqueue(store, KLEIN, "second"), enqueue(store, SDXL, "third"),
                enqueue(store, SDXL, "fourth")]
        with pytest.raises(ServerError) as error:
            store.switch_stack(VIDEO)
        assert error.value.status_code == 409
        assert engine.switch_calls == []
        assert all(job.status == "queued" for job in jobs)
        engine.release.set()
        wait_done(jobs[-1])
        assert all(job.status == "succeeded" for job in [first, *jobs])
        assert engine.rendered == [("first", KLEIN), ("second", KLEIN),
                                   ("third", SDXL), ("fourth", SDXL)]
        assert engine.switch_calls == [SDXL]
        assert engine.stack_id == SDXL and engine.is_ready()
        last = enqueue(store, SDXL, "after idle")
        wait_done(last)
        assert engine.switch_calls == [SDXL]
    finally:
        engine.release.set()
        store.stop()


def test_ask_batch_runs_between_renders(monkeypatch):
    inkling = "inkling-2-mini-uncensored-nvfp4-basalt"
    entered = threading.Event()
    release = threading.Event()
    order = []

    class Engine(FakeEngine):
        def generate(self, prompt, **kwargs):
            order.append(prompt)
            if prompt == "first":
                entered.set()
                assert release.wait(5)
            return super().generate(prompt, **kwargs)

        def chat_backend(self):
            assert self.stack_id == inkling
            return self.stack, "http://localhost"

    async def reply(self, scope, receive, send):
        order.append("Ask")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"answer"})

    monkeypatch.setattr(MayaChatResponse, "_relay", reply)
    engine = Engine()
    store = JobStore()
    app = create_app(engine, store)
    token_ready = threading.Event()
    tokens = []
    disconnect = asyncio.Event()

    async def hold_ask_batch():
        async def receive():
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(event):
            if event["type"] == "http.response.start":
                assert event["status"] == 200
            elif event.get("body"):
                tokens.append(event["body"].decode().strip())
                token_ready.set()

        await app({
            "type": "http", "method": "POST", "path": "/v1/studio/ask/next",
            "headers": [], "query_string": b"", "scheme": "http", "root_path": "",
        }, receive, send)

    with TestClient(app) as client:
        enqueue(store, KLEIN, "first")
        try:
            assert entered.wait(2)
            second = enqueue(store, SDXL, "second")
            third = enqueue(store, KLEIN, "third")
            reservation = client.portal.start_task_soon(hold_ask_batch)
            try:
                deadline = time.monotonic() + 2
                while not store._next_chat and time.monotonic() < deadline:
                    time.sleep(0.005)
                assert store._next_chat
                assert order == ["first"]
                release.set()
                assert token_ready.wait(2)
                payload = {"model": inkling, "messages": [{"role": "user", "content": "hello"}]}
                assert client.post("/v1/chat/completions", json=payload).status_code == 409
                for _ in range(2):
                    response = client.post("/v1/chat/completions", json=payload,
                                           headers={"X-Flux3-Ask-Batch": tokens[0]})
                    assert response.status_code == 200
                    assert response.text == "answer"
                    assert second.status == third.status == "queued"
            finally:
                client.portal.call(disconnect.set)
                reservation.result(timeout=3)
        finally:
            release.set()
        wait_done(third)
        assert order == ["first", "Ask", "Ask", "second", "third"]
        assert engine.switch_calls == [inkling, SDXL, KLEIN]


def test_failed_stack_load_fails_only_its_job():
    class Engine(FakeEngine):
        def switch(self, stack_id):
            if stack_id == SDXL:
                raise ServerError("load failed")
            super().switch(stack_id)

    engine = Engine()
    store = JobStore()
    failed = enqueue(store, SDXL)
    good = enqueue(store, KLEIN)
    store.start_worker(engine)
    try:
        wait_done(good)
        assert failed.status == "failed"
        assert "load failed" in str(failed.error)
        assert good.status == "succeeded"
    finally:
        store.stop()


def test_reservation_holds_jobs_until_direct_operation_finishes():
    engine = FakeEngine()
    store = JobStore()
    store.start_worker(engine)
    try:
        with store.reserve_engine():
            job = enqueue(store, SDXL)
            assert job.status == "queued"
            assert engine.switch_calls == []
            with pytest.raises(ServerError):
                store.switch_stack(VIDEO)
        wait_done(job)
        assert job.status == "succeeded"
        assert engine.switch_calls == [SDXL]
    finally:
        store.stop()


def test_requested_video_stack_defaults_are_captured_while_another_is_loaded():
    engine = FakeEngine()
    store = JobStore()
    with TestClient(create_app(engine, store)) as client:
        with store.reserve_engine():
            response = client.post("/v1/videos/generations", json={"prompt": "fox", "model": VIDEO})
            assert response.status_code == 202
            job = store.get(response.json()["id"])
            assert job.stack == VIDEO
            assert job.refiner_steps == 1
            assert job.refiner == "mmh3"
            assert job.width == 1920 and job.height == 1088
            assert engine.stack_id == KLEIN
            wrong_family = client.post("/v1/jobs/images/generations", json={"prompt": "fox", "model": VIDEO})
            assert wrong_family.status_code == 400
        wait_done(job)
        assert job.status == "succeeded"
        assert engine.video_calls[0]["refiner_steps"] == 1
        assert engine.switch_calls == [VIDEO]


@pytest.mark.parametrize("model", ["", "missing-stack", 123, True])
def test_invalid_target_is_rejected_before_queueing(model):
    engine = FakeEngine()
    with TestClient(create_app(engine)) as client:
        response = client.post("/v1/jobs/images/generations", json={"prompt": "fox", "model": model})
        assert response.status_code == 400
        assert response.json()["error"]["param"] == "model"
        assert engine.switch_calls == []
