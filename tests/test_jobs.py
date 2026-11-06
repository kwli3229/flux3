import base64

import pytest
from PIL import Image

from flux3.constants import (
    JOB_POLL_INTERVAL_S,
    JOB_TTL_SECONDS,
    JOB_WAIT_SECONDS,
    MAX_QUEUED_JOBS,
)
from flux3.engine import EngineResult
from flux3.errors import RateLimitError, ServerError, error_body
from flux3.jobs import JobStore, image_payload
from tests.fake_engine import tiny_png_bytes


def test_job_constants():
    assert MAX_QUEUED_JOBS == 8
    assert JOB_TTL_SECONDS == 3600
    assert JOB_POLL_INTERVAL_S == 1.0
    assert JOB_WAIT_SECONDS == 1800


def test_rate_limit_error_envelope():
    exc = RateLimitError("queue is full")
    assert exc.status_code == 429
    assert exc.type == "rate_limit_error"
    body = error_body(exc)
    assert body["error"]["message"] == "queue is full"
    assert body["error"]["type"] == "rate_limit_error"
    assert body["error"]["param"] is None
    assert body["error"]["code"] is None


def _store(**kwargs) -> JobStore:
    seq = {"n": 0}

    def ids() -> str:
        seq["n"] += 1
        return f"job_{seq['n']}"

    return JobStore(id_factory=ids, **kwargs)


def test_enqueue_to_dict_queue_position():
    store = _store()
    a = store.enqueue(
        kind="generate",
        prompt="one",
        width=1024,
        height=1024,
        seed=1,
        steps=16,
        loras=(),
    )
    b = store.enqueue(
        kind="edit",
        prompt="two",
        width=None,
        height=None,
        seed=None,
        steps=16,
        loras=(),
        images=[Image.new("RGB", (8, 8), (0, 0, 255))],
    )
    da = store.to_dict(a)
    db = store.to_dict(b)
    assert da["id"] == "job_1"
    assert da["object"] == "job"
    assert da["kind"] == "generate"
    assert da["status"] == "queued"
    assert da["queue_position"] == 0
    assert da["result"] is None
    assert da["error"] is None
    assert db["kind"] == "edit"
    assert db["queue_position"] == 1
    assert isinstance(da["created"], int)


def test_enqueue_rejects_ninth_queued():
    store = _store()
    for i in range(8):
        store.enqueue(
            kind="generate",
            prompt=str(i),
            width=64,
            height=64,
            seed=None,
            steps=16,
            loras=(),
        )
    with pytest.raises(RateLimitError):
        store.enqueue(
            kind="generate",
            prompt="overflow",
            width=64,
            height=64,
            seed=None,
            steps=16,
            loras=(),
        )
    assert store.get("job_9") is None


def test_cancel_queued_drops_images():
    img = Image.new("RGB", (4, 4), (1, 2, 3))
    store = _store()
    job = store.enqueue(
        kind="edit",
        prompt="x",
        width=None,
        height=None,
        seed=None,
        steps=16,
        loras=(),
        images=[img],
    )
    cancelled = store.cancel(job.id)
    assert cancelled.status == "cancelled"
    assert cancelled.images is None
    body = store.to_dict(cancelled)
    assert body["status"] == "cancelled"
    assert body["queue_position"] is None
    with pytest.raises(ServerError) as exc:
        store.cancel(job.id)
    assert exc.value.status_code == 409
    assert exc.value.message == "job is not queued"


def test_cancel_unknown_is_404():
    store = _store()
    with pytest.raises(ServerError) as exc:
        store.cancel("job_missing")
    assert exc.value.status_code == 404
    assert exc.value.message == "job not found"


def test_get_unknown_is_none():
    assert _store().get("job_missing") is None


def test_expired_terminal_job_is_gone():
    now = [1000.0]
    store = JobStore(
        ttl_s=10,
        time_fn=lambda: now[0],
        id_factory=lambda: "job_ttl",
    )
    job = store.enqueue(
        kind="generate",
        prompt="x",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    store.cancel(job.id)
    assert store.get("job_ttl") is not None
    now[0] = 1011.0
    assert store.get("job_ttl") is None


def test_cancel_frees_queue_slot_and_shifts_position():
    store = _store()
    a = store.enqueue(
        kind="generate",
        prompt="a",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    b = store.enqueue(
        kind="generate",
        prompt="b",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    store.cancel(a.id)
    assert store.to_dict(b)["queue_position"] == 0
    for i in range(7):
        store.enqueue(
            kind="generate",
            prompt=str(i),
            width=64,
            height=64,
            seed=None,
            steps=16,
            loras=(),
        )
    with pytest.raises(RateLimitError) as exc:
        store.enqueue(
            kind="generate",
            prompt="overflow",
            width=64,
            height=64,
            seed=None,
            steps=16,
            loras=(),
        )
    assert exc.value.status_code == 429
    assert store.get(a.id) is not None
    assert store.get(a.id).status == "cancelled"
    assert store.get("job_10") is None


def test_image_payload_keys():
    png = tiny_png_bytes()
    payload = image_payload(
        EngineResult(png=png, revised_prompt="hi", width=1, height=1)
    )
    assert payload["output_format"] == "png"
    assert payload["size"] == "1x1"
    assert payload["data"][0]["revised_prompt"] == "hi"
    assert "b64_json" in payload["data"][0]
    assert base64.b64decode(payload["data"][0]["b64_json"]) == png
    assert isinstance(payload["created"], int)
