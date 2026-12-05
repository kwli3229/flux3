import base64
import time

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
from flux3.filenames import filename_stem
from flux3.jobs import JobStore, image_payload
from tests.fake_engine import BlockingEngine, BoomEngine, FakeEngine, tiny_png_bytes


def test_job_constants():
    assert MAX_QUEUED_JOBS == 8
    assert JOB_TTL_SECONDS == 86400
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
    assert da["stack"] == ""
    assert da["seed"] == 1
    assert da["status"] == "queued"
    assert da["queue_position"] == 0
    assert da["result"] is None
    assert da["error"] is None
    assert db["kind"] == "edit"
    assert db["queue_position"] == 1
    assert isinstance(da["created"], int)
    assert da["filename_stem"] == filename_stem(da["id"], da["created"])
    assert db["filename_stem"] == filename_stem(db["id"], db["created"])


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


@pytest.mark.parametrize(("setting", "seconds"), [(None, 1), ("2.5", 2.5), ("0", 0)])
def test_cancelled_job_disappears_from_list_after_cooldown(monkeypatch, setting, seconds):
    if setting is None:
        monkeypatch.delenv("FLUX3_CANCEL_COOLDOWN_SECONDS", raising=False)
    else:
        monkeypatch.setenv("FLUX3_CANCEL_COOLDOWN_SECONDS", setting)
    now = [1000.0]
    store = _store(time_fn=lambda: now[0])
    params = dict(kind="generate", prompt="x", width=64, height=64, seed=None, steps=16, loras=())
    cancelled = store.enqueue(**params)
    queued = store.enqueue(**params)
    store.cancel(cancelled.id)
    if seconds:
        now[0] += seconds - 0.125
        assert cancelled in store.list_jobs()
    now[0] = 1000.0 + seconds
    assert store.list_jobs() == [queued]
    assert store.get(cancelled.id).status == "cancelled"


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


def _wait(store: JobStore, job_id: str, status: str, timeout: float = 2.0):
    deadline = time.monotonic() + timeout
    body = None
    while time.monotonic() < deadline:
        job = store.get(job_id)
        if job is not None and job.status == status:
            return job
        time.sleep(0.01)
        body = None if job is None else job.status
    raise AssertionError(f"{job_id} did not reach {status}: {body}")


def test_worker_runs_generate_fifo_then_edit():
    engine = FakeEngine()
    store = _store()
    store.start_worker(engine)
    try:
        a = store.enqueue(
            kind="generate",
            prompt="first",
            width=64,
            height=64,
            seed=1,
            steps=16,
            loras=(),
        )
        b = store.enqueue(
            kind="edit",
            prompt="second",
            width=None,
            height=None,
            seed=None,
            steps=16,
            loras=(),
            images=[Image.new("RGB", (8, 8), (0, 255, 0))],
        )
        ja = _wait(store, a.id, "succeeded")
        jb = _wait(store, b.id, "succeeded")
        assert ja.result["data"][0]["revised_prompt"] == "upsampled: first"
        assert jb.result["data"][0]["revised_prompt"] == "upsampled: second"
        assert engine.generate_calls[0]["prompt"] == "first"
        assert engine.edit_calls[0]["prompt"] == "second"
        assert b.images is None
    finally:
        store.stop()


def test_worker_records_flux3_error():
    store = _store()
    store.start_worker(BoomEngine())
    try:
        job = store.enqueue(
            kind="generate",
            prompt="x",
            width=64,
            height=64,
            seed=None,
            steps=16,
            loras=(),
        )
        failed = _wait(store, job.id, "failed")
        assert failed.error["message"] == "pipeline crashed"
        assert failed.error["type"] == "server_error"
        assert store.to_dict(failed)["queue_position"] is None
    finally:
        store.stop()


def test_running_does_not_count_toward_cap():
    engine = BlockingEngine()
    store = _store()
    store.start_worker(engine)
    try:
        running = store.enqueue(
            kind="generate",
            prompt="run",
            width=64,
            height=64,
            seed=None,
            steps=16,
            loras=(),
        )
        assert engine.entered.wait(2)
        for i in range(8):
            store.enqueue(
                kind="generate",
                prompt=f"q{i}",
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
        got = store.get(running.id)
        assert got is not None
        assert got.status == "running"
        engine.release.set()
        _wait(store, running.id, "succeeded")
    finally:
        store.stop()


def test_list_jobs_newest_first_no_result_bytes():
    now = [1000.0]
    seq = {"n": 0}

    def ids() -> str:
        seq["n"] += 1
        return f"job_{seq['n']}"

    store = JobStore(id_factory=ids, time_fn=lambda: now[0])
    store.enqueue(
        kind="generate",
        prompt="old",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    now[0] = 1001.0
    store.enqueue(
        kind="edit",
        prompt="new",
        width=None,
        height=None,
        seed=None,
        steps=16,
        loras=(),
        images=[Image.new("RGB", (4, 4), (1, 2, 3))],
    )
    items = [store.to_list_item(j) for j in store.list_jobs()]
    assert [i["prompt"] for i in items] == ["new", "old"]
    assert items[0]["id"] == "job_2"
    assert items[0]["kind"] == "edit"
    assert items[0]["result"] is None
    assert items[0]["error"] is None
    assert "b64_json" not in str(items)
    assert items[1]["queue_position"] == 0
    assert items[0]["queue_position"] == 1
    job = store.get("job_2")
    job.result = {"data": [{"b64_json": "QUFB"}]}
    item = store.to_list_item(job)
    assert item["result"] is None
    assert item["prompt"] == "new"
    assert "b64_json" not in str(item)
    detail = store.to_dict(job)
    assert "prompt" not in detail
    assert detail["result"]["data"][0]["b64_json"] == "QUFB"


def test_list_item_revised_prompt_succeeded_only():
    store = JobStore()
    job = store.enqueue(
        kind="generate",
        prompt="fox",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    item = store.to_list_item(job)
    assert item["prompt"] == "fox"
    assert item["revised_prompt"] is None
    assert item["result"] is None

    job.status = "succeeded"
    job.result = image_payload(
        EngineResult(png=tiny_png_bytes(), revised_prompt="upsampled fox", width=64, height=64),
        created=job.created,
    )
    item = store.to_list_item(job)
    assert item["revised_prompt"] == "upsampled fox"
    assert item["result"] is None
    assert "b64_json" not in str(item)

    job.status = "succeeded"
    job.result = {"data": [{"b64_json": "QUFB"}]}
    item = store.to_list_item(job)
    assert item["revised_prompt"] is None

    job.status = "failed"
    job.error = {"message": "boom"}
    item = store.to_list_item(job)
    assert item["revised_prompt"] is None
    assert item["result"] is None


def test_video_job_succeeds_without_jpeg():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    store = _store()
    store.start_worker(engine)
    try:
        job = store.enqueue(
            kind="video",
            prompt="fox",
            width=864,
            height=480,
            seed=None,
            steps=4,
            loras=(),
            frames=226,
        )
        got = _wait(store, job.id, "succeeded")
        assert got.status == "succeeded"
        assert got.result["output_format"] == "mp4"
        assert got.result["mime_type"] == "video/mp4"
        assert got.result["size"] == "1312x736"
        assert got.result["frame_count"] == 226
        assert engine.video_calls[0]["frames"] == 226
        raw = base64.b64decode(got.result["data"][0]["b64_json"])
        assert raw == b"webm-fixture"
        assert got.result["poster_b64"]
    finally:
        store.stop()

