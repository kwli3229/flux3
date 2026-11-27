import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from flux3.access_log import AccessLogBuffer
from flux3.api import create_app
from tests.fake_engine import FakeEngine, LoadingEngine


def access_record(path="/health", status=200):
    return logging.LogRecord(
        "uvicorn.access", logging.INFO, "", 0,
        '%s - "%s %s HTTP/%s" %d',
        ("100.108.24.49:53119", "GET", path, "1.1", status), None,
    )


def test_access_log_formats_real_request_fields_and_bounds_history():
    buffer = AccessLogBuffer(max_lines=2)
    buffer.handle(access_record("/old"))
    record = access_record("/v1/jobs")
    buffer.handle(record)
    buffer.handle(access_record("/health", 503))
    assert buffer.snapshot() == [
        'INFO:     100.108.24.49:53119 - "GET /v1/jobs HTTP/1.1" 200 OK',
        'INFO:     100.108.24.49:53119 - "GET /health HTTP/1.1" 503 Service Unavailable',
    ]
    assert record.getMessage().endswith('HTTP/1.1" 200')
    assert "\x1b" not in "".join(buffer.snapshot())
    snapshot = buffer.snapshot()
    snapshot.clear()
    assert len(buffer.snapshot()) == 2


def test_access_log_omits_its_own_poll_and_keeps_single_bounded_lines():
    buffer = AccessLogBuffer()
    buffer.handle(access_record("/v1/logs"))
    buffer.handle(access_record("/v1/logs?unused=1"))
    buffer.handle(logging.LogRecord("uvicorn.access", logging.INFO, "", 0, "other", (), None))
    assert buffer.snapshot() == []
    buffer.handle(access_record("/path\r\nnext"))
    line, = buffer.snapshot()
    assert "\\r\\n" in line and "\r" not in line and "\n" not in line
    buffer.handle(access_record("/" + "x" * 5000))
    assert len(buffer.snapshot()[-1]) == 4096


def test_access_log_concurrent_requests_and_snapshots_are_bounded():
    buffer = AccessLogBuffer(max_lines=10)

    def capture(index):
        buffer.handle(access_record(f"/request/{index}"))
        assert len(buffer.snapshot()) <= 10

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(capture, range(100)))
    assert len(buffer.snapshot()) == 10


def test_access_log_endpoint_lifecycle_and_loading(monkeypatch):
    engine = LoadingEngine()
    logger = logging.getLogger("uvicorn.access")
    monkeypatch.setattr(logger, "level", logging.INFO)
    handlers = logger.handlers[:]
    with TestClient(create_app(engine)) as client:
        assert len(logger.handlers) == len(handlers) + 1
        response = client.get("/v1/logs")
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json() == {"lines": []}
        logger.handle(access_record("/v1/jobs"))
        logger.handle(access_record("/v1/logs"))
        assert client.get("/v1/logs").json() == {
            "lines": ['INFO:     100.108.24.49:53119 - "GET /v1/jobs HTTP/1.1" 200 OK'],
        }
    assert logger.handlers == handlers
    with TestClient(create_app(FakeEngine())) as client:
        assert client.get("/v1/logs").json() == {"lines": []}
    assert logger.handlers == handlers
