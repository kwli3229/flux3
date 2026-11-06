from flux3.constants import (
    JOB_POLL_INTERVAL_S,
    JOB_TTL_SECONDS,
    JOB_WAIT_SECONDS,
    MAX_QUEUED_JOBS,
)
from flux3.errors import RateLimitError, error_body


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
