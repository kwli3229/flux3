from contextlib import ExitStack

import pytest

from flux3.errors import RateLimitError, ServerError
from flux3.jobs import JobStore
from tests.fake_engine import FakeEngine
from tests.test_stack_queue import enqueue, wait_done, SDXL


def test_eight_chats_hold_backend_and_ninth_is_rate_limited():
    store = JobStore()
    engine = FakeEngine()
    store.start_worker(engine)
    try:
        with ExitStack() as requests:
            for _ in range(8):
                requests.enter_context(store.reserve_chat())
            with pytest.raises(RateLimitError) as error:
                with store.reserve_chat():
                    pass
            assert error.value.status_code == 429
            with pytest.raises(ServerError):
                store.switch_stack(SDXL)
            job = enqueue(store, SDXL)
            assert job.status == "queued"
            assert engine.switch_calls == []
        wait_done(job)
        assert job.status == "succeeded"
        assert engine.switch_calls == [SDXL]
    finally:
        store.stop()


def test_queued_render_prevents_chat_starvation_and_exception_releases_slot():
    store = JobStore()
    with pytest.raises(ValueError):
        with store.reserve_chat():
            raise ValueError("client disconnected")
    with store.reserve_engine():
        with pytest.raises(ServerError):
            with store.reserve_chat():
                pass
    with store.reserve_chat():
        enqueue(store, SDXL)
        with pytest.raises(ServerError) as error:
            with store.reserve_chat():
                pass
        assert error.value.status_code == 409
