from __future__ import annotations

import os
import threading

import uvicorn

from flux3.api import create_app
from flux3.engine import GGUFEngine
from flux3.stack import INKLING_BASALT_STACK
from flux3.tailscale import tailscale_ipv4

DEFAULT_STACK = INKLING_BASALT_STACK


def run_serve(*, port: int, engine=None, stack: str | None = None) -> None:
    host = tailscale_ipv4()
    stack_id = stack or os.environ.get("FLUX3_STACK") or DEFAULT_STACK
    engine = engine or GGUFEngine()
    app = create_app(engine)
    loading = app.state.jobs.reserve_engine()
    loading.__enter__()

    def _load() -> None:
        try:
            engine.load(stack_id)
        except Exception:
            import logging

            logging.exception("engine load failed")
            os._exit(1)
        finally:
            loading.__exit__(None, None, None)

    threading.Thread(target=_load, daemon=True).start()
    uvicorn.run(app, host=host, port=port)
