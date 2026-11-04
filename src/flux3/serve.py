from __future__ import annotations

import threading

import uvicorn

from flux3.api import create_app
from flux3.engine import DiffusersEngine
from flux3.tailscale import tailscale_ipv4


def run_serve(*, port: int, engine=None) -> None:
    host = tailscale_ipv4()
    engine = engine or DiffusersEngine()
    app = create_app(engine)
    threading.Thread(target=engine.load, daemon=True).start()
    uvicorn.run(app, host=host, port=port)
