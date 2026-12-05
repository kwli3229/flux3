from flux3.errors import ServerError
from flux3.serve import run_serve


def test_serve_binds_tailscale_ip_and_loads_default(monkeypatch):
    import threading

    calls = {}
    loaded = threading.Event()

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            calls["host"] = host
            calls["port"] = port
            assert loaded.wait(timeout=2)

    class StubEngine:
        def is_ready(self):
            return False

        def load(self, stack_id=None):
            calls["stack_id"] = stack_id
            loaded.set()

    monkeypatch.delenv("FLUX3_STACK", raising=False)
    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    run_serve(port=3333, engine=StubEngine())
    assert calls == {"host": "100.64.9.9", "port": 3333, "stack_id": "inkling-2-mini-uncensored-nvfp4-basalt"}


def test_serve_exits_without_tailscale(monkeypatch):
    def boom():
        raise ServerError("Tailscale has no IPv4 address; run `tailscale up`", status_code=503)

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", boom)
    try:
        run_serve(port=3333)
        assert False, "should have raised"
    except ServerError as exc:
        assert "Tailscale" in exc.message


def test_serve_load_uses_stack_arg(monkeypatch):
    import threading

    calls = {}
    loaded = threading.Event()

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            assert loaded.wait(timeout=2)

    class StubEngine:
        def is_ready(self):
            return False

        def load(self, stack_id=None):
            calls["stack_id"] = stack_id
            loaded.set()

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    monkeypatch.delenv("FLUX3_STACK", raising=False)
    run_serve(port=3333, engine=StubEngine(), stack="flux-3-klein")
    assert calls["stack_id"] == "flux-3-klein"


def test_serve_load_uses_env_when_stack_omitted(monkeypatch):
    import threading

    calls = {}
    loaded = threading.Event()

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            assert loaded.wait(timeout=2)

    class StubEngine:
        def is_ready(self):
            return False

        def load(self, stack_id=None):
            calls["stack_id"] = stack_id
            loaded.set()

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    monkeypatch.setenv("FLUX3_STACK", "from-env")
    run_serve(port=3333, engine=StubEngine())
    assert calls["stack_id"] == "from-env"
