from flux3.errors import ServerError
from flux3.serve import run_serve


def test_serve_binds_tailscale_ip(monkeypatch):
    calls = {}

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            calls["host"] = host
            calls["port"] = port

    class StubEngine:
        def is_ready(self):
            return False

        def load(self):
            pass

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    run_serve(port=3333, engine=StubEngine())
    assert calls == {"host": "100.64.9.9", "port": 3333}


def test_serve_exits_without_tailscale(monkeypatch):
    def boom():
        raise ServerError("Tailscale has no IPv4 address; run `tailscale up`", status_code=503)

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", boom)
    try:
        run_serve(port=3333)
        assert False, "should have raised"
    except ServerError as exc:
        assert "Tailscale" in exc.message
