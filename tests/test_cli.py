from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from fastapi.testclient import TestClient
from PIL import Image
from typer.testing import CliRunner

from flux3.api import create_app
from flux3.cli import build_app
from flux3.errors import ServerError
from tests.fake_engine import FakeEngine, LoadingEngine, tiny_png_bytes

runner = CliRunner()


def test_generate_writes_default_out_png(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = FakeEngine()
    result = runner.invoke(
        build_app(engine_factory=lambda: engine, http_client_factory=lambda: None),
        ["generate", "a fox"],
    )
    assert result.exit_code == 0, result.output
    assert Path("out.png").is_file()
    assert "out.png" in result.stdout
    assert engine.generate_calls[0]["prompt"] == "a fox"


def test_edit_requires_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        build_app(engine_factory=lambda: FakeEngine(), http_client_factory=lambda: None),
        ["edit", "make it night"],
    )
    assert result.exit_code == 2
    assert "image" in result.stderr.lower() or "image" in result.output.lower()


def test_edit_writes_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    img = tmp_path / "dog.png"
    img.write_bytes(tiny_png_bytes())
    engine = FakeEngine()
    result = runner.invoke(
        build_app(engine_factory=lambda: engine, http_client_factory=lambda: None),
        ["edit", "bandana", "--image", str(img), "-o", "edited.png"],
    )
    assert result.exit_code == 0, result.output
    assert Path("edited.png").is_file()
    assert engine.edit_calls[0]["n_images"] == 1


def test_empty_prompt_exits_2(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        build_app(engine_factory=lambda: FakeEngine(), http_client_factory=lambda: None),
        ["generate", "   "],
    )
    assert result.exit_code == 2


def test_verbose_prints_revised_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        build_app(engine_factory=lambda: FakeEngine(), http_client_factory=lambda: None),
        ["generate", "a fox", "--verbose"],
    )
    assert result.exit_code == 0
    assert "upsampled:" in result.stderr


class _Resp:
    def __init__(self, status_code, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.text = text or str(self._payload)

    def json(self):
        return self._payload


def test_uses_http_when_health_ok(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    local_engine = FakeEngine()
    api = create_app(server_engine)
    http = TestClient(api)

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "via server"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.generate_calls
    assert not local_engine.generate_calls


def test_generate_http_sends_lora_list(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    local_engine = FakeEngine()
    api = create_app(server_engine)
    http = TestClient(api)
    posted = {}

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            posted["json"] = kwargs.get("json")
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "a fox", "--lora", "my_style", "--lora", "film:0.6"],
    )
    assert result.exit_code == 0, result.output
    assert posted["json"]["lora"] == ["my_style", "film:0.6"]
    assert not local_engine.generate_calls


def test_generate_local_passes_loras(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = FakeEngine()
    result = runner.invoke(
        build_app(engine_factory=lambda: engine, http_client_factory=lambda: None),
        ["generate", "a fox", "--lora", "film:0.6"],
    )
    assert result.exit_code == 0, result.output
    assert engine.generate_calls[0]["loras"][0].name == "film"


def test_loading_503_times_out_without_local_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_engines = []

    class AlwaysLoading:
        def get(self, *args, **kwargs):
            return _Resp(503, {"status": "loading"})

        def post(self, *args, **kwargs):
            raise AssertionError("must not POST while health is 503")

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engines.append(FakeEngine()) or local_engines[-1],
            http_client_factory=lambda: AlwaysLoading(),
            base_url_factory=lambda: "http://test",
            wait_s=0.05,
            poll_s=0.01,
        ),
        ["generate", "a fox"],
    )
    assert result.exit_code == 1, result.output
    assert not local_engines
    text = f"{result.stderr}{result.output}".lower()
    assert "load" in text or "timeout" in text or "loading" in text


def test_connection_refused_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_engines = []
    import httpx

    class Refused:
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

        def post(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engines.append(FakeEngine()) or local_engines[-1],
            http_client_factory=lambda: Refused(),
            base_url_factory=lambda: "http://100.64.0.1:3333",
        ),
        ["generate", "local"],
    )
    assert result.exit_code == 1, result.output
    assert not local_engines
    text = f"{result.stderr}{result.output}".lower()
    assert "flux3 serve" in text


def test_production_connection_refused_does_not_call_engine_factory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLUX3_BASE_URL", "http://127.0.0.1:1")
    called = []
    result = runner.invoke(
        build_app(
            engine_factory=lambda: called.append(True) or FakeEngine(),
            wait_s=0.05,
            poll_s=0.01,
        ),
        ["generate", "a fox"],
    )
    assert result.exit_code == 1, result.output
    assert not called
    assert "flux3 serve" in f"{result.stderr}{result.output}".lower()


def test_tailscale_lookup_failure_does_not_call_engine_factory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    called = []

    def raise_tailscale() -> str:
        raise ServerError("Tailscale has no IPv4 address; run `tailscale up`", status_code=503)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: called.append(True) or FakeEngine(),
            base_url_factory=raise_tailscale,
        ),
        ["generate", "a fox"],
    )
    assert result.exit_code == 1, result.output
    assert not called
    assert "Tailscale" in f"{result.stderr}{result.output}"


def test_http_generate_prints_job_id_and_writes_png(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    local_engine = FakeEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "via server"],
    )
    assert result.exit_code == 0, result.output
    assert Path("out.png").is_file()
    assert Image.open(BytesIO(Path("out.png").read_bytes())).format == "PNG"
    assert "job_" in result.stderr
    assert "queued" in result.stderr or "running" in result.stderr or "succeeded" in result.stderr
    assert server_engine.generate_calls
    assert not local_engine.generate_calls


def test_http_429_exits_without_polling(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    class Limited:
        def get(self, url, **kwargs):
            if urlparse(url).path == "/health":
                return _Resp(200, {"status": "ok", "model": "flux-3-klein"})
            raise AssertionError("must not poll after 429")

        def post(self, url, **kwargs):
            return _Resp(
                429,
                {
                    "error": {
                        "message": "queue is full",
                        "type": "rate_limit_error",
                        "param": None,
                        "code": None,
                    }
                },
            )

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: Limited(),
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "nope"],
    )
    assert result.exit_code == 1
    assert "queue is full" in f"{result.stderr}{result.output}"


def test_stacks_prints_ids_and_loaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["stacks"],
    )
    assert result.exit_code == 0, result.output
    assert "flux-3-klein" in result.stdout
    assert "loaded" in result.stdout.lower()


def test_stack_posts_load(tmp_path, monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    monkeypatch.chdir(tmp_path)
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    server_engine = FakeEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["stack", "other"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.switch_calls == ["other"]
    assert "other" in result.stdout


def test_stack_unknown_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    http = TestClient(create_app(FakeEngine()))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["stack", "nope"],
    )
    assert result.exit_code == 1
    assert "stack not found" in f"{result.stderr}{result.output}".lower()


def test_stacks_when_serve_down_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLUX3_BASE_URL", "http://127.0.0.1:1")
    result = runner.invoke(
        build_app(wait_s=0.05, poll_s=0.01),
        ["stacks"],
    )
    assert result.exit_code == 1
    assert "flux3 serve" in f"{result.stderr}{result.output}".lower()


def test_stacks_when_health_503_still_lists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = LoadingEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
            wait_s=0.05,
            poll_s=0.01,
        ),
        ["stacks"],
    )
    assert result.exit_code == 0, result.output
    assert "flux-3-klein" in result.stdout


def test_stack_when_health_503_still_posts_load(tmp_path, monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    monkeypatch.chdir(tmp_path)
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    server_engine = LoadingEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
            wait_s=0.05,
            poll_s=0.01,
        ),
        ["stack", "other"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.switch_calls == ["other"]


def test_stack_when_serve_down_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLUX3_BASE_URL", "http://127.0.0.1:1")
    result = runner.invoke(
        build_app(wait_s=0.05, poll_s=0.01),
        ["stack", "flux-3-klein"],
    )
    assert result.exit_code == 1
    assert "flux3 serve" in f"{result.stderr}{result.output}".lower()


def test_serve_forwards_stack_option(monkeypatch):
    captured = {}

    def fake_run_serve(*, port, engine=None, stack=None):
        captured["port"] = port
        captured["stack"] = stack

    monkeypatch.setattr("flux3.serve.run_serve", fake_run_serve)
    result = runner.invoke(build_app(), ["serve", "--stack", "flux-3-klein", "--port", "3333"])
    assert result.exit_code == 0, result.output
    assert captured == {"port": 3333, "stack": "flux-3-klein"}
