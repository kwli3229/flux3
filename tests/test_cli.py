from pathlib import Path

from typer.testing import CliRunner

from flux3.api import create_app
from flux3.cli import build_app
from tests.fake_engine import FakeEngine, tiny_png_bytes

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


def test_uses_http_when_health_ok(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    local_engine = FakeEngine()
    api = create_app(server_engine)
    import httpx

    transport = httpx.ASGITransport(app=api)
    client = httpx.Client(transport=transport, base_url="http://test")
    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: client,
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "via server"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.generate_calls
    assert not local_engine.generate_calls


def test_connection_refused_falls_back_to_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_engine = FakeEngine()
    import httpx

    class Refused:
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

        def post(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: Refused(),
            base_url_factory=lambda: "http://100.64.0.1:3333",
        ),
        ["generate", "local"],
    )
    assert result.exit_code == 0, result.output
    assert local_engine.generate_calls
