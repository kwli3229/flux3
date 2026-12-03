import json
import os
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "start.sh"


def _run(*args, script: Path | None = None) -> subprocess.CompletedProcess[str]:
    path = script or SCRIPT
    return subprocess.run(
        ["bash", str(path), *args],
        capture_output=True,
        text=True,
        cwd=path.parent,
    )


def test_help_exits_0_and_lists_commands():
    result = _run("--help")
    assert result.returncode == 0, result.stderr
    text = result.stdout.lower()
    for word in ("start", "stop", "restart", "status", "health", "check", "api", "completion"):
        assert word in text, word


def test_no_args_is_help():
    result = _run()
    assert result.returncode == 0
    assert "start" in result.stdout.lower()


def test_unknown_command_exits_1():
    result = _run("nope")
    assert result.returncode == 1
    assert "start" in result.stderr.lower() or "usage" in result.stderr.lower()


def test_check_missing_in_empty_tree(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    result = _run("check", script=dest)
    assert result.returncode == 1
    out = result.stdout
    assert "MISSING venv" in out
    assert "MISSING llama-server" in out
    assert "MISSING sd-server" in out


def test_check_lora_dir_line_does_not_change_exit(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    (tmp_path / "models" / "loras").mkdir(parents=True)
    result = _run("check", script=dest)
    assert result.returncode == 1
    assert "ok lora-dir" in result.stdout
    assert "MISSING venv" in result.stdout


def test_completion_zsh_lists_commands():
    result = _run("completion", "zsh")
    assert result.returncode == 0, result.stderr
    text = result.stdout
    for word in ("start", "stop", "restart", "status", "health", "check", "api", "completion"):
        assert word in text, word


def test_api_manual_contains_routes():
    result = _run("api")
    assert result.returncode == 0, result.stderr
    text = result.stdout
    assert "/health" in text
    assert "/v1/jobs/images/generations" in text
    assert "/v1/jobs/images/edits" in text
    assert "/v1/images/captions" in text
    assert "/v1/jobs/" in text
    assert "/jpeg" in text
    assert "202" in text
    assert "429" in text
    assert "DELETE" in text
    assert any(
        "GET" in ln and "/v1/jobs" in ln and "{id}" not in ln
        for ln in text.splitlines()
    )
    assert "/v1/models" in text
    assert "/v1/stacks/load" in text
    assert "FLUX3_STACK" in text


def test_start_missing_venv(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    result = _run("start", script=dest)
    assert result.returncode == 1
    text = result.stderr + result.stdout
    assert "MISSING" in text


def test_status_stopped_in_empty_tree(tmp_path):
    dest = tmp_path / "start.sh"
    shutil.copy(SCRIPT, dest)
    result = _run("status", script=dest)
    assert result.returncode == 1
    assert "stopped" in result.stdout


def test_health_prints_body_on_http_503(tmp_path):
    body = json.dumps({"status": "loading"}).encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dest = tmp_path / "start.sh"
        shutil.copy(SCRIPT, dest)
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        ts = bin_dir / "tailscale"
        ts.write_text("#!/bin/sh\necho 127.0.0.1\n")
        ts.chmod(0o755)
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
        env["FLUX3_PORT"] = str(port)
        result = subprocess.run(
            ["bash", str(dest), "health"],
            capture_output=True,
            text=True,
            cwd=dest.parent,
            env=env,
        )
        assert result.returncode == 1, result.stderr
        assert body.decode() in result.stdout
        assert "health: unreachable" not in result.stdout
    finally:
        server.shutdown()
        server.server_close()
