import os
import shutil
import subprocess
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
    assert "/v1/images/generations" in text
    assert "/v1/images/edits" in text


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
