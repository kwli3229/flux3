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
