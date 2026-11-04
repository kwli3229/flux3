import subprocess

import pytest

from flux3.errors import ServerError
from flux3.tailscale import tailscale_ipv4


def test_reads_first_ipv4_line(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout="100.64.1.2\n100.64.1.3\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tailscale_ipv4() == "100.64.1.2"


def test_missing_binary(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ServerError, match="Tailscale"):
        tailscale_ipv4()


def test_nonzero_exit(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=1, stdout="", stderr="failed"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ServerError, match="Tailscale"):
        tailscale_ipv4()


def test_empty_stdout(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout="\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ServerError, match="Tailscale"):
        tailscale_ipv4()
