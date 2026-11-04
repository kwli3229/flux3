from __future__ import annotations

import subprocess

from flux3.errors import ServerError


def tailscale_ipv4() -> str:
    try:
        completed = subprocess.run(
            ["tailscale", "ip", "-4"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError as exc:
        raise ServerError(
            "Tailscale is not installed; install it and run `tailscale up`",
            status_code=503,
        ) from exc
    if completed.returncode != 0:
        raise ServerError(
            "Tailscale has no IPv4 address; run `tailscale up`",
            status_code=503,
        )
    first = completed.stdout.strip().splitlines()
    if not first or not first[0].strip():
        raise ServerError(
            "Tailscale has no IPv4 address; run `tailscale up`",
            status_code=503,
        )
    return first[0].strip()
