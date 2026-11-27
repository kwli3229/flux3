"""Bounded in-memory copy of the server's HTTP access log for Studio."""
from __future__ import annotations

import logging
from collections import deque

from uvicorn.logging import AccessFormatter


class AccessLogBuffer(logging.Handler):
    def __init__(self, max_lines: int = 500) -> None:
        super().__init__(level=logging.INFO)
        self._lines: deque[str] = deque(maxlen=max_lines)
        self.setFormatter(AccessFormatter(
            '%(levelprefix)s %(client_addr)s - "%(request_line)s" %(status_code)s',
            use_colors=False,
        ))

    def emit(self, record: logging.LogRecord) -> None:
        # Uvicorn supplies (client, method, path, HTTP version, status code).
        if not isinstance(record.args, tuple) or len(record.args) != 5:
            return
        if str(record.args[2]).split("?", 1)[0] == "/v1/logs":
            return
        line = self.format(record).replace("\r", "\\r").replace("\n", "\\n")
        self._lines.append(line if len(line) <= 4096 else line[:4095] + "…")

    def snapshot(self) -> list[str]:
        self.acquire()
        try:
            return list(self._lines)
        finally:
            self.release()
