from __future__ import annotations

import re
from pathlib import Path

from flux3.errors import InvalidRequestError

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def captions_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "captions"


def load_caption_format(name: str | None) -> str:
    if name is None or not str(name).strip():
        name = "default"
    else:
        name = str(name).strip()
    if not _NAME.match(name):
        raise InvalidRequestError("unknown caption format", param="format")
    path = captions_dir() / f"{name}.md"
    if not path.is_file():
        raise InvalidRequestError("unknown caption format", param="format")
    text = path.read_text().strip()
    if not text:
        raise InvalidRequestError("unknown caption format", param="format")
    return text
