from __future__ import annotations

import re
from pathlib import Path

from flux3.errors import InvalidRequestError

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_YAML_HEADING = re.compile(
    r"^(subject|cinematography|lighting|setting|style|text_in_image|unchanged):\s*\|?\s*(.*)$",
    re.IGNORECASE,
)


def captions_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "prompt-recipes"


def list_caption_formats(*, include_default: bool = False) -> list[str]:
    names = []
    for path in sorted(captions_dir().glob("*.md")):
        name = path.stem
        if not _NAME.match(name):
            continue
        if name == "default" and not include_default:
            continue
        if not path.read_text().strip():
            continue
        names.append(name)
    return names


def load_caption_format(name: str | None, *, default: str = "default") -> str:
    if name is None or not str(name).strip():
        name = default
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


def format_yaml_caption(text: str) -> str:
    lines = text.replace("\r\n", "\n").strip().split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        match = _YAML_HEADING.match(lines[i].strip())
        if match:
            rest = match.group(2).strip()
            if out and out[-1] != "":
                out.append("")
            out.append(f"{match.group(1).lower()}:")
            if rest:
                out.append(rest)
            i += 1
            while i < len(lines) and lines[i].strip() == "":
                i += 1
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out).strip() + "\n"
