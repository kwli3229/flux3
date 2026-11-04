from __future__ import annotations

import re

from flux3.constants import DIM_MULTIPLE, MIN_DIM


class SizeError(ValueError):
    pass


_SIZE = re.compile(r"^(\d+)x(\d+)$")


def parse_size(value: str) -> tuple[int, int]:
    match = _SIZE.fullmatch(value.strip())
    if not match:
        raise SizeError("size must be WIDTHxHEIGHT, for example 1024x1024")
    width, height = int(match.group(1)), int(match.group(2))
    if width < MIN_DIM or height < MIN_DIM:
        raise SizeError(f"width and height must be at least {MIN_DIM}")
    if width % DIM_MULTIPLE or height % DIM_MULTIPLE:
        raise SizeError(f"width and height must be a multiple of {DIM_MULTIPLE}")
    return width, height
