from __future__ import annotations

import math
import re

from flux3.errors import InvalidRequestError

FLASH_4_SIGMAS = [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0]
_SIZE = re.compile(r"^(\d+)x(\d+)$")
_MIN_DIM = 64
_DIM_MULTIPLE = 32


def align_video_frames(n: int, *, min_frames: int, max_frames: int) -> int:
    if n < min_frames or n > max_frames:
        raise InvalidRequestError(
            f"video_frames must be between {min_frames} and {max_frames}",
            param="video_frames",
        )
    aligned = 17 * math.ceil((n - 5) / 17) + 5
    if aligned > max_frames:
        raise InvalidRequestError(
            f"video_frames must be between {min_frames} and {max_frames}",
            param="video_frames",
        )
    return int(aligned)


def parse_video_size(value: str) -> tuple[int, int]:
    match = _SIZE.fullmatch(value.strip())
    if not match:
        raise InvalidRequestError(
            "size must be WIDTHxHEIGHT, for example 864x480",
            param="size",
        )
    width, height = int(match.group(1)), int(match.group(2))
    if width < _MIN_DIM or height < _MIN_DIM:
        raise InvalidRequestError(
            f"width and height must be at least {_MIN_DIM}",
            param="size",
        )
    if width % _DIM_MULTIPLE or height % _DIM_MULTIPLE:
        raise InvalidRequestError(
            f"width and height must be a multiple of {_DIM_MULTIPLE}",
            param="size",
        )
    return width, height
