from __future__ import annotations

import math
import re
import subprocess
import tempfile
from pathlib import Path

from flux3.errors import InvalidRequestError, ServerError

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


def avi_to_mp4(avi: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.avi"
        dest = Path(tmp) / "out.mp4"
        src.write_bytes(avi)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "128k",
                    "-movflags",
                    "+faststart",
                    str(dest),
                ],
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise ServerError(f"ffmpeg mp4 convert failed: {exc}", status_code=500) from exc
        if not dest.is_file() or dest.stat().st_size == 0:
            raise ServerError("ffmpeg mp4 convert produced no output", status_code=500)
        return dest.read_bytes()


def mp4_first_frame_jpeg(mp4: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.mp4"
        dest = Path(tmp) / "poster.jpg"
        src.write_bytes(mp4)
        try:
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(src),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(dest),
                ],
                check=True,
            )
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            raise ServerError(f"ffmpeg poster failed: {exc}", status_code=500) from exc
        if not dest.is_file() or dest.stat().st_size == 0:
            raise ServerError("ffmpeg poster produced no output", status_code=500)
        return dest.read_bytes()
