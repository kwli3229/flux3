from __future__ import annotations

import subprocess
import tempfile
from io import BytesIO
from pathlib import Path

from PIL import Image, PngImagePlugin

from flux3.errors import ServerError


def export_kind(kind: str) -> str:
    if kind == "edit":
        return "edit"
    return "generate"


def format_export_comment(
    *,
    prompt: str,
    stack: str,
    seed: int | None,
    kind: str,
) -> str:
    prompt_one = prompt.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "")
    seed_s = "" if seed is None else str(seed)
    return (
        f"prompt={prompt_one}\n"
        f"stack={stack}\n"
        f"seed={seed_s}\n"
        f"kind={export_kind(kind)}"
    )


def stamp_jpeg_comment(jpeg: bytes, comment: str) -> bytes:
    img = Image.open(BytesIO(jpeg))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85, comment=comment.encode("utf-8"))
    return buf.getvalue()


def stamp_png_comment(png: bytes, comment: str) -> bytes:
    img = Image.open(BytesIO(png))
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", comment)
    buf = BytesIO()
    img.save(buf, format="PNG", pnginfo=info)
    return buf.getvalue()


def stamp_mp4_comment(mp4: bytes, comment: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "in.mp4"
        dest = Path(tmp) / "out.mp4"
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
                    "-c",
                    "copy",
                    "-movflags",
                    "use_metadata_tags",
                    "-metadata",
                    f"comment={comment}",
                    str(dest),
                ],
                check=True,
            )
        except FileNotFoundError as trans:
            raise ServerError(f"ffmpeg metadata stamp failed: {trans}", status_code=500) from trans
        except subprocess.CalledProcessError:
            return mp4
        if not dest.is_file() or dest.stat().st_size == 0:
            raise ServerError("ffmpeg metadata stamp produced no file", status_code=500)
        return dest.read_bytes()
