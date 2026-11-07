from __future__ import annotations

from io import BytesIO

from PIL import Image

from flux3.constants import JPEG_QUALITY


def png_to_jpeg(png: bytes) -> bytes:
    try:
        image = Image.open(BytesIO(png)).convert("RGB")
    except (OSError, Image.UnidentifiedImageError) as exc:
        raise ValueError("not a png") from exc
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True)
    return buf.getvalue()
