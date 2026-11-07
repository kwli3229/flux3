import os
from io import BytesIO

import pytest
from PIL import Image

from flux3.jpeg import png_to_jpeg


def _noisy_png(size: int = 64) -> bytes:
    buf = BytesIO()
    Image.frombytes("RGB", (size, size), os.urandom(size * size * 3)).save(buf, format="PNG")
    return buf.getvalue()


def test_png_to_jpeg_magic_and_smaller():
    png = _noisy_png()
    jpeg = png_to_jpeg(png)
    assert jpeg.startswith(b"\xff\xd8\xff")
    assert len(jpeg) < len(png)
    image = Image.open(BytesIO(jpeg))
    assert image.format == "JPEG"
    assert image.size == (64, 64)


def test_png_to_jpeg_rejects_garbage():
    with pytest.raises(ValueError, match="not a png"):
        png_to_jpeg(b"not-a-png")
