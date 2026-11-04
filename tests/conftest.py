from io import BytesIO

import pytest
from PIL import Image


@pytest.fixture
def red_png_file():
    buf = BytesIO()
    Image.new("RGB", (64, 64), (255, 0, 0)).save(buf, format="PNG")
    buf.seek(0)
    buf.name = "red.png"
    return buf
