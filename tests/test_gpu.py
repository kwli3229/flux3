import os

import pytest
from PIL import Image

from flux3.engine import DiffusersEngine

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("FLUX3_GPU_TESTS"):
        pytest.skip("set FLUX3_GPU_TESTS=1 to run live Klein tests")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    eng = DiffusersEngine()
    eng.load()
    return eng


def test_live_generate(engine, tmp_path):
    result = engine.generate(
        "a red bicycle leaning on a white wall",
        width=1024,
        height=1024,
        seed=1,
        steps=4,
    )
    image = Image.open(__import__("io").BytesIO(result.png))
    assert image.size == (1024, 1024)
    assert result.revised_prompt
    (tmp_path / "gen.png").write_bytes(result.png)


def test_live_edit(engine, tmp_path):
    gen = engine.generate(
        "a dog sitting on grass, afternoon sun",
        width=1024,
        height=1024,
        seed=2,
        steps=4,
    )
    ref = Image.open(__import__("io").BytesIO(gen.png)).convert("RGB")
    result = engine.edit(
        "put a red bandana around the dog's neck",
        [ref],
        width=None,
        height=None,
        seed=2,
        steps=4,
    )
    image = Image.open(__import__("io").BytesIO(result.png))
    assert image.size[0] > 0
    (tmp_path / "edit.png").write_bytes(result.png)
