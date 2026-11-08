from io import BytesIO

from PIL import Image

from flux3.constants import MODEL_ID
from tests.fake_engine import FakeEngine, LoadingEngine


def test_fake_generate_returns_png_and_caption():
    engine = FakeEngine()
    result = engine.generate("a fox", width=1024, height=1024, seed=1, steps=16)
    image = Image.open(BytesIO(result.png))
    assert image.size == (1, 1)
    assert result.revised_prompt.startswith("upsampled:")
    assert result.width == 1024 and result.height == 1024
    assert engine.is_ready() is True


def test_loading_engine_is_not_ready():
    assert LoadingEngine().is_ready() is False


def test_fake_switch_updates_stack_id():
    engine = FakeEngine()
    assert engine.stack_id == MODEL_ID
    engine.switch("other")
    assert engine.stack_id == "other"
    assert engine.is_ready() is True
    assert engine.switch_calls == ["other"]
