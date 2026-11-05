from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from flux3.engine import EngineResult, GGUFEngine
from flux3.errors import ServerError
from flux3.supervisor import ChildServers
from tests.fake_engine import tiny_png_bytes


def _png_image(width=64, height=64):
    return Image.new("RGB", (width, height), (0, 0, 255))


def test_load_starts_children_and_becomes_ready():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    children = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    engine = GGUFEngine()
    with (
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", return_value=children) as start,
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load()
    start.assert_called_once()
    assert engine.is_ready()
    assert engine._pup is not None
    assert engine._sd is not None


def test_generate_upsamples_then_img_gen_and_releases_lock():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "long fox caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("a fox", width=1024, height=1024, seed=4, steps=16)
    assert isinstance(result, EngineResult)
    assert result.revised_prompt == "long fox caption"
    assert result.width == 1024
    Image.open(BytesIO(result.png))
    engine._pup.upsample.assert_called_once_with("a fox", images=None)
    engine._sd.generate.assert_called_once()
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["prompt"] == "long fox caption"
    assert kwargs["width"] == 1024
    assert kwargs["seed"] == 4
    assert kwargs["steps"] == 16
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_edit_passes_images_to_both_clients():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "edit caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    ref = _png_image(64, 48)
    engine.edit("night", [ref], width=None, height=None, seed=None, steps=16)
    pup_kwargs = engine._pup.upsample.call_args
    assert pup_kwargs.args[0] == "night"
    assert pup_kwargs.kwargs["images"][0].size == (64, 48)
    sd_kwargs = engine._sd.generate.call_args.kwargs
    assert sd_kwargs["prompt"] == "edit caption"
    assert sd_kwargs["images"][0].size == (64, 48)
    assert sd_kwargs["width"] is None


def test_lock_released_on_crash():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "c"
    engine._sd = MagicMock()
    engine._sd.generate.side_effect = RuntimeError("oom")
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 500
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_generate_before_ready_is_503():
    engine = GGUFEngine()
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 503


def test_generate_when_children_died_is_503():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=False))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 503
    engine._pup.upsample.assert_not_called()
    engine._sd.generate.assert_not_called()


def test_corrupt_png_is_500():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "c"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = b"not-a-png"
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 500
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()
