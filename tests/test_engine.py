from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from flux3.engine import DiffusersEngine, EngineResult
from flux3.errors import ServerError


def _pipe_output(width=64, height=64, caption="caption"):
    image = Image.new("RGB", (width, height), (0, 0, 255))
    return {"images": [image], "prompt": caption}


def test_load_requires_cuda():
    engine = DiffusersEngine()
    with patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(ServerError, match="CUDA"):
            engine.load()


def test_generate_encodes_png_and_releases_lock():
    engine = DiffusersEngine()
    engine._ready = True
    engine._device = "cuda"
    pipe = MagicMock()
    pipe.return_value = _pipe_output(caption="long fox caption")
    engine._pipe = pipe
    with patch("torch.Generator") as mock_gen:
        mock_gen.return_value.manual_seed.return_value = MagicMock()
        result = engine.generate("a fox", width=1024, height=1024, seed=4, steps=16)
    assert isinstance(result, EngineResult)
    assert result.revised_prompt == "long fox caption"
    assert result.width == 1024
    Image.open(BytesIO(result.png))
    pipe.assert_called_once()
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_edit_passes_images():
    engine = DiffusersEngine()
    engine._ready = True
    engine._device = "cuda"
    pipe = MagicMock()
    pipe.return_value = _pipe_output(width=64, height=64)
    engine._pipe = pipe
    ref = Image.new("RGB", (64, 48), (1, 2, 3))
    engine.edit("night", [ref], width=None, height=None, seed=None, steps=16)
    kwargs = pipe.call_args.kwargs
    assert kwargs["image"][0].size == (64, 48)
    assert "height" not in kwargs or kwargs["height"] is None


def test_lock_released_on_crash():
    engine = DiffusersEngine()
    engine._ready = True
    engine._device = "cuda"
    pipe = MagicMock(side_effect=RuntimeError("CUDA out of memory"))
    engine._pipe = pipe
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 500
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_fp8_true_on_ada():
    from flux3.engine import _use_fp8

    class FakeTorch:
        class cuda:
            @staticmethod
            def get_device_capability():
                return (8, 9)

    assert _use_fp8(FakeTorch()) is True


def test_fp8_false_on_ampere():
    from flux3.engine import _use_fp8

    class FakeTorch:
        class cuda:
            @staticmethod
            def get_device_capability():
                return (8, 0)

    assert _use_fp8(FakeTorch()) is False
