import threading
import time
from dataclasses import replace
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from flux3.constants import MODEL_ID
from flux3.engine import EngineResult, GGUFEngine, VideoResult
from flux3.errors import InvalidRequestError, ServerError
from flux3.lora import LoraSpec
from flux3.stack import load_stack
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
    assert engine.stack_id == MODEL_ID
    assert engine.stack.id == MODEL_ID
    assert start.call_args.args[0].id == MODEL_ID
    assert start.call_args.args[1] is weights


def test_generate_upsamples_then_img_gen_and_releases_lock():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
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


def test_generate_strips_tags_and_appends_after_pup(tmp_path, monkeypatch):
    (tmp_path / "film.safetensors").write_bytes(b"x")
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path))
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "long fox caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate(
        "a fox<lora:ignored:1>",
        width=1024,
        height=1024,
        seed=4,
        steps=16,
        loras=(LoraSpec("film", 0.6),),
    )
    assert result.revised_prompt == "long fox caption"
    engine._pup.upsample.assert_called_once_with("a fox", images=None)
    assert engine._sd.generate.call_args.kwargs["prompt"] == "long fox caption<lora:film:0.6>"


def test_generate_without_lora_prompt_equals_caption():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "long fox caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    engine.generate("a fox", width=1024, height=1024, seed=4, steps=16)
    engine._pup.upsample.assert_called_once_with("a fox", images=None)
    assert engine._sd.generate.call_args.kwargs["prompt"] == "long fox caption"


def test_generate_unknown_lora_is_invalid_request(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path))
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    with pytest.raises(InvalidRequestError) as exc:
        engine.generate(
            "a fox",
            width=1024,
            height=1024,
            seed=4,
            steps=16,
            loras=(LoraSpec("missing", 1.0),),
        )
    assert exc.value.message == "unknown lora"
    assert exc.value.status_code == 400
    engine._pup.upsample.assert_not_called()
    engine._sd.generate.assert_not_called()


def test_edit_passes_images_to_both_clients():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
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
    assert sd_kwargs["width"] == 64
    assert sd_kwargs["height"] == 48


def test_edit_fills_only_missing_size_from_first_image():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "edit caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    ref = _png_image(64, 48)
    engine.edit("night", [ref], width=128, height=None, seed=None, steps=16)
    sd_kwargs = engine._sd.generate.call_args.kwargs
    assert sd_kwargs["width"] == 128
    assert sd_kwargs["height"] == 48
    engine.edit("night", [ref], width=None, height=96, seed=None, steps=16)
    sd_kwargs = engine._sd.generate.call_args.kwargs
    assert sd_kwargs["width"] == 64
    assert sd_kwargs["height"] == 96


def test_overlapping_generate_serializes_on_gpu_lock():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()

    first_in_upsample = threading.Event()
    second_tried = threading.Event()
    second_saw_lock: list[bool] = []
    order: list[str] = []
    errors: list[BaseException] = []

    def upsample(prompt, images=None):
        order.append("upsample")
        if prompt == "first":
            first_in_upsample.set()
            assert second_tried.wait(timeout=2)
        return f"cap-{prompt}"

    def sd_generate(**kwargs):
        order.append("sd")
        return tiny_png_bytes()

    engine._pup.upsample.side_effect = upsample
    engine._sd.generate.side_effect = sd_generate

    def first():
        try:
            engine.generate("first", width=64, height=64, seed=None, steps=16)
        except BaseException as exc:
            errors.append(exc)

    def second():
        try:
            assert first_in_upsample.wait(timeout=2)
            second_saw_lock.append(engine._lock.locked())
            second_tried.set()
            engine.generate("second", width=64, height=64, seed=None, steps=16)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=first)
    t2 = threading.Thread(target=second)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)
    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []
    assert second_saw_lock == [True]
    assert order == ["upsample", "sd", "upsample", "sd"]


def test_lock_released_on_crash():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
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


def test_close_clears_stack():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock()
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine.close()
    with pytest.raises(ServerError) as exc:
        engine.stack
    assert exc.value.status_code == 503
    assert engine._stack is None
    assert engine._pup is None
    assert engine._sd is None
    assert engine._children is None


def test_generate_when_children_died_is_503():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=False))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 503
    engine._pup.upsample.assert_not_called()
    engine._sd.generate.assert_not_called()


def test_generate_after_ready_cleared_still_runs_if_clients_live():
    engine = GGUFEngine()
    engine._ready = False
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "long fox caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("a fox", width=64, height=64, seed=None, steps=16)
    assert isinstance(result, EngineResult)
    assert result.revised_prompt == "long fox caption"
    engine._pup.upsample.assert_called_once_with("a fox", images=None)


def test_corrupt_png_is_500():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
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


def test_caption_upsamples_images_and_skips_sd():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "a blue square"
    engine._sd = MagicMock()
    images = [_png_image()]
    text = engine.caption("what is this", images)
    assert text == "a blue square"
    engine._pup.upsample.assert_called_once()
    args, kwargs = engine._pup.upsample.call_args
    assert args[0] == "what is this"
    assert kwargs["images"] == images
    assert "subject:" not in kwargs["system"]
    assert "Output only the instruction" in kwargs["system"]
    engine._sd.generate.assert_not_called()
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_caption_allows_empty_prompt():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "described"
    engine._sd = MagicMock()
    images = [_png_image()]
    text = engine.caption("", images)
    assert text == "described"
    engine._pup.upsample.assert_called_once()
    args, kwargs = engine._pup.upsample.call_args
    assert args[0] == ""
    assert kwargs["images"] == images
    assert "Output only the instruction" in kwargs["system"]
    engine._sd.generate.assert_not_called()


def test_sdxl_generate_skips_pup_and_passes_user_prompt():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("cyberrealistic-xl-v10-dmd2")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("a fox", width=1024, height=1024, seed=4, steps=8)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "a fox"
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["prompt"] == "a fox"
    assert kwargs["images"] is None


def test_janku_generate_prepends_lazypos():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("janku-v5-illustrious")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("1girl, solo", width=1024, height=1024, seed=4, steps=30)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "lazypos 1girl, solo"
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["prompt"] == "lazypos 1girl, solo"


def test_janku_generate_keeps_existing_lazypos():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("janku-v5-illustrious")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("lazypos, 1girl", width=1024, height=1024, seed=4, steps=30)
    assert result.revised_prompt == "lazypos, 1girl"
    assert engine._sd.generate.call_args.kwargs["prompt"] == "lazypos, 1girl"


def test_h3_auto_expansion_and_opt_out():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("minimax-h3-image-heretic-q4")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "expanded scene"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    for images in (None, [Image.new("RGB", (8, 8))]):
        engine._pup.reset_mock()
        if images:
            result = engine.edit("fix", images, width=None, height=None, seed=4, steps=6)
        else:
            result = engine.generate("fix", width=1024, height=1024, seed=4, steps=6)
        engine._pup.upsample.assert_called_once_with("fix", images=images)
        assert result.revised_prompt == "expanded scene"
        assert engine._sd.generate.call_args.kwargs["prompt"] == "expanded scene"
        assert engine._sd.generate.call_args.kwargs["images"] == images
    engine._stack = replace(engine._stack, pup=replace(engine._stack.pup, auto_expand=False))
    engine._pup.reset_mock()
    result = engine.generate("literal scene", width=1024, height=1024, seed=4, steps=6)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "literal scene"


def test_sdxl_edit_sends_images_and_strength():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("cyberrealistic-xl-v10-dmd2")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    result = engine.edit("fix", [img], width=None, height=None, seed=None, steps=8, strength=0.4)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "fix"
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["images"] == [img]
    assert kwargs["strength"] == 0.4


def test_caption_omitted_format_uses_stack_caption_format():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "subject: |\n  a cube"
    engine._sd = MagicMock()
    engine._stack = replace(
        engine._stack,
        pup=replace(engine._stack.pup, caption_format="yaml"),
    )
    img = _png_image()
    engine.caption("what is this", [img])
    kwargs = engine._pup.upsample.call_args.kwargs
    assert "cinematography:" in kwargs["system"]
    assert kwargs["user"].startswith("Modification: what is this")
    assert "standalone scene" in kwargs["user"]


def test_caption_yaml_format_overrides_system():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("flux-3-klein")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "subject: |\n  a cube"
    engine._sd = MagicMock()
    img = _png_image()
    text = engine.caption("what is this", [img], format="yaml")
    assert text.startswith("subject:")
    assert "subject:\n  a cube" in text
    kwargs = engine._pup.upsample.call_args.kwargs
    assert "cinematography:" in kwargs["system"]
    assert kwargs["user"].startswith("Modification: what is this")
    assert "standalone scene" in kwargs["user"]
    assert "User request:" not in kwargs["user"]


def test_sdxl_caption_still_calls_pup():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("cyberrealistic-xl-v10-dmd2")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "a caption"
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    assert engine.caption("what is this", [img]) == "a caption"
    engine._pup.upsample.assert_called_once()


def test_caption_503_when_not_ready():
    engine = GGUFEngine()
    with pytest.raises(ServerError) as exc:
        engine.caption("x", [_png_image()])
    assert exc.value.status_code == 503


def test_load_unknown_stack_is_503():
    engine = GGUFEngine()
    with pytest.raises(ServerError) as exc:
        engine.load("definitely-missing")
    assert exc.value.status_code == 503
    assert "stack not found" in exc.value.message
    assert engine.is_ready() is False


def test_switch_same_id_does_not_recycle():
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
        engine.load("flux-3-klein")
        start.reset_mock()
        engine.switch("flux-3-klein")
    start.assert_not_called()
    assert engine.is_ready()
    assert engine.stack_id == "flux-3-klein"


def test_switch_recycles_children_and_updates_stack_id():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    second = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:3",
        sd_url="http://127.0.0.1:4",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    engine = GGUFEngine()
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", side_effect=[first, second]) as start,
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load("flux-3-klein")
        engine.switch("other")
    assert start.call_count == 2
    assert start.call_args.args[0].id == "other"
    first.llama.terminate.assert_called()
    first.sd.terminate.assert_called()
    assert engine.stack_id == "other"
    assert engine.is_ready()
    assert engine._sd is not None


def test_switch_failure_stops_children_and_stays_not_ready():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    engine = GGUFEngine()
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch(
            "flux3.engine.start_children",
            side_effect=[first, ServerError("child died", status_code=503)],
        ),
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load("flux-3-klein")
        with pytest.raises(ServerError, match="child died"):
            engine.switch("other")
    first.llama.terminate.assert_called()
    assert engine.is_ready() is False
    with pytest.raises(ServerError) as exc:
        engine.stack
    assert exc.value.status_code == 503


def test_switch_waits_for_gpu_lock():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    second = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:3",
        sd_url="http://127.0.0.1:4",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    engine = GGUFEngine()
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", side_effect=[first, second]),
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load("flux-3-klein")
        engine._pup = MagicMock()
        engine._sd = MagicMock()
        engine._sd.generate.return_value = tiny_png_bytes()
        first_in = threading.Event()
        switch_started = threading.Event()
        order: list[str] = []

        def upsample(prompt, images=None):
            order.append("upsample")
            first_in.set()
            assert switch_started.wait(timeout=2)
            return "cap"

        engine._pup.upsample.side_effect = upsample

        def gen():
            engine.generate("first", width=64, height=64, seed=None, steps=16)

        def sw():
            assert first_in.wait(timeout=2)
            switch_started.set()
            order.append("switch-enter")
            engine.switch("other")
            order.append("switch-done")

        t1 = threading.Thread(target=gen)
        t2 = threading.Thread(target=sw)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not t1.is_alive() and not t2.is_alive()
    assert order[0] == "upsample"
    assert "switch-enter" in order
    assert order[-1] == "switch-done"
    assert engine.stack_id == "other"


def test_queued_generate_runs_on_new_stack_after_switch():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    second = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:3",
        sd_url="http://127.0.0.1:4",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    pup = MagicMock()
    pup.upsample.return_value = "cap"
    sd = MagicMock()
    sd.generate.return_value = tiny_png_bytes()
    start_n = {"n": 0}
    switch_in_load = threading.Event()
    generate_entered = threading.Event()

    def start_children(*args, **kwargs):
        start_n["n"] += 1
        if start_n["n"] == 2:
            switch_in_load.set()
            assert generate_entered.wait(timeout=2)
            threading.Event().wait(0.1)
            return second
        return first

    engine = GGUFEngine()
    errors: list[BaseException] = []
    results: list[EngineResult] = []
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", side_effect=start_children),
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
        patch("flux3.engine.PupClient", return_value=pup),
        patch("flux3.engine.SdClient", return_value=sd),
    ):
        engine.load("flux-3-klein")
        engine._lock.acquire()

        def sw():
            try:
                engine.switch("other")
            except BaseException as exc:
                errors.append(exc)

        t_sw = threading.Thread(target=sw)
        t_sw.start()
        deadline = time.monotonic() + 2
        while engine.is_ready() and time.monotonic() < deadline:
            threading.Event().wait(0.005)
        assert engine.is_ready() is False
        engine._lock.release()
        assert switch_in_load.wait(timeout=2)

        def gen():
            generate_entered.set()
            try:
                results.append(
                    engine.generate("second", width=64, height=64, seed=None, steps=16)
                )
            except BaseException as exc:
                errors.append(exc)

        t_gen = threading.Thread(target=gen)
        t_gen.start()
        t_sw.join(timeout=5)
        t_gen.join(timeout=5)
        assert not t_sw.is_alive() and not t_gen.is_alive()
    assert errors == []
    assert results and isinstance(results[0], EngineResult)
    assert engine.stack_id == "other"
    assert engine.is_ready()


def test_load_waits_for_gpu_lock():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    children = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    klein = load_stack("flux-3-klein")
    resolved = threading.Event()

    def fake_load(stack_id: str):
        resolved.set()
        return klein

    engine = GGUFEngine()
    errors: list[BaseException] = []
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", return_value=children) as start,
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine._lock.acquire()

        def load():
            try:
                engine.load("flux-3-klein")
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=load)
        t.start()
        assert resolved.wait(timeout=2)
        threading.Event().wait(0.05)
        start.assert_not_called()
        engine._lock.release()
        t.join(timeout=5)
        assert not t.is_alive()
        assert errors == []
        start.assert_called_once()
        assert engine.is_ready()


def test_h3v_video_skips_pup_and_calls_sd_video():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("hyperflow-h3-flash-fl2va")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.video.return_value = (b"webm-fixture", b"poster-jpeg", 24, 226)
    result = engine.video(
        "a fox trots through snow",
        width=864,
        height=480,
        seed=None,
        steps=4,
        frames=226,
    )
    engine._pup.upsample.assert_not_called()
    engine._sd.video.assert_called_once()
    kwargs = engine._sd.video.call_args.kwargs
    assert kwargs["prompt"] == "a fox trots through snow"
    assert kwargs["width"] == 864
    assert kwargs["height"] == 480
    assert kwargs["frames"] == 226
    assert result.webm == b"webm-fixture"
    assert result.poster == b"poster-jpeg"
    assert result.width == 1312
    assert result.height == 736
    assert result.fps == 24
    assert result.frame_count == 226
    assert result.revised_prompt == "a fox trots through snow"


def test_comfy_video_preserves_dimensions_and_source_id():
    from flux3.jobs import video_payload

    engine = GGUFEngine()
    engine._stack = load_stack("10eros-max-turbo-beta7")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._comfy = MagicMock(last_source_id="src_fixture")
    engine._comfy.video.return_value = (b"mp4", b"poster", 24, 5, "ckpt_fixture")

    result = engine.video("neutral shot", width=640, height=352, seed=None, steps=6, frames=5)

    assert engine._comfy.video.call_args.kwargs["seed"] is None
    payload = video_payload(result)
    assert payload["size"] == "640x352"
    assert payload["checkpoint_id"] == "ckpt_fixture"
    assert payload["source_id"] == "src_fixture"


def test_qwen_generate_skips_pup():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("qwen-image-21-turbo-uncensored")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("a mug", width=1024, height=1024, seed=1, steps=8)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "a mug"
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["prompt"] == "a mug"
    assert kwargs["steps"] == 8


def test_h3v_generate_is_family_400():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("hyperflow-h3-flash-fl2va")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    with pytest.raises(InvalidRequestError) as exc:
        engine.generate("x", width=864, height=480, seed=None, steps=4)
    assert exc.value.param == "family"


def test_h3v_caption_still_calls_pup():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("hyperflow-h3-flash-fl2va")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "caption: x"
    engine._sd = MagicMock()
    img = _png_image()
    text = engine.caption("what is this", [img])
    assert text == "caption: x"
    engine._pup.upsample.assert_called_once()

