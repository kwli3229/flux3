import pytest

from flux3.errors import InvalidRequestError
from flux3.lora import LoraSpec
from flux3.schemas import ImageRequest, parse_image_request
from flux3.stack import load_stack

_KLEIN = load_stack("flux-3-klein")


def test_generate_defaults():
    req = parse_image_request(
        {"prompt": "a fox"},
        default_size=_KLEIN.limits.default_size,
        limits=_KLEIN.limits,
        family="klein",
    )
    assert req == ImageRequest(
        prompt="a fox",
        width=1024,
        height=1024,
        seed=None,
        steps=16,
        loras=(),
        negative_prompt=None,
        strength=None,
    )


def test_edit_omits_size_when_missing():
    req = parse_image_request(
        {"prompt": "make it night"},
        default_size=None,
        limits=_KLEIN.limits,
        family="klein",
    )
    assert req.width is None and req.height is None


def test_rejects_empty_prompt():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "  "},
            default_size="1024x1024",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "prompt"


def test_rejects_n_not_one():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "n": 2},
            default_size="1024x1024",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "n"


def test_rejects_unknown_model():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "model": "dall-e-3"},
            default_size="1024x1024",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "model"


def test_model_must_equal_loaded_stack_id():
    req = parse_image_request(
        {"prompt": "x", "model": "other"},
        default_size="1024x1024",
        model_id="other",
        limits=_KLEIN.limits,
        family="klein",
    )
    assert req.prompt == "x"
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "model": "flux-3-klein"},
            default_size="1024x1024",
            model_id="other",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "model"


def test_rejects_url_response_format():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "response_format": "url"},
            default_size="1024x1024",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "response_format"


def test_rejects_steps_out_of_range():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "steps": 50},
            default_size="1024x1024",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "steps"


def test_ignores_unknown_fields():
    req = parse_image_request(
        {"prompt": "x", "quality": "hd", "style": "vivid"},
        default_size="1024x1024",
        limits=_KLEIN.limits,
        family="klein",
    )
    assert req.prompt == "x"


def test_parses_stringy_multipart_numbers():
    req = parse_image_request(
        {"prompt": "x", "n": "1", "seed": "7", "steps": "8"},
        default_size="1024x1024",
        limits=_KLEIN.limits,
        family="klein",
    )
    assert req.seed == 7 and req.steps == 8


def test_parses_lora_list():
    req = parse_image_request(
        {"prompt": "x", "lora": ["film:0.6"]},
        default_size="1024x1024",
        limits=_KLEIN.limits,
        family="klein",
    )
    assert req.loras == (LoraSpec("film", 0.6),)


def test_rejects_unknown_lora_name_in_request():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "lora": ["../x"]},
            default_size="1024x1024",
            limits=_KLEIN.limits,
            family="klein",
        )
    assert exc.value.param == "lora"


def test_steps_follow_stack_limits():
    sdxl = load_stack("cyberrealistic-xl-v10-dmd2")
    req = parse_image_request(
        {"prompt": "x"},
        default_size=sdxl.limits.default_size,
        model_id=sdxl.id,
        limits=sdxl.limits,
        family="sdxl",
    )
    assert req.steps == 8
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "steps": 16},
            default_size=sdxl.limits.default_size,
            model_id=sdxl.id,
            limits=sdxl.limits,
            family="sdxl",
        )
    assert exc.value.param == "steps"


def test_negative_prompt_and_strength_sdxl_only():
    klein = load_stack("flux-3-klein")
    sdxl = load_stack("cyberrealistic-xl-v10-dmd2")
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "negative_prompt": "blurry"},
            default_size=klein.limits.default_size,
            model_id=klein.id,
            limits=klein.limits,
            family="klein",
        )
    assert exc.value.param == "negative_prompt"
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "strength": 0.4},
            default_size=klein.limits.default_size,
            model_id=klein.id,
            limits=klein.limits,
            family="klein",
            allow_strength=True,
        )
    assert exc.value.param == "strength"
    req = parse_image_request(
        {"prompt": "x", "negative_prompt": "blurry", "strength": 0.4},
        default_size=None,
        model_id=sdxl.id,
        limits=sdxl.limits,
        family="sdxl",
        allow_strength=True,
    )
    assert req.negative_prompt == "blurry"
    assert req.strength == 0.4
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "strength": 0.4},
            default_size=sdxl.limits.default_size,
            model_id=sdxl.id,
            limits=sdxl.limits,
            family="sdxl",
            allow_strength=False,
        )
    assert exc.value.param == "strength"


def test_strength_rejects_bool():
    sdxl = load_stack("cyberrealistic-xl-v10-dmd2")
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "strength": True},
            default_size=None,
            model_id=sdxl.id,
            limits=sdxl.limits,
            family="sdxl",
            allow_strength=True,
        )
    assert exc.value.param == "strength"
