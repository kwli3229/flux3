import pytest

from flux3.errors import InvalidRequestError
from flux3.lora import LoraSpec
from flux3.schemas import ImageRequest, parse_image_request


def test_generate_defaults():
    req = parse_image_request({"prompt": "a fox"}, default_size="1024x1024")
    assert req == ImageRequest(
        prompt="a fox",
        width=1024,
        height=1024,
        seed=None,
        steps=16,
        loras=(),
    )


def test_edit_omits_size_when_missing():
    req = parse_image_request({"prompt": "make it night"}, default_size=None)
    assert req.width is None and req.height is None


def test_rejects_empty_prompt():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request({"prompt": "  "}, default_size="1024x1024")
    assert exc.value.param == "prompt"


def test_rejects_n_not_one():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request({"prompt": "x", "n": 2}, default_size="1024x1024")
    assert exc.value.param == "n"


def test_rejects_unknown_model():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "model": "dall-e-3"}, default_size="1024x1024"
        )
    assert exc.value.param == "model"


def test_model_must_equal_loaded_stack_id():
    req = parse_image_request(
        {"prompt": "x", "model": "other"},
        default_size="1024x1024",
        model_id="other",
    )
    assert req.prompt == "x"
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "model": "flux-3-klein"},
            default_size="1024x1024",
            model_id="other",
        )
    assert exc.value.param == "model"


def test_rejects_url_response_format():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "response_format": "url"}, default_size="1024x1024"
        )
    assert exc.value.param == "response_format"


def test_rejects_steps_out_of_range():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request({"prompt": "x", "steps": 50}, default_size="1024x1024")
    assert exc.value.param == "steps"


def test_ignores_unknown_fields():
    req = parse_image_request(
        {"prompt": "x", "quality": "hd", "style": "vivid"},
        default_size="1024x1024",
    )
    assert req.prompt == "x"


def test_parses_stringy_multipart_numbers():
    req = parse_image_request(
        {"prompt": "x", "n": "1", "seed": "7", "steps": "8"},
        default_size="1024x1024",
    )
    assert req.seed == 7 and req.steps == 8


def test_parses_lora_list():
    req = parse_image_request(
        {"prompt": "x", "lora": ["film:0.6"]},
        default_size="1024x1024",
    )
    assert req.loras == (LoraSpec("film", 0.6),)


def test_rejects_unknown_lora_name_in_request():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "lora": ["../x"]},
            default_size="1024x1024",
        )
    assert exc.value.param == "lora"
