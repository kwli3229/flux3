import pytest

from flux3.captions import load_caption_format
from flux3.errors import InvalidRequestError


def test_default_is_atomicchat_i2i():
    text = load_caption_format("default")
    assert "Output only the instruction" in text
    assert "image-editing model" in text


def test_yaml_has_seven_keys():
    text = load_caption_format("yaml")
    for key in (
        "subject:",
        "cinematography:",
        "lighting:",
        "setting:",
        "style:",
        "text_in_image:",
        "unchanged:",
    ):
        assert key in text


def test_empty_name_is_default():
    assert load_caption_format("") == load_caption_format("default")
    assert load_caption_format(None) == load_caption_format("default")


def test_unknown_format_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        load_caption_format("nope")
    assert exc.value.param == "format"


def test_path_trick_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        load_caption_format("../yaml")
    assert exc.value.param == "format"
