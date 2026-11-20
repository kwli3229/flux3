import pytest

from flux3.captions import format_yaml_caption, list_caption_formats, load_caption_format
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
    assert "subject:\n....\n\ncinematography:" in text
    assert "key: |" not in text
    assert "user request names a modification" in text
    assert "standalone scene" in text
    assert "Never write" in text


def test_format_yaml_caption_inserts_blank_after_headings():
    text = format_yaml_caption(
        "subject: |\n  a fox\ncinematography: | close\nlighting: |\nsoft window light"
    )
    assert text == (
        "subject:\n"
        "  a fox\n"
        "\n"
        "cinematography:\n"
        "close\n"
        "\n"
        "lighting:\n"
        "soft window light\n"
    )


def test_list_caption_formats_skips_default():
    names = list_caption_formats()
    assert "default" not in names
    assert "yaml" in names
    assert "character" in names
    assert names == sorted(names)


def test_character_has_archive_sections():
    text = load_caption_format("character")
    for heading in (
        "00｜USER INPUT",
        "01｜核心任务",
        "05｜固定视觉版式",
        "07｜智能信息栏",
        "09｜视觉质量检查",
    ):
        assert heading in text
    assert "16:9" in text
    assert "简体中文" in text
    assert "必须成年" in text
    assert "character-sheet generation prompt" in text


def test_empty_name_is_default():
    assert load_caption_format("") == load_caption_format("default")
    assert load_caption_format(None) == load_caption_format("default")


def test_empty_name_uses_override_default():
    yaml = load_caption_format("yaml")
    assert load_caption_format(None, default="yaml") == yaml
    assert load_caption_format("", default="yaml") == yaml


def test_unknown_format_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        load_caption_format("nope")
    assert exc.value.param == "format"


def test_path_trick_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        load_caption_format("../yaml")
    assert exc.value.param == "format"
