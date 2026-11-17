import pytest

from flux3.errors import InvalidRequestError
from flux3.lora import (
    LoraSpec,
    append_lora_tags,
    lora_dir,
    parse_lora_field,
    parse_lora_item,
    resolve_loras,
    strip_lora_tags,
)


def test_parse_item_default_strength():
    assert parse_lora_item("film") == LoraSpec(name="film", strength=1.0)


def test_parse_item_with_strength():
    assert parse_lora_item("film:0.6") == LoraSpec(name="film", strength=0.6)


def test_parse_path_is_invalid_name():
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_item("../x")
    assert exc.value.param == "lora"
    assert "name" in exc.value.message
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_item("foo/bar")
    assert "name" in exc.value.message


def test_parse_strength_out_of_range():
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_item("film:-0.1")
    assert "strength" in exc.value.message
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_item("film:2.1")
    assert "strength" in exc.value.message


def test_parse_strength_nan_is_invalid():
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_item("film:nan")
    assert exc.value.param == "lora"
    assert "strength" in exc.value.message


def test_parse_strength_inf_is_invalid():
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_item("film:inf")
    assert exc.value.param == "lora"
    assert "strength" in exc.value.message


def test_parse_field_none_empty():
    assert parse_lora_field(None) == ()
    assert parse_lora_field("") == ()
    assert parse_lora_field([]) == ()


def test_parse_field_string_and_list():
    assert parse_lora_field("film") == (LoraSpec("film", 1.0),)
    assert parse_lora_field(["my_style", "film:0.6"]) == (
        LoraSpec("my_style", 1.0),
        LoraSpec("film", 0.6),
    )


def test_parse_field_too_many():
    with pytest.raises(InvalidRequestError) as exc:
        parse_lora_field([f"l{i}" for i in range(9)])
    assert "8" in exc.value.message


def test_strip_and_append():
    clean = strip_lora_tags("a fox<lora:film:0.8> at night<lora:x>")
    assert "<lora:" not in clean
    assert "a fox" in clean and "at night" in clean
    tagged = append_lora_tags("caption", (LoraSpec("film", 0.6),))
    assert tagged == "caption<lora:film:0.6>"
    assert append_lora_tags("caption", ()) == "caption"


def test_resolve_missing_file(tmp_path):
    with pytest.raises(InvalidRequestError) as exc:
        resolve_loras((LoraSpec("film", 1.0),), directory=tmp_path)
    assert exc.value.message == "unknown lora"


def test_resolve_safetensors_ok(tmp_path):
    (tmp_path / "film.safetensors").write_bytes(b"x")
    resolve_loras((LoraSpec("film", 0.6),), directory=tmp_path)


def test_lora_dir_env(monkeypatch, tmp_path):
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path))
    assert lora_dir() == tmp_path


def test_embedding_dir_default():
    from flux3.lora import embedding_dir, lora_dir, models_dir

    assert models_dir().name == "models"
    assert embedding_dir() == models_dir() / "embeddings"
    assert lora_dir() == models_dir() / "loras"


def test_embedding_dir_env(monkeypatch, tmp_path):
    from flux3.lora import embedding_dir

    monkeypatch.setenv("FLUX3_EMBD_DIR", str(tmp_path))
    assert embedding_dir() == tmp_path


def test_hires_upscaler_dir_env(monkeypatch, tmp_path):
    from flux3.lora import hires_upscaler_dir

    monkeypatch.setenv("FLUX3_HIRES_DIR", str(tmp_path))
    assert hires_upscaler_dir() == tmp_path

