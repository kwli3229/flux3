import pytest

from flux3.sizes import SizeError, parse_size


def test_parse_1024_square():
    assert parse_size("1024x1024") == (1024, 1024)


def test_parse_landscape():
    assert parse_size("1280x720") == (1280, 720)


def test_rejects_not_multiple_of_16():
    with pytest.raises(SizeError, match="multiple of 16"):
        parse_size("1000x1000")


def test_rejects_too_small():
    with pytest.raises(SizeError, match="at least 64"):
        parse_size("32x32")


def test_rejects_garbage():
    with pytest.raises(SizeError, match="WIDTHxHEIGHT"):
        parse_size("big")
