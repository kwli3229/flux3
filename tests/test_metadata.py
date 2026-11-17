from io import BytesIO

from PIL import Image

from flux3.metadata import export_kind, format_export_comment, stamp_jpeg_comment, stamp_png_comment


def test_export_comment_fields():
    text = format_export_comment(
        prompt="a fox\nruns",
        stack="10eros-max-turbo-beta7",
        seed=7,
        kind="video",
    )
    assert "prompt=a fox\\nruns" in text
    assert "stack=10eros-max-turbo-beta7" in text
    assert "seed=7" in text
    assert "kind=generate" in text


def test_export_kind_maps_video_to_generate():
    assert export_kind("edit") == "edit"
    assert export_kind("generate") == "generate"
    assert export_kind("video") == "generate"


def test_stamp_jpeg_and_png_roundtrip():
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    raw_jpeg = BytesIO()
    img.save(raw_jpeg, format="JPEG", quality=85)
    comment = format_export_comment(prompt="hello", stack="flux-3-klein", seed=None, kind="edit")
    jpeg = stamp_jpeg_comment(raw_jpeg.getvalue(), comment)
    opened = Image.open(BytesIO(jpeg))
    stored = opened.info.get("comment")
    if isinstance(stored, bytes):
        stored = stored.decode("utf-8", "replace")
    assert "prompt=hello" in stored
    assert "stack=flux-3-klein" in stored
    assert "seed=" in stored
    assert "kind=edit" in stored

    raw_png = BytesIO()
    img.save(raw_png, format="PNG")
    png = stamp_png_comment(raw_png.getvalue(), comment)
    png_info = Image.open(BytesIO(png))
    got = png_info.info.get("Comment") or png_info.text.get("Comment")
    assert got == comment
