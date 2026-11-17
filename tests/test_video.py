import pytest

from flux3.errors import InvalidRequestError
from flux3.video import (
    FLASH_4_SIGMAS,
    align_video_dim,
    align_video_frames,
    avi_to_mp4,
    mp4_first_frame_jpeg,
    parse_video_size,
)


def test_align_default_226_stays():
    assert align_video_frames(226, min_frames=5, max_frames=362) == 226


def test_align_216_to_226():
    assert align_video_frames(216, min_frames=5, max_frames=362) == 226


def test_align_5_stays():
    assert align_video_frames(5, min_frames=5, max_frames=362) == 5


def test_frames_below_min_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        align_video_frames(4, min_frames=5, max_frames=362)
    assert exc.value.param == "video_frames"


def test_frames_above_max_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        align_video_frames(363, min_frames=5, max_frames=362)
    assert exc.value.param == "video_frames"


def test_parse_video_size_multiple_of_32():
    assert parse_video_size("864x480") == (864, 480)


def test_align_video_dim_nearest_32():
    assert align_video_dim(1080) == 1088
    assert align_video_dim(1920) == 1920
    assert align_video_dim(960) == 960
    assert align_video_dim(544) == 544
    assert align_video_dim(1920 / 2) == 960
    assert align_video_dim(1088 / 2) == 544
    assert align_video_dim(63) == 64


def test_parse_video_size_rounds_1080p():
    assert parse_video_size("1920x1080") == (1920, 1088)
    assert parse_video_size("1040x1040") == (1056, 1056)


def test_flash_4_sigmas_length():
    assert FLASH_4_SIGMAS[0] == 1.0
    assert FLASH_4_SIGMAS[-1] == 0.0
    assert len(FLASH_4_SIGMAS) == 5


def test_avi_to_mp4_runs_ffmpeg(monkeypatch):
    from pathlib import Path

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        Path(argv[-1]).write_bytes(b"mp4-out")

    monkeypatch.setattr("flux3.video.subprocess.run", fake_run)
    assert avi_to_mp4(b"avi-in") == b"mp4-out"
    assert calls[0][0] == "ffmpeg"
    assert "libx264" in calls[0]
    assert "aac" in calls[0]


def test_mp4_first_frame_jpeg_runs_ffmpeg(monkeypatch):
    from pathlib import Path

    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        Path(argv[-1]).write_bytes(b"jpeg-out")

    monkeypatch.setattr("flux3.video.subprocess.run", fake_run)
    assert mp4_first_frame_jpeg(b"mp4-in") == b"jpeg-out"
    assert calls[0][0] == "ffmpeg"
    assert "-frames:v" in calls[0]
