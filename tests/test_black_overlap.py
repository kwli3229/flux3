import subprocess

import pytest

from flux3.video import export_black_overlap


@pytest.mark.parametrize('overlap', [22, 39, 56])
def test_postflight_blacks_only_overlap_and_copies_audio(tmp_path, overlap):
    raw = tmp_path / 'raw.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=white:s=16x16:r=24:d=3',
                    '-f', 'lavfi', '-i', 'sine=duration=3', '-c:v', 'libx264', '-c:a', 'aac', str(raw)], check=True)
    export_black_overlap(raw, overlap)
    out = tmp_path / 'postflight.mp4'
    pixels = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(out), '-an', '-vf', 'scale=1:1',
                                      '-pix_fmt', 'gray', '-f', 'rawvideo', '-'])
    assert len(pixels) == 72
    assert max(pixels[:overlap]) < 5 and min(pixels[overlap:]) > 245
    def audio_packets(path):
        return subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'a', '-show_packets',
                                        '-show_data_hash', 'sha256', '-show_entries', 'packet=pts,duration,data_hash',
                                        '-of', 'csv', str(path)])
    assert audio_packets(out) == audio_packets(raw)
