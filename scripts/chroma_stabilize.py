#!/usr/bin/env python3
"""Lock chroma (and optional luma) so a clip does not breathe frame to frame.

Off-site post on an mp4. Not a second AI pass. Needs ffmpeg on PATH and numpy.

  python scripts/chroma_stabilize.py in.mp4 -o out.mp4
  python scripts/chroma_stabilize.py in.mp4 -o out.mp4 --luma 0.35 --window 9

Default locks U/V medians to a short rolling reference so high-frequency
flicker dies and slow lighting stays. --window 0 locks every frame to the
first frame (flatter, can look dead).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def _need_numpy():
    try:
        import numpy as np  # noqa: F401
    except ImportError:
        sys.stderr.write("numpy is required: pip install numpy\n")
        raise SystemExit(2)


def _ffprobe(path: Path) -> dict:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,nb_frames,pix_fmt",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        text=True,
    )
    info = json.loads(raw)
    stream = (info.get("streams") or [None])[0]
    if not stream:
        raise SystemExit(f"no video stream in {path}")
    rate = stream.get("r_frame_rate") or "24/1"
    num, den = rate.split("/")
    fps = float(num) / float(den)
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": fps,
        "pix_fmt": stream.get("pix_fmt") or "",
        "has_audio": _has_audio(path),
    }


def _has_audio(path: Path) -> bool:
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(path),
        ],
        text=True,
    )
    return bool(raw.strip())


def _rgb_to_yuv(rgb):
    import numpy as np

    rgb_f = rgb.astype(np.float32)
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    u = (b - y) * 0.5389 + 128.0
    v = (r - y) * 0.6350 + 128.0
    return y, u, v


def _yuv_to_rgb(y, u, v):
    import numpy as np

    b = y + (u - 128.0) / 0.5389
    r = y + (v - 128.0) / 0.6350
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    rgb = np.stack((r, g, b), axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _median(plane) -> float:
    import numpy as np

    return float(np.median(plane))


def stabilize(src: Path, dest: Path, *, chroma: float, luma: float, window: int) -> None:
    import numpy as np

    meta = _ffprobe(src)
    width, height, fps = meta["width"], meta["height"], meta["fps"]
    frame_bytes = width * height * 3
    print(f"{src} {width}x{height} {fps:.4f} fps", flush=True)

    decode = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    encode_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
    ]
    if meta["has_audio"]:
        encode_cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "copy", "-shortest"]
    else:
        encode_cmd += ["-an"]
    encode_cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium", str(dest)]
    encode = subprocess.Popen(encode_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    hist_u: list[float] = []
    hist_v: list[float] = []
    hist_y: list[float] = []
    n = 0
    assert decode.stdout is not None
    assert encode.stdin is not None
    try:
        while True:
            buf = decode.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) != frame_bytes:
                raise SystemExit(f"short frame at {n}: {len(buf)} bytes")
            rgb = np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
            y, u, v = _rgb_to_yuv(rgb)
            med_y, med_u, med_v = _median(y), _median(u), _median(v)
            if window <= 0:
                if n == 0:
                    ref_y, ref_u, ref_v = med_y, med_u, med_v
            else:
                hist_y.append(med_y)
                hist_u.append(med_u)
                hist_v.append(med_v)
                hist_y, hist_u, hist_v = hist_y[-window:], hist_u[-window:], hist_v[-window:]
                ref_y = sum(hist_y) / len(hist_y)
                ref_u = sum(hist_u) / len(hist_u)
                ref_v = sum(hist_v) / len(hist_v)
            if chroma:
                u = u - (med_u - ref_u) * chroma
                v = v - (med_v - ref_v) * chroma
            if luma:
                y = y - (med_y - ref_y) * luma
            out = _yuv_to_rgb(y, u, v)
            encode.stdin.write(out.tobytes())
            n += 1
            if n % 24 == 0:
                print(f"  {n} frames", flush=True)
    finally:
        decode.stdout.close()
        encode.stdin.close()
        dec_err = decode.wait()
        enc_err = encode.wait()
    if dec_err:
        err = decode.stderr.read().decode("utf-8", "replace") if decode.stderr else ""
        raise SystemExit(f"ffmpeg decode failed ({dec_err}): {err[-400:]}")
    if enc_err:
        err = encode.stderr.read().decode("utf-8", "replace") if encode.stderr else ""
        raise SystemExit(f"ffmpeg encode failed ({enc_err}): {err[-400:]}")
    print(f"wrote {dest} ({n} frames)", flush=True)


def main() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ffmpeg and ffprobe must be on PATH")
    _need_numpy()
    parser = argparse.ArgumentParser(description="Stabilize chroma (and optional luma) of an mp4")
    parser.add_argument("src", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--chroma", type=float, default=1.0, help="0..1 lock on U/V (default 1)")
    parser.add_argument("--luma", type=float, default=0.35, help="0..1 lock on Y (default 0.35)")
    parser.add_argument(
        "--window",
        type=int,
        default=9,
        help="rolling frames for the reference (0 = first frame). default 9",
    )
    args = parser.parse_args()
    if not args.src.is_file():
        raise SystemExit(f"missing {args.src}")
    if args.chroma < 0 or args.chroma > 1 or args.luma < 0 or args.luma > 1:
        raise SystemExit("chroma and luma must be 0..1")
    if args.window < 0:
        raise SystemExit("window must be >= 0")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stabilize(args.src, args.output, chroma=args.chroma, luma=args.luma, window=args.window)


if __name__ == "__main__":
    main()
