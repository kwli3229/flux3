"""Inline chat media validation and CPU speech transcription."""
from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import threading

from flux3.errors import InvalidRequestError, ServerError
from flux3.lora import models_dir

_VIDEO = re.compile(r"data:video/(?:mp4|webm|quicktime);base64,([A-Za-z0-9+/]+={0,2})", re.ASCII)
_AUDIO_FORMATS = {"wav", "mp3", "flac", "ogg", "m4a", "webm"}
_model = None
_lock = threading.Lock()


def invalid(message):
    return InvalidRequestError(message, param="messages")


def decode(data):
    if not isinstance(data, str) or not data:
        raise invalid("media data must be non-empty base64")
    try:
        result = base64.b64decode(data, validate=True)
    except ValueError as exc:
        raise invalid("invalid base64 media") from exc
    if not result or len(result) > 24 * 1024 * 1024:
        raise invalid("each media upload must be between 1 byte and 24 MiB")
    return result


def validate_part(part, role, stack):
    kind = part.get("type")
    if not isinstance(kind, str) or kind not in {"video_url", "input_audio"}:
        return False
    if role != "user" or stack.engine != "basalt":
        raise invalid("video and audio inputs require a user message and a Basalt stack")
    if part.keys() != {"type", kind} or not isinstance(part[kind], dict):
        raise invalid(f"invalid {kind} content part")
    value = part[kind]
    if kind == "video_url":
        if not stack.basalt.video:
            raise invalid("video input is not supported by this stack")
        if value.keys() - {"url", "fps", "max_frames"}:
            raise invalid("unsupported video_url field")
        match = _VIDEO.fullmatch(value.get("url", "")) if isinstance(value.get("url"), str) else None
        if match is None:
            raise invalid("video_url must be an inline base64 MP4, WebM or QuickTime video")
        decode(match[1])
        if "fps" in value and (type(value["fps"]) not in (int, float) or not 0 < value["fps"] <= 10):
            raise invalid("video fps must be greater than 0 and at most 10")
        if "max_frames" in value and (type(value["max_frames"]) is not int or not 4 <= value["max_frames"] <= 768):
            raise invalid("video max_frames must be between 4 and 768")
    else:
        if value.keys() != {"data", "format"} or not isinstance(value.get("format"), str) or value["format"] not in _AUDIO_FORMATS:
            raise invalid("input_audio requires data and format (wav, mp3, flac, ogg, m4a or webm)")
        decode(value["data"])
    return True


def _transcribe(data):
    global _model
    # A single CPU transcription at a time; no competing GPU model.
    with _lock:
        try:
            import av
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ServerError("audio transcription unavailable; install flux3[audio]", status_code=503) from exc
        # Check decoded duration before Whisper allocates the full waveform.
        try:
            samples = 0
            with av.open(io.BytesIO(data)) as container:
                for frame in container.decode(audio=0):
                    samples += frame.samples / frame.sample_rate
                    if samples > 600:
                        raise invalid("audio must be at most 10 minutes")
            if samples == 0:
                raise invalid("audio contains no decodable samples")
        except InvalidRequestError:
            raise
        except Exception as exc:
            raise invalid("audio could not be decoded") from exc
        if _model is None:
            try:
                _model = WhisperModel(os.environ.get("FLUX3_AUDIO_MODEL", str(models_dir() / "whisper-large-v3")), device="cpu",
                                      compute_type="int8", cpu_threads=4)
            except Exception as exc:
                raise ServerError("could not load speech transcription model", status_code=503) from exc
        try:
            segments, _ = _model.transcribe(io.BytesIO(data), beam_size=1, vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise ServerError("audio transcription failed", status_code=503) from exc
        return text or "[No speech detected]"


async def prepare_audio(payload):
    for message in payload["messages"]:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for index, part in enumerate(content):
            if part.get("type") == "input_audio":
                text = await asyncio.to_thread(_transcribe, decode(part["input_audio"]["data"]))
                content[index] = {"type": "text", "text": "Audio transcript:\n" + text}
