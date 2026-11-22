from __future__ import annotations

import math
from dataclasses import dataclass

from flux3.constants import MODEL_ID
from flux3.errors import InvalidRequestError
from flux3.lora import LoraSpec, parse_lora_field
from flux3.sizes import SizeError, parse_size
from flux3.stack import StackLimits
from flux3.video import align_video_frames, parse_video_size


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    width: int | None
    height: int | None
    seed: int | None
    steps: int
    loras: tuple[LoraSpec, ...] = ()
    negative_prompt: str | None = None
    strength: float | None = None


def _as_int(value: object, *, param: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise InvalidRequestError(f"{param} must be an integer", param=param)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidRequestError(f"{param} must be an integer", param=param) from exc


def _as_float(value: object, *, param: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise InvalidRequestError(f"{param} must be a number", param=param)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise InvalidRequestError(f"{param} must be a number", param=param) from exc


def _as_bool(value: object, *, param: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        raise InvalidRequestError(f"{param} must be a boolean", param=param)
    if not isinstance(value, str):
        raise InvalidRequestError(f"{param} must be a boolean", param=param)
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise InvalidRequestError(f"{param} must be a boolean", param=param)


def parse_image_request(
    data: dict,
    *,
    default_size: str | None,
    model_id: str = MODEL_ID,
    limits: StackLimits,
    family: str,
    allow_strength: bool = False,
) -> ImageRequest:
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise InvalidRequestError("prompt is required", param="prompt")

    model = data.get("model")
    if model is not None and model != model_id:
        raise InvalidRequestError(
            f"model must be {model_id}",
            param="model",
        )

    if "n" in data and data["n"] is not None:
        n = _as_int(data["n"], param="n")
        if n != 1:
            raise InvalidRequestError("n must be 1", param="n")

    response_format = data.get("response_format")
    if response_format is not None and response_format != "b64_json":
        raise InvalidRequestError(
            "response_format must be b64_json",
            param="response_format",
        )

    seed = None
    if data.get("seed") is not None:
        seed = _as_int(data["seed"], param="seed")

    steps = limits.default_steps
    if data.get("steps") is not None:
        steps = _as_int(data["steps"], param="steps")
        if steps < limits.min_steps or steps > limits.max_steps:
            raise InvalidRequestError(
                f"steps must be between {limits.min_steps} and {limits.max_steps}",
                param="steps",
            )

    size_value = data.get("size") or default_size
    width = height = None
    if size_value is not None:
        try:
            width, height = parse_size(str(size_value))
        except SizeError as exc:
            raise InvalidRequestError(str(exc), param="size") from exc

    negative_prompt = None
    if data.get("negative_prompt") is not None:
        if family in {"klein", "h3"}:
            raise InvalidRequestError(
                "negative_prompt is not supported",
                param="negative_prompt",
            )
        value = data["negative_prompt"]
        if not isinstance(value, str):
            raise InvalidRequestError(
                "negative_prompt must be a string",
                param="negative_prompt",
            )
        negative_prompt = value

    strength = None
    if data.get("strength") is not None:
        if not allow_strength or family in {"klein", "h3", "qwen"}:
            raise InvalidRequestError(
                "strength is not supported",
                param="strength",
            )
        strength = _as_float(data["strength"], param="strength")
        if not math.isfinite(strength) or strength < 0 or strength > 1:
            raise InvalidRequestError(
                "strength must be between 0 and 1",
                param="strength",
            )

    loras = parse_lora_field(data.get("lora"))
    return ImageRequest(
        prompt=prompt.strip(),
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        loras=loras,
        negative_prompt=negative_prompt,
        strength=strength,
    )


@dataclass(frozen=True)
class VideoRequest:
    prompt: str
    width: int
    height: int
    seed: int | None
    steps: int
    frames: int
    loras: tuple[LoraSpec, ...] = ()
    first_frame: object | None = None
    last_frame: object | None = None
    mode: str = "generate"


def parse_video_request(
    data: dict,
    *,
    limits: StackLimits,
    family: str,
    model_id: str,
) -> VideoRequest:
    if (
        family not in {"h3v-sdcpp", "h3v-comfy"}
        or limits.min_frames is None
        or limits.max_frames is None
        or limits.default_frames is None
    ):
        raise InvalidRequestError(
            "video generate is not supported on this stack",
            param="family",
        )

    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise InvalidRequestError("prompt is required", param="prompt")

    model = data.get("model")
    if model is not None and model != model_id:
        raise InvalidRequestError(
            f"model must be {model_id}",
            param="model",
        )

    for param in (
        "mask",
        "negative_prompt",
        "strength",
        "init_image",
        "end_image",
        "ref_images",
        "image",
        "images",
        "first_frame",
        "last_frame",
    ):
        if param in data and data[param] is not None:
            raise InvalidRequestError(f"{param} is not supported", param=param)

    loras = parse_lora_field(data.get("lora"))
    if loras and family != "h3v-comfy":
        raise InvalidRequestError("lora is not supported on this stack", param="lora")

    mode = data.get("mode") or "generate"
    if not isinstance(mode, str) or mode not in {"generate", "reference"}:
        raise InvalidRequestError("mode must be generate or reference", param="mode")
    if mode == "reference" and family != "h3v-comfy":
        raise InvalidRequestError("reference is not supported on this stack", param="mode")

    steps = limits.default_steps
    if data.get("steps") is not None:
        steps = _as_int(data["steps"], param="steps")
        if steps < limits.min_steps or steps > limits.max_steps:
            raise InvalidRequestError(
                f"steps must be between {limits.min_steps} and {limits.max_steps}",
                param="steps",
            )

    size_value = data.get("size") or limits.default_size
    width, height = parse_video_size(str(size_value))

    frames = limits.default_frames
    if data.get("video_frames") is not None:
        n = _as_int(data["video_frames"], param="video_frames")
        frames = align_video_frames(
            n,
            min_frames=limits.min_frames,
            max_frames=limits.max_frames,
        )

    seed = None
    if data.get("seed") is not None:
        seed = _as_int(data["seed"], param="seed")

    return VideoRequest(
        prompt=prompt.strip(),
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        frames=frames,
        loras=loras,
        mode=mode,
    )
