from __future__ import annotations

from dataclasses import dataclass

from flux3.constants import (
    DEFAULT_STEPS,
    MAX_STEPS,
    MIN_STEPS,
    MODEL_ID,
)
from flux3.errors import InvalidRequestError
from flux3.lora import LoraSpec, parse_lora_field
from flux3.sizes import SizeError, parse_size


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    width: int | None
    height: int | None
    seed: int | None
    steps: int
    loras: tuple[LoraSpec, ...] = ()


def _as_int(value: object, *, param: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise InvalidRequestError(f"{param} must be an integer", param=param)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidRequestError(f"{param} must be an integer", param=param) from exc


def parse_image_request(
    data: dict,
    *,
    default_size: str | None,
    model_id: str = MODEL_ID,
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

    steps = DEFAULT_STEPS
    if data.get("steps") is not None:
        steps = _as_int(data["steps"], param="steps")
        if steps < MIN_STEPS or steps > MAX_STEPS:
            raise InvalidRequestError(
                f"steps must be between {MIN_STEPS} and {MAX_STEPS}",
                param="steps",
            )

    size_value = data.get("size") or default_size
    width = height = None
    if size_value is not None:
        try:
            width, height = parse_size(str(size_value))
        except SizeError as exc:
            raise InvalidRequestError(str(exc), param="size") from exc

    loras = parse_lora_field(data.get("lora"))
    return ImageRequest(
        prompt=prompt.strip(),
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        loras=loras,
    )
