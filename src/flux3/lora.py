from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

from flux3.constants import MAX_LORAS
from flux3.errors import InvalidRequestError

_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_TAG = re.compile(r"<lora:[^>]*>")


@dataclass(frozen=True)
class LoraSpec:
    name: str
    strength: float


def parse_lora_item(raw: str) -> LoraSpec:
    text = raw.strip()
    if not text:
        raise InvalidRequestError("invalid lora name", param="lora")
    if ":" in text:
        name, rest = text.split(":", 1)
        try:
            strength = float(rest)
        except ValueError as exc:
            raise InvalidRequestError("invalid lora strength", param="lora") from exc
    else:
        name, strength = text, 1.0
    if not _NAME.fullmatch(name):
        raise InvalidRequestError("invalid lora name", param="lora")
    if not math.isfinite(strength) or strength < 0 or strength > 2:
        raise InvalidRequestError("invalid lora strength", param="lora")
    return LoraSpec(name=name, strength=strength)


def parse_lora_field(value: object) -> tuple[LoraSpec, ...]:
    if value is None or value == "" or value == []:
        return ()
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        raise InvalidRequestError("invalid lora name", param="lora")
    specs: list[LoraSpec] = []
    for item in items:
        if not isinstance(item, str):
            raise InvalidRequestError("invalid lora name", param="lora")
        if not item.strip():
            continue
        specs.append(parse_lora_item(item))
    if len(specs) > MAX_LORAS:
        raise InvalidRequestError("at most 8 loras are allowed", param="lora")
    return tuple(specs)


def strip_lora_tags(prompt: str) -> str:
    return _TAG.sub("", prompt)


def append_lora_tags(caption: str, loras: tuple[LoraSpec, ...]) -> str:
    extra = "".join(f"<lora:{spec.name}:{spec.strength}>" for spec in loras)
    return caption + extra


def models_dir() -> Path:
    override = os.environ.get("FLUX3_MODELS_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2] / "models"


def lora_dir() -> Path:
    override = os.environ.get("FLUX3_LORA_DIR")
    if override:
        return Path(override)
    return models_dir() / "loras"


def embedding_dir() -> Path:
    override = os.environ.get("FLUX3_EMBD_DIR")
    if override:
        return Path(override)
    return models_dir() / "embeddings"


def hires_upscaler_dir() -> Path:
    override = os.environ.get("FLUX3_HIRES_DIR")
    if override:
        return Path(override)
    return models_dir() / "latent_upscale_models"


def resolve_lora_filename(
    spec: LoraSpec,
    *,
    directory: Path | None = None,
) -> str:
    folder = directory if directory is not None else lora_dir()
    safetensors = folder / f"{spec.name}.safetensors"
    ckpt = folder / f"{spec.name}.ckpt"
    if safetensors.is_file():
        return safetensors.name
    if ckpt.is_file():
        return ckpt.name
    raise InvalidRequestError("unknown lora", param="lora")


def resolve_loras(
    loras: tuple[LoraSpec, ...],
    *,
    directory: Path | None = None,
) -> None:
    if not loras:
        return
    for spec in loras:
        resolve_lora_filename(spec, directory=directory)
