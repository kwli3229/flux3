from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from flux3.errors import InvalidRequestError


@dataclass(frozen=True)
class StackWeights:
    pup_repo: str
    pup_file: str
    mmproj_file: str
    prompts_file: str
    te_repo: str
    te_file: str
    dit_repo: str
    dit_file: str
    vae_repo: str
    vae_file: str


@dataclass(frozen=True)
class StackLlama:
    ngl: int
    ctx: int


@dataclass(frozen=True)
class StackSd:
    cfg_scale: float
    sampling_method: str


@dataclass(frozen=True)
class StackLimits:
    min_steps: int
    max_steps: int
    default_steps: int
    default_size: str
    max_edit_images: int


@dataclass(frozen=True)
class StackPup:
    max_tokens: int
    presence_penalty: float
    i2i_scaffold: str


@dataclass(frozen=True)
class Stack:
    id: str
    weights: StackWeights
    llama: StackLlama
    sd: StackSd
    limits: StackLimits
    pup: StackPup


def stacks_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "stacks"


def _type_label(typ) -> str:
    if typ is int:
        return "an integer"
    if typ is str:
        return "a string"
    if typ is float or typ == (int, float):
        return "a number"
    return "the expected type"


def _need(table: dict, key: str, typ, *, param: str):
    if key not in table:
        raise InvalidRequestError(f"{param} is required", param=param)
    value = table[key]
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise InvalidRequestError(f"{param} is required", param=param)
    if not isinstance(value, typ):
        raise InvalidRequestError(f"{param} must be {_type_label(typ)}", param=param)
    return value


def _table(data: dict, key: str) -> dict:
    value = data.get(key)
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{key} is required", param=key)
    return value


def _stack_from_data(data: dict) -> Stack:
    weights = _table(data, "weights")
    llama = _table(data, "llama")
    sd = _table(data, "sd")
    limits = _table(data, "limits")
    pup = _table(data, "pup")
    return Stack(
        id=_need(data, "id", str, param="id"),
        weights=StackWeights(
            pup_repo=_need(weights, "pup_repo", str, param="weights.pup_repo"),
            pup_file=_need(weights, "pup_file", str, param="weights.pup_file"),
            mmproj_file=_need(weights, "mmproj_file", str, param="weights.mmproj_file"),
            prompts_file=_need(weights, "prompts_file", str, param="weights.prompts_file"),
            te_repo=_need(weights, "te_repo", str, param="weights.te_repo"),
            te_file=_need(weights, "te_file", str, param="weights.te_file"),
            dit_repo=_need(weights, "dit_repo", str, param="weights.dit_repo"),
            dit_file=_need(weights, "dit_file", str, param="weights.dit_file"),
            vae_repo=_need(weights, "vae_repo", str, param="weights.vae_repo"),
            vae_file=_need(weights, "vae_file", str, param="weights.vae_file"),
        ),
        llama=StackLlama(
            ngl=_need(llama, "ngl", int, param="llama.ngl"),
            ctx=_need(llama, "ctx", int, param="llama.ctx"),
        ),
        sd=StackSd(
            cfg_scale=float(_need(sd, "cfg_scale", (int, float), param="sd.cfg_scale")),
            sampling_method=_need(sd, "sampling_method", str, param="sd.sampling_method"),
        ),
        limits=StackLimits(
            min_steps=_need(limits, "min_steps", int, param="limits.min_steps"),
            max_steps=_need(limits, "max_steps", int, param="limits.max_steps"),
            default_steps=_need(limits, "default_steps", int, param="limits.default_steps"),
            default_size=_need(limits, "default_size", str, param="limits.default_size"),
            max_edit_images=_need(limits, "max_edit_images", int, param="limits.max_edit_images"),
        ),
        pup=StackPup(
            max_tokens=_need(pup, "max_tokens", int, param="pup.max_tokens"),
            presence_penalty=float(
                _need(pup, "presence_penalty", (int, float), param="pup.presence_penalty")
            ),
            i2i_scaffold=_need(pup, "i2i_scaffold", str, param="pup.i2i_scaffold"),
        ),
    )


def _load_stack_file(path: Path) -> Stack:
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise InvalidRequestError(f"invalid stack file {path.name}", param="id") from exc
    try:
        return _stack_from_data(data)
    except InvalidRequestError as exc:
        raise InvalidRequestError(f"{path.name}: {exc.message}", param=exc.param) from exc


def list_stacks() -> list[Stack]:
    root = stacks_dir()
    if not root.is_dir():
        return []
    stacks: list[Stack] = []
    for path in sorted(root.glob("*.toml")):
        try:
            stacks.append(_load_stack_file(path))
        except InvalidRequestError:
            continue
    return stacks


def _declared_id(path: Path) -> str | None:
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError):
        return path.stem
    ident = data.get("id")
    if isinstance(ident, str) and ident.strip():
        return ident.strip()
    return path.stem


def load_stack(stack_id: str) -> Stack:
    root = stacks_dir()
    target_error: InvalidRequestError | None = None
    if root.is_dir():
        for path in sorted(root.glob("*.toml")):
            try:
                stack = _load_stack_file(path)
            except InvalidRequestError as exc:
                if _declared_id(path) == stack_id and target_error is None:
                    target_error = exc
                continue
            if stack.id == stack_id:
                return stack
    if target_error is not None:
        raise target_error
    raise InvalidRequestError("stack not found", param="id")
