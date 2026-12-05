from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path

from flux3.captions import load_caption_format
from flux3.errors import InvalidRequestError
from flux3.sizes import SizeError, parse_size
from flux3.video import parse_video_size

INKLING_BASALT_STACK = "inkling-2-mini-uncensored-nvfp4-basalt"

_FAMILIES = {"klein", "sdxl", "h3", "h3v-sdcpp", "h3v-comfy", "qwen", "text-maya", "text-llama", "text-basalt"}
_KLEIN_MIX_WEIGHTS = ("checkpoint_repo", "checkpoint_file")
_SDXL_MIX_WEIGHTS = ("te_repo", "te_file", "dit_repo", "dit_file", "vae_repo", "vae_file")
_H3_MIX_WEIGHTS = _KLEIN_MIX_WEIGHTS
_H3_AUDIO_KEYS = ("audio_vae_repo", "audio_vae_file")
_H3_HIRES_KEYS = (
    "hires_upscaler_repo",
    "hires_upscaler_file",
    "hires_upscaler_as_file",
)


@dataclass(frozen=True)
class AlwaysLora:
    repo: str
    file: str
    strength: float


@dataclass(frozen=True)
class StackEmbedding:
    repo: str
    file: str
    as_file: str | None = None

    def dest_name(self) -> str:
        name = self.as_file or Path(self.file).name
        return Path(name).name


@dataclass(frozen=True)
class StackWeights:
    pup_repo: str
    pup_file: str
    mmproj_file: str
    prompts_file: str
    te_repo: str | None = None
    te_file: str | None = None
    te_vision_file: str | None = None
    dit_repo: str | None = None
    dit_file: str | None = None
    vae_repo: str | None = None
    vae_file: str | None = None
    checkpoint_repo: str | None = None
    checkpoint_file: str | None = None
    audio_vae_repo: str | None = None
    audio_vae_file: str | None = None
    hires_upscaler_repo: str | None = None
    hires_upscaler_file: str | None = None
    hires_upscaler_as_file: str | None = None
    semantic_bridge_repo: str | None = None
    semantic_bridge_file: str | None = None

    def hires_upscaler_dest_name(self) -> str:
        name = self.hires_upscaler_as_file or (
            Path(self.hires_upscaler_file).name if self.hires_upscaler_file else ""
        )
        return Path(name).name


@dataclass(frozen=True)
class StackLlama:
    ngl: int
    ctx: int
    mmproj_offload: bool = True


@dataclass(frozen=True)
class StackSd:
    cfg_scale: float
    sampling_method: str
    clip_skip: int | None = None
    negative_prompt: str = ""
    prompt_prefix: str = ""
    offload_to_cpu: bool = False
    max_vram: int | None = None
    sigmas: str | None = None
    hires_upscaler: str = ""
    hires_width: int | None = None
    hires_height: int | None = None
    model_args: str | None = None
    scheduler: str | None = None
    vae_tiling: bool = False
    vae_tile_size: str | None = None
    vae_tile_overlap: float | None = None
    force_sdxl_vae_conv_scale: bool = False
    backend: str | None = None
    diffusion_fa: bool = False
    default_strength: float | None = None


@dataclass(frozen=True)
class StackLimits:
    min_steps: int
    max_steps: int
    default_steps: int
    default_size: str
    max_edit_images: int
    preset_size: tuple[str, ...] = ()
    min_frames: int | None = None
    max_frames: int | None = None
    default_frames: int | None = None


@dataclass(frozen=True)
class StackPup:
    max_tokens: int
    presence_penalty: float
    i2i_scaffold: str
    caption_format: str = "default"
    auto_expand: bool = False


@dataclass(frozen=True)
class ComfyLora:
    id: str
    label: str
    file: str
    strength: float


@dataclass(frozen=True)
class StackComfy:
    workflow: str = ""
    refiner: str = "mmh3"
    refiner_steps: int = 6
    tile_cols: int = 1
    tile_rows: int = 1
    tile_overlap: int = 0
    tile_fade: int = 0
    masked_area_noise: float = 0.0
    ref_image_size: str = "max"
    loras: tuple[ComfyLora, ...] = ()


@dataclass(frozen=True)
class Stack:
    id: str
    family: str
    weights: StackWeights
    llama: StackLlama
    sd: StackSd
    limits: StackLimits
    pup: StackPup
    always_loras: tuple[AlwaysLora, ...] = ()
    embeddings: tuple[StackEmbedding, ...] = ()
    comfy: StackComfy = field(default_factory=StackComfy)

    @property
    def comfy_workflow(self) -> str:
        return self.comfy.workflow

    def workflow_path(self) -> Path | None:
        if not self.comfy.workflow:
            return None
        return repo_root() / self.comfy.workflow


@dataclass(frozen=True)
class StackBasalt:
    expert_profile: str = "qwen4exp-40x256.prof"
    vision: str = "cpu"
    resident_experts: bool = True
    ple_io: str | None = "ram"
    video: bool = True


@dataclass(frozen=True)
class MayaStack:
    id: str
    family: str
    model: str
    mmproj: str
    context: int
    engine: str = "maya"
    basalt: StackBasalt = field(default_factory=StackBasalt)


def stack_form(stack: Stack | MayaStack) -> dict:
    if isinstance(stack, MayaStack):
        return {"family": stack.family, "context_length": stack.context}
    comfy = stack.family == "h3v-comfy"
    form = {
        "min_steps": stack.limits.min_steps,
        "max_steps": stack.limits.max_steps,
        "default_steps": stack.limits.default_steps,
        "default_size": stack.limits.default_size,
        "preset_size": list(stack.limits.preset_size),
        "max_edit_images": stack.limits.max_edit_images,
        "negative_prompt": stack.sd.negative_prompt if stack.family == "sdxl" else None,
        "strength": stack.sd.default_strength,
        "family": stack.family,
        "min_frames": stack.limits.min_frames,
        "max_frames": stack.limits.max_frames,
        "default_frames": stack.limits.default_frames,
        "tile_cols": stack.comfy.tile_cols if comfy else None,
        "tile_rows": stack.comfy.tile_rows if comfy else None,
        "tile_overlap": stack.comfy.tile_overlap if comfy else None,
        "tile_fade": stack.comfy.tile_fade if comfy else None,
        "masked_area_noise": stack.comfy.masked_area_noise if comfy else None,
        "ref_image_size": stack.comfy.ref_image_size if comfy else None,
        "refiner_steps": stack.comfy.refiner_steps if comfy else None,
        "caption_format": None if comfy else stack.pup.caption_format,
    }
    if comfy and stack.comfy.loras:
        form["video_loras"] = [
            {"id": lora.id, "label": lora.label, "file": lora.file, "strength": lora.strength}
            for lora in stack.comfy.loras
        ]
    return form


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def stacks_dir() -> Path:
    return repo_root() / "stacks"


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


def _optional_bool(table: dict, key: str, *, param: str, default: bool = False) -> bool:
    value = table.get(key, default)
    if isinstance(value, bool):
        return value
    raise InvalidRequestError(f"{param} must be a boolean", param=param)


def _parse_limits(
    limits: dict,
    *,
    family: str,
    min_frames: int | None,
    max_frames: int | None,
    default_frames: int | None,
) -> StackLimits:
    default_size = _need(limits, "default_size", str, param="limits.default_size").strip()
    video = family in {"h3v-sdcpp", "h3v-comfy"}
    try:
        width, height = parse_video_size(default_size) if video else parse_size(default_size)
    except (SizeError, InvalidRequestError) as exc:
        raise InvalidRequestError(str(exc), param="limits.default_size") from exc
    default_size = f"{width}x{height}"
    return StackLimits(
        min_steps=_need(limits, "min_steps", int, param="limits.min_steps"),
        max_steps=_need(limits, "max_steps", int, param="limits.max_steps"),
        default_steps=_need(limits, "default_steps", int, param="limits.default_steps"),
        default_size=default_size,
        max_edit_images=_need(limits, "max_edit_images", int, param="limits.max_edit_images"),
        preset_size=_parse_preset_size(limits, default_size=default_size, family=family),
        min_frames=min_frames,
        max_frames=max_frames,
        default_frames=default_frames,
    )


def _parse_preset_size(limits: dict, *, default_size: str, family: str) -> tuple[str, ...]:
    raw = limits.get("preset_size")
    if raw is None:
        return (default_size,)
    if not isinstance(raw, list) or not raw:
        raise InvalidRequestError(
            "limits.preset_size must be a non-empty list of WIDTHxHEIGHT",
            param="limits.preset_size",
        )
    out: list[str] = []
    seen: set[str] = set()
    video = family in {"h3v-sdcpp", "h3v-comfy"}
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise InvalidRequestError(
                "limits.preset_size must be a non-empty list of WIDTHxHEIGHT",
                param="limits.preset_size",
            )
        value = item.strip()
        try:
            width, height = parse_video_size(value) if video else parse_size(value)
        except (SizeError, InvalidRequestError) as exc:
            raise InvalidRequestError(str(exc), param="limits.preset_size") from exc
        canon = f"{width}x{height}"
        if canon in seen:
            continue
        seen.add(canon)
        out.append(canon)
    if default_size not in seen:
        out.insert(0, default_size)
    return tuple(out)


def _parse_caption_format(pup: dict) -> str:
    raw = _optional(pup, "caption_format", str, param="pup.caption_format")
    name = "default" if raw is None or not raw.strip() else raw.strip()
    try:
        load_caption_format(name)
    except InvalidRequestError as exc:
        raise InvalidRequestError(exc.message, param="pup.caption_format") from exc
    return name


def _parse_vae_tile_size(value: str, *, param: str) -> str:
    raw = value.strip().lower()
    parts = raw.split("x") if "x" in raw else [raw, raw]
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise InvalidRequestError(
            f"{param} must be pixels as S or WxH",
            param=param,
        )
    width, height = (int(parts[0]), int(parts[1]))
    if width < 1 or height < 1:
        raise InvalidRequestError(f"{param} must be at least 1x1", param=param)
    return f"{width}x{height}"


def _optional(table: dict, key: str, typ, *, param: str):
    if key not in table:
        return None
    value = table[key]
    if isinstance(value, str):
        value = value.strip()
    if not isinstance(value, typ):
        raise InvalidRequestError(f"{param} must be {_type_label(typ)}", param=param)
    return value


def _forbid_keys(table: dict, keys: tuple[str, ...], *, family: str, prefix: str) -> None:
    # Mix errors use key presence, not values.
    for key in keys:
        if key in table:
            raise InvalidRequestError(
                f"{prefix}{key} is not valid for family {family}",
                param=f"{prefix}{key}",
            )


def _parse_always_loras(data: dict) -> tuple[AlwaysLora, ...]:
    if "always_loras" not in data:
        return ()
    raw = data["always_loras"]
    if not isinstance(raw, list):
        raise InvalidRequestError("always_loras must be a list of tables", param="always_loras")
    parsed: list[AlwaysLora] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise InvalidRequestError(
                f"always_loras[{i}] must be a table",
                param="always_loras",
            )
        strength = _need(item, "strength", (int, float), param=f"always_loras[{i}].strength")
        if not 0 <= float(strength) <= 2:
            raise InvalidRequestError(
                f"always_loras[{i}].strength must be between 0 and 2",
                param=f"always_loras[{i}].strength",
            )
        parsed.append(
            AlwaysLora(
                repo=_need(item, "repo", str, param=f"always_loras[{i}].repo"),
                file=_need(item, "file", str, param=f"always_loras[{i}].file"),
                strength=float(strength),
            )
        )
    return tuple(parsed)


def _parse_embeddings(data: dict) -> tuple[StackEmbedding, ...]:
    if "embeddings" not in data:
        return ()
    raw = data["embeddings"]
    if not isinstance(raw, list):
        raise InvalidRequestError("embeddings must be a list of tables", param="embeddings")
    parsed: list[StackEmbedding] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise InvalidRequestError(
                f"embeddings[{i}] must be a table",
                param="embeddings",
            )
        as_file = _optional(item, "as_file", str, param=f"embeddings[{i}].as_file")
        parsed.append(
            StackEmbedding(
                repo=_need(item, "repo", str, param=f"embeddings[{i}].repo"),
                file=_need(item, "file", str, param=f"embeddings[{i}].file"),
                as_file=as_file,
            )
        )
    return tuple(parsed)


def _parse_basalt(table: dict) -> StackBasalt:
    defaults = StackBasalt()
    profile = table.get("expert_profile", defaults.expert_profile)
    if not isinstance(profile, str) or Path(profile).name != profile or not profile.endswith(".prof"):
        raise InvalidRequestError("basalt.expert_profile must be a profile filename", param="basalt.expert_profile")
    vision = table.get("vision", defaults.vision)
    if vision not in ("cpu", "dynamic"):
        raise InvalidRequestError("basalt.vision must be cpu or dynamic", param="basalt.vision")
    ple_io = table.get("ple_io", defaults.ple_io)
    if ple_io not in ("ram", "direct", "off"):
        raise InvalidRequestError("basalt.ple_io must be ram, direct or off", param="basalt.ple_io")
    return StackBasalt(
        expert_profile=profile, vision=vision,
        resident_experts=_optional_bool(table, "resident_experts", param="basalt.resident_experts",
                                        default=defaults.resident_experts),
        ple_io=None if ple_io == "off" else ple_io,
        video=_optional_bool(table, "video", param="basalt.video", default=defaults.video),
    )


def _stack_from_data(data: dict) -> Stack | MayaStack:
    family = _need(data, "family", str, param="family")
    if family not in _FAMILIES:
        raise InvalidRequestError(
            f"family must be one of {', '.join(sorted(_FAMILIES))}",
            param="family",
        )
    if family in {"text-maya", "text-llama", "text-basalt"}:
        backend = family.removeprefix("text-")
        maya = _table(data, backend)
        context = _need(maya, "context", int, param=f"{backend}.context")
        maximum = 1048576 if backend == "basalt" else 262144
        if type(context) is not int or not 1024 <= context <= maximum:
            raise InvalidRequestError(f"{backend}.context must be between 1024 and {maximum}", param=f"{backend}.context")
        return MayaStack(
            id=_need(data, "id", str, param="id"), family=family,
            model=_need(maya, "model", str, param=f"{backend}.model"),
            mmproj="" if backend == "basalt" else _need(maya, "mmproj", str, param="maya.mmproj"), context=context,
            engine=backend, basalt=_parse_basalt(maya) if backend == "basalt" else StackBasalt(),
        )
    weights = _table(data, "weights")
    limits = _table(data, "limits")
    if family == "h3v-comfy":
        return _comfy_stack(data, weights, limits)
    llama = _table(data, "llama")
    sd = _table(data, "sd")
    pup = _table(data, "pup")
    shared = dict(
        pup_repo=_need(weights, "pup_repo", str, param="weights.pup_repo"),
        pup_file=_need(weights, "pup_file", str, param="weights.pup_file"),
        mmproj_file=_need(weights, "mmproj_file", str, param="weights.mmproj_file"),
        prompts_file=_need(weights, "prompts_file", str, param="weights.prompts_file"),
    )
    hires_upscaler = ""
    hires_width = None
    hires_height = None
    min_frames = None
    max_frames = None
    default_frames = None
    if family in {"klein", "h3", "h3v-sdcpp", "qwen"}:
        _forbid_keys(weights, _KLEIN_MIX_WEIGHTS, family=family, prefix="weights.")
        if family == "klein" and "always_loras" in data:
            raise InvalidRequestError(
                "always_loras is not valid for family klein",
                param="always_loras",
            )
        if family == "klein" and "embeddings" in data:
            raise InvalidRequestError(
                "embeddings is not valid for family klein",
                param="embeddings",
            )
        stack_weights = StackWeights(
            **shared,
            te_repo=_need(weights, "te_repo", str, param="weights.te_repo"),
            te_file=_need(weights, "te_file", str, param="weights.te_file"),
            te_vision_file=_optional(weights, "te_vision_file", str, param="weights.te_vision_file"),
            dit_repo=_need(weights, "dit_repo", str, param="weights.dit_repo"),
            dit_file=_need(weights, "dit_file", str, param="weights.dit_file"),
            vae_repo=_need(weights, "vae_repo", str, param="weights.vae_repo"),
            vae_file=_need(weights, "vae_file", str, param="weights.vae_file"),
        )
        if family != "h3v-sdcpp":
            _forbid_keys(weights, _H3_AUDIO_KEYS, family=family, prefix="weights.")
            _forbid_keys(weights, _H3_HIRES_KEYS, family=family, prefix="weights.")
        else:
            stack_weights = replace(
                stack_weights,
                audio_vae_repo=_need(weights, "audio_vae_repo", str, param="weights.audio_vae_repo"),
                audio_vae_file=_need(weights, "audio_vae_file", str, param="weights.audio_vae_file"),
                hires_upscaler_repo=_need(
                    weights, "hires_upscaler_repo", str, param="weights.hires_upscaler_repo"
                ),
                hires_upscaler_file=_need(
                    weights, "hires_upscaler_file", str, param="weights.hires_upscaler_file"
                ),
                hires_upscaler_as_file=_optional(
                    weights, "hires_upscaler_as_file", str, param="weights.hires_upscaler_as_file"
                ),
            )
            hires_upscaler = _need(sd, "hires_upscaler", str, param="sd.hires_upscaler")
            hires_width = _need(sd, "hires_width", int, param="sd.hires_width")
            hires_height = _need(sd, "hires_height", int, param="sd.hires_height")
            min_frames = _need(limits, "min_frames", int, param="limits.min_frames")
            max_frames = _need(limits, "max_frames", int, param="limits.max_frames")
            default_frames = _need(limits, "default_frames", int, param="limits.default_frames")
        always_loras = _parse_always_loras(data) if family in {"h3", "h3v-sdcpp"} else ()
        embeddings = _parse_embeddings(data) if family in {"h3", "h3v-sdcpp"} else ()
        clip_skip = _optional(sd, "clip_skip", int, param="sd.clip_skip")
        if "negative_prompt" in sd:
            value = sd["negative_prompt"]
            if not isinstance(value, str):
                raise InvalidRequestError("sd.negative_prompt must be a string", param="sd.negative_prompt")
            negative_prompt = value
        else:
            negative_prompt = ""
        prompt_prefix = _optional(sd, "prompt_prefix", str, param="sd.prompt_prefix")
        if prompt_prefix is None:
            prompt_prefix = ""
    else:
        _forbid_keys(weights, _SDXL_MIX_WEIGHTS, family=family, prefix="weights.")
        stack_weights = StackWeights(
            **shared,
            checkpoint_repo=_need(weights, "checkpoint_repo", str, param="weights.checkpoint_repo"),
            checkpoint_file=_need(weights, "checkpoint_file", str, param="weights.checkpoint_file"),
        )
        always_loras = _parse_always_loras(data)
        embeddings = _parse_embeddings(data)
        clip_skip = _need(sd, "clip_skip", int, param="sd.clip_skip")
        negative_prompt = _need(sd, "negative_prompt", str, param="sd.negative_prompt")
        prompt_prefix = _optional(sd, "prompt_prefix", str, param="sd.prompt_prefix")
        if prompt_prefix is None:
            prompt_prefix = ""
    vae_tiling = _optional_bool(sd, "vae_tiling", param="sd.vae_tiling")
    vae_tile_size_raw = _optional(sd, "vae_tile_size", str, param="sd.vae_tile_size")
    vae_tile_size = (
        _parse_vae_tile_size(vae_tile_size_raw, param="sd.vae_tile_size")
        if vae_tile_size_raw
        else None
    )
    overlap_raw = _optional(sd, "vae_tile_overlap", (int, float), param="sd.vae_tile_overlap")
    vae_tile_overlap = float(overlap_raw) if overlap_raw is not None else None
    if vae_tile_overlap is not None and not 0 <= vae_tile_overlap <= 0.5:
        raise InvalidRequestError(
            "sd.vae_tile_overlap must be between 0 and 0.5",
            param="sd.vae_tile_overlap",
        )
    if not vae_tiling and (vae_tile_size is not None or vae_tile_overlap is not None):
        raise InvalidRequestError(
            "sd.vae_tile_size and sd.vae_tile_overlap require vae_tiling = true",
            param="sd.vae_tiling",
        )
    strength_raw = _optional(sd, "default_strength", (int, float), param="sd.default_strength")
    default_strength = float(strength_raw) if strength_raw is not None else None
    if default_strength is not None and not 0 <= default_strength <= 1:
        raise InvalidRequestError(
            "sd.default_strength must be between 0 and 1",
            param="sd.default_strength",
        )
    return Stack(
        id=_need(data, "id", str, param="id"),
        family=family,
        weights=stack_weights,
        llama=StackLlama(
            ngl=_need(llama, "ngl", int, param="llama.ngl"),
            ctx=_need(llama, "ctx", int, param="llama.ctx"),
            mmproj_offload=(_optional_bool(llama, "mmproj_offload", param="llama.mmproj_offload")
                                        if "mmproj_offload" in llama else True),
        ),
        sd=StackSd(
            cfg_scale=float(_need(sd, "cfg_scale", (int, float), param="sd.cfg_scale")),
            sampling_method=_need(sd, "sampling_method", str, param="sd.sampling_method"),
            clip_skip=clip_skip,
            negative_prompt=negative_prompt,
            prompt_prefix=prompt_prefix,
            offload_to_cpu=_optional_bool(sd, "offload_to_cpu", param="sd.offload_to_cpu"),
            max_vram=_optional(sd, "max_vram", int, param="sd.max_vram"),
            sigmas=_optional(sd, "sigmas", str, param="sd.sigmas"),
            hires_upscaler=hires_upscaler,
            hires_width=hires_width,
            hires_height=hires_height,
            model_args=_optional(sd, "model_args", str, param="sd.model_args"),
            scheduler=_optional(sd, "scheduler", str, param="sd.scheduler"),
            vae_tiling=vae_tiling,
            vae_tile_size=vae_tile_size,
            vae_tile_overlap=vae_tile_overlap,
            force_sdxl_vae_conv_scale=_optional_bool(
                sd, "force_sdxl_vae_conv_scale", param="sd.force_sdxl_vae_conv_scale"
            ),
            backend=_optional(sd, "backend", str, param="sd.backend"),
            diffusion_fa=_optional_bool(sd, "diffusion_fa", param="sd.diffusion_fa"),
            default_strength=default_strength,
        ),
        limits=_parse_limits(limits, family=family, min_frames=min_frames, max_frames=max_frames, default_frames=default_frames),
        pup=StackPup(
            max_tokens=_need(pup, "max_tokens", int, param="pup.max_tokens"),
            presence_penalty=float(
                _need(pup, "presence_penalty", (int, float), param="pup.presence_penalty")
            ),
            i2i_scaffold=_need(pup, "i2i_scaffold", str, param="pup.i2i_scaffold"),
            caption_format=_parse_caption_format(pup),
            auto_expand=_optional_bool(pup, "auto_expand", param="pup.auto_expand"),
        ),
        always_loras=always_loras,
        embeddings=embeddings,
    )



def _parse_comfy_loras(comfy: dict) -> tuple[ComfyLora, ...]:
    rows = _optional(comfy, "loras", list, param="comfy.loras")
    loras = []
    ids = {"base"}
    for row in rows or []:
        if not isinstance(row, dict):
            raise InvalidRequestError("comfy.loras entries must be tables", param="comfy.loras")
        lora_id = _need(row, "id", str, param="comfy.loras.id")
        if lora_id in ids:
            raise InvalidRequestError("comfy.loras IDs must be unique and cannot be base", param="comfy.loras.id")
        ids.add(lora_id)
        label = _need(row, "label", str, param="comfy.loras.label")
        filename = _need(row, "file", str, param="comfy.loras.file")
        strength = _need(row, "strength", (int, float), param="comfy.loras.strength")
        if not 0 <= strength <= 2:
            raise InvalidRequestError("comfy.loras strength must be 0–2", param="comfy.loras.strength")
        loras.append(ComfyLora(lora_id, label, filename, float(strength)))
    return tuple(loras)


def _parse_comfy(comfy: dict, workflow: str) -> StackComfy:
    cols = _optional(comfy, "tile_cols", int, param="comfy.tile_cols")
    rows = _optional(comfy, "tile_rows", int, param="comfy.tile_rows")
    overlap = _optional(comfy, "tile_overlap", int, param="comfy.tile_overlap")
    fade = _optional(comfy, "tile_fade", int, param="comfy.tile_fade")
    noise = _optional(comfy, "masked_area_noise", (int, float), param="comfy.masked_area_noise")
    if cols is None:
        cols = 2
    if rows is None:
        rows = 1
    if overlap is None:
        overlap = 128
    if fade is None:
        fade = 64
    if noise is None:
        noise = 0.08
    if cols < 1 or cols > 9:
        raise InvalidRequestError("comfy.tile_cols must be 1-9", param="comfy.tile_cols")
    if rows < 1 or rows > 9:
        raise InvalidRequestError("comfy.tile_rows must be 1-9", param="comfy.tile_rows")
    if overlap < 0 or overlap % 32:
        raise InvalidRequestError("comfy.tile_overlap must be a multiple of 32", param="comfy.tile_overlap")
    if fade < 0 or fade % 32:
        raise InvalidRequestError("comfy.tile_fade must be a multiple of 32", param="comfy.tile_fade")
    if fade > overlap:
        raise InvalidRequestError("comfy.tile_fade must be <= tile_overlap", param="comfy.tile_fade")
    noise_f = float(noise)
    if noise_f < 0.0 or noise_f > 1.0:
        raise InvalidRequestError("comfy.masked_area_noise must be 0-1", param="comfy.masked_area_noise")
    size = _optional(comfy, "ref_image_size", str, param="comfy.ref_image_size")
    if size is None:
        size = "max"
    if size not in {"match", "max"}:
        raise InvalidRequestError("comfy.ref_image_size must be match or max", param="comfy.ref_image_size")
    refiner = comfy.get('refiner', 'mmh3')
    if refiner not in ('mmh3', 'synctile'):
        raise InvalidRequestError('expected mmh3 or synctile', param='comfy.refiner')
    refiner_steps = _optional(comfy, "refiner_steps", int, param="comfy.refiner_steps")
    if refiner_steps is None:
        refiner_steps = 6
    if not 1 <= refiner_steps <= 12 or "refiner_steps" in comfy and type(comfy["refiner_steps"]) is not int:
        raise InvalidRequestError("comfy.refiner_steps must be an integer from 1 to 12", param="comfy.refiner_steps")
    return StackComfy(
        workflow=workflow,
        refiner=refiner,
        refiner_steps=refiner_steps,
        tile_cols=cols,
        tile_rows=rows,
        tile_overlap=overlap,
        tile_fade=fade,
        masked_area_noise=noise_f,
        ref_image_size=size,
        loras=_parse_comfy_loras(comfy),
    )


def _comfy_stack(data: dict, weights: dict, limits: dict) -> Stack:
    comfy = _table(data, "comfy")
    workflow = _need(comfy, "workflow", str, param="comfy.workflow")
    path = repo_root() / workflow
    if not path.is_file():
        raise InvalidRequestError("comfy workflow file is missing", param="comfy.workflow")
    stack_weights = StackWeights(
        pup_repo="",
        pup_file="",
        mmproj_file="",
        prompts_file="",
        dit_repo=_need(weights, "dit_repo", str, param="weights.dit_repo"),
        dit_file=_need(weights, "dit_file", str, param="weights.dit_file"),
        vae_repo=_need(weights, "vae_repo", str, param="weights.vae_repo"),
        vae_file=_need(weights, "vae_file", str, param="weights.vae_file"),
        audio_vae_repo=_need(weights, "audio_vae_repo", str, param="weights.audio_vae_repo"),
        audio_vae_file=_need(weights, "audio_vae_file", str, param="weights.audio_vae_file"),
        te_repo=_need(weights, "te_repo", str, param="weights.te_repo"),
        te_file=_need(weights, "te_file", str, param="weights.te_file"),
        hires_upscaler_repo=_optional(
            weights, "hires_upscaler_repo", str, param="weights.hires_upscaler_repo"
        ),
        hires_upscaler_file=_optional(
            weights, "hires_upscaler_file", str, param="weights.hires_upscaler_file"
        ),
        hires_upscaler_as_file=_optional(
            weights, "hires_upscaler_as_file", str, param="weights.hires_upscaler_as_file"
        ),
        semantic_bridge_repo=_optional(
            weights, "semantic_bridge_repo", str, param="weights.semantic_bridge_repo"
        ),
        semantic_bridge_file=_optional(
            weights, "semantic_bridge_file", str, param="weights.semantic_bridge_file"
        ),
    )
    return Stack(
        id=_need(data, "id", str, param="id"),
        family="h3v-comfy",
        weights=stack_weights,
        llama=StackLlama(ngl=0, ctx=0),
        sd=StackSd(cfg_scale=1.0, sampling_method="euler"),
        limits=_parse_limits(
            limits,
            family="h3v-comfy",
            min_frames=_need(limits, "min_frames", int, param="limits.min_frames"),
            max_frames=_need(limits, "max_frames", int, param="limits.max_frames"),
            default_frames=_need(limits, "default_frames", int, param="limits.default_frames"),
        ),
        pup=StackPup(max_tokens=0, presence_penalty=0.0, i2i_scaffold="", caption_format="default"),
        comfy=_parse_comfy(comfy, workflow),
    )


def _load_stack_file(path: Path) -> Stack | MayaStack:
    try:
        data = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise InvalidRequestError(f"invalid stack file {path.name}", param="id") from exc
    try:
        return _stack_from_data(data)
    except InvalidRequestError as exc:
        raise InvalidRequestError(f"{path.name}: {exc.message}", param=exc.param) from exc


def list_stacks() -> list[Stack | MayaStack]:
    root = stacks_dir()
    if not root.is_dir():
        return []
    stacks: list[Stack | MayaStack] = []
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


def load_stack(stack_id: str) -> Stack | MayaStack:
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
