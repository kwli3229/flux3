from __future__ import annotations

import atexit
import io
import os
import threading
from dataclasses import dataclass
from typing import Protocol

import httpx
from PIL import Image

from flux3.captions import format_yaml_caption, load_caption_format
from flux3.constants import MODEL_ID
from flux3.errors import Flux3Error, InvalidRequestError, ServerError
from flux3.lora import LoraSpec, append_lora_tags, resolve_loras, strip_lora_tags
from flux3.comfy_client import ComfyClient
from flux3.pup_client import PupClient, load_system_prompts
from flux3.sd_client import SdClient
from flux3.stack import MayaStack, Stack, load_stack
from flux3.supervisor import ChildServers, start_children, start_maya
from flux3.weights import download_weights


@dataclass(frozen=True)
class EngineResult:
    png: bytes
    revised_prompt: str
    width: int
    height: int


@dataclass(frozen=True)
class VideoResult:
    webm: bytes
    poster: bytes
    revised_prompt: str
    width: int
    height: int
    fps: int
    frame_count: int
    checkpoint_id: str | None = None
    source_id: str | None = None


class Engine(Protocol):
    stack_id: str
    stack: Stack | MayaStack

    def chat_backend(self) -> tuple[MayaStack, str]: ...

    def is_ready(self) -> bool: ...

    def is_loaded(self) -> bool: ...

    def continue_shot(self, **options) -> dict: ...

    def switch(self, stack_id: str) -> None: ...

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
    ) -> EngineResult: ...

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
        strength: float | None = None,
        mask: Image.Image | None = None,
        inpainting_mask_invert: bool = False,
    ) -> EngineResult: ...

    def caption(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        format: str | None = None,
    ) -> str: ...

    def video(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        frames: int,
        first_frame: Image.Image | None = None,
        last_frame: Image.Image | None = None,
        mode: str = "generate",
        ref_images: list[Image.Image] | None = None,
        loras: tuple[LoraSpec, ...] = (),
        refiner: str | None = None,
        refiner_steps: int | None = None,
    ) -> VideoResult: ...


def _png_size(png: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png)) as image:
        return image.size


class GGUFEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False
        self._children: ChildServers | None = None
        self._pup: PupClient | None = None
        self._sd: SdClient | None = None
        self._comfy: ComfyClient | None = None
        self._stack: Stack | MayaStack | None = None
        self.stack_id = MODEL_ID
        atexit.register(self.close)

    @property
    def stack(self) -> Stack | MayaStack:
        if self._stack is None:
            raise ServerError("model is still loading", status_code=503)
        return self._stack

    def is_ready(self) -> bool:
        children = self._children
        return self._ready and children is not None and children.alive()

    def is_loaded(self) -> bool:
        """Report weight residency separately from readiness to accept requests."""
        children, stack = self._children, self._stack
        if not self.is_ready():
            return False
        if not isinstance(stack, MayaStack) or stack.engine != "basalt":
            return True
        if children is None or not children.maya_url:
            return False
        try:
            response = httpx.get(f"{children.maya_url}/health", timeout=1.0, trust_env=False)
            response.raise_for_status()
            health = response.json()
        except (httpx.HTTPError, ValueError):
            return False
        return (isinstance(health, dict) and health.get("loaded") is True
                and self._children is children and self._stack is stack and self.is_ready())

    def load(self, stack_id: str | None = None) -> None:
        name = stack_id or os.environ.get("FLUX3_STACK") or MODEL_ID
        try:
            stack = load_stack(name)
        except InvalidRequestError as exc:
            raise ServerError(exc.message, status_code=503) from exc
        with self._lock:
            if self._children is not None:
                self._children.stop()
                self._children = None
            self._pup = None
            self._sd = None
            self._comfy = None
            self._load_unlocked(stack)

    def switch(self, stack_id: str) -> None:
        if stack_id == self.stack_id and self.is_ready():
            return
        stack = load_stack(stack_id)
        self._ready = False
        with self._lock:
            if self._children is not None:
                self._children.stop()
                self._children = None
            self._pup = None
            self._sd = None
            self._comfy = None
            self._load_unlocked(stack)

    def chat_backend(self) -> tuple[MayaStack, str]:
        children, stack = self._children, self._stack
        if not self._ready or children is None or not children.alive():
            raise ServerError("model is still loading", status_code=503)
        if not isinstance(stack, MayaStack) or not children.maya_url:
            raise InvalidRequestError("chat completions require loading a text-maya stack", param="model")
        return stack, children.maya_url

    def _load_unlocked(self, stack: Stack | MayaStack) -> None:
        self._ready = False
        try:
            if isinstance(stack, MayaStack):
                self._children = start_maya(stack)
                self.stack_id = stack.id
                self._stack = stack
                self._ready = True
                return
            weights = download_weights(stack)
            children = start_children(stack, weights)
            self._children = children
            if stack.family == "h3v-comfy":
                self._comfy = ComfyClient(children.comfy_url, stack=stack)
                self._pup = None
                self._sd = None
            else:
                prompts = load_system_prompts(weights.prompts)
                self._pup = PupClient(
                    children.llama_url,
                    prompts=prompts,
                    max_tokens=stack.pup.max_tokens,
                    presence_penalty=stack.pup.presence_penalty,
                    i2i_scaffold=stack.pup.i2i_scaffold,
                )
                self._sd = SdClient(children.sd_url, stack=stack)
                self._comfy = None
            self.stack_id = stack.id
        except ServerError:
            self._close_unlocked()
            raise
        except Exception as exc:
            self._close_unlocked()
            raise ServerError(f"failed to start GGUF engines: {exc}", status_code=503) from exc
        self._stack = stack
        self._ready = True

    def continue_shot(self, *, parent_source_id, prompt, frames, seed, still_bytes, **options):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import fcntl
        from flux3.longtake import Segments, STACK, append
        from flux3.source import SourceStore

        segments = Segments()
        parent = segments.from_source(parent_source_id)
        with self._lock, TemporaryDirectory() as directory, (segments.root/'.render.lock').open('a') as guard:
            if self.stack_id != STACK or not self.is_ready():
                raise ServerError('10Eros stack no longer active', status_code=409)
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            stills = []
            for i, raw in enumerate(still_bytes):
                path = Path(directory)/f'{i}.img'; path.write_bytes(raw); stills.append(path)
            if self._comfy is None:
                raise ServerError('active stack has no Comfy worker', status_code=409)
            child = append(segments, parent['segment_id'], prompt, frames, seed,
                           resident_client=self._comfy, stills=stills, **options)
        from flux3.video import export_black_overlap
        sources = SourceStore()
        manifest = sources.load(child['source_id']); dims = manifest['workflow']['164']['inputs']
        export_black_overlap(sources.root / child['source_id'] / manifest['output']['stored_name'],
                             child['overlap_frames'])
        return dict(source_id=child['source_id'], checkpoint_id=child['checkpoint_id'],
                    postflight='black_overlap', frame_count=frames, added_frames=frames-child['overlap_frames'],
                    overlap_frames=child['overlap_frames'], cut_frames=child['cut_frames'],
                    seed=manifest['metadata']['seed'], size=f"{dims['width']}x{dims['height']}", fps=24,
                    output_format='mp4', mime_type='video/mp4', data=[{'revised_prompt':prompt}])

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        self._ready = False
        if self._children is not None:
            self._children.stop()
            self._children = None
        self._pup = None
        self._sd = None
        self._comfy = None
        self._stack = None

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
    ) -> EngineResult:
        return self._run(
            prompt,
            images=None,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            loras=loras,
            negative_prompt=negative_prompt,
        )

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
        strength: float | None = None,
        mask: Image.Image | None = None,
        inpainting_mask_invert: bool = False,
    ) -> EngineResult:
        rgb = [im.convert("RGB") for im in images]
        ref_w, ref_h = rgb[0].size
        if width is None:
            width = ref_w
        if height is None:
            height = ref_h
        return self._run(
            prompt,
            images=rgb,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            loras=loras,
            negative_prompt=negative_prompt,
            strength=strength,
            mask=mask,
            inpainting_mask_invert=inpainting_mask_invert,
        )

    def caption(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        format: str | None = None,
    ) -> str:
        with self._lock:
            if self._stack is not None and self._stack.family == "h3v-comfy":
                raise InvalidRequestError(
                    "caption is not supported on this stack",
                    param="family",
                )
            pup = self._pup
            children = self._children
            if pup is None or children is None or not children.alive():
                raise ServerError("model is still loading", status_code=503)
            try:
                default = "default"
                if self._stack is not None:
                    default = self._stack.pup.caption_format
                name = format.strip() if format and str(format).strip() else default
                system = load_caption_format(name)
                user = None
                if name == "yaml":
                    change = prompt.strip()
                    if change:
                        user = (
                            f"Modification: {change}\n"
                            "Write the YAML as a standalone scene after that change. "
                            "Name people by how they look in this result (a young woman, …). "
                            "Never write the same, from the first, or any back-reference."
                        )
                    else:
                        user = (
                            "Caption the attached image as it appears, as if this is the only image. "
                            "Name people by how they look. Never write the same, from the first, or any back-reference."
                        )
                text = pup.upsample(prompt, images=images, system=system, user=user)
                if name == "yaml":
                    return format_yaml_caption(text)
                return text
            except Flux3Error:
                raise
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc

    def video(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        frames: int,
        first_frame: Image.Image | None = None,
        last_frame: Image.Image | None = None,
        mode: str = "generate",
        ref_images: list[Image.Image] | None = None,
        loras: tuple[LoraSpec, ...] = (),
        refiner: str | None = None,
        refiner_steps: int | None = None,
    ) -> VideoResult:
        with self._lock:
            children = self._children
            if children is None or not children.alive():
                raise ServerError("model is still loading", status_code=503)
            try:
                family = self._stack.family if self._stack is not None else "klein"
                if family == "h3v-comfy":
                    comfy = self._comfy
                    if comfy is None:
                        raise ServerError("model is still loading", status_code=503)
                    if mode == "reference" and not ref_images:
                        raise InvalidRequestError(
                            "at least one ref_image is required",
                            param="ref_image",
                        )
                    webm, poster, fps, frame_count, checkpoint_id = comfy.video(
                        prompt=prompt,
                        width=width,
                        height=height,
                        seed=seed,
                        steps=steps,
                        frames=frames,
                        first_frame=first_frame,
                        last_frame=last_frame,
                        mode=mode,
                        ref_images=ref_images,
                        **({'refiner': refiner} if refiner else {}),
                        **({'refiner_steps': refiner_steps} if refiner_steps is not None else {}),
                        loras=loras,
                    )
                    source_id = comfy.last_source_id
                    out_w, out_h = width, height
                elif family == "h3v-sdcpp":
                    sd = self._sd
                    if sd is None:
                        raise ServerError("model is still loading", status_code=503)
                    if first_frame is not None or last_frame is not None:
                        param = "first_frame" if first_frame is not None else "last_frame"
                        raise InvalidRequestError(
                            f"{param} is not supported",
                            param=param,
                        )
                    if mode == "reference" or ref_images:
                        raise InvalidRequestError(
                            "reference is not supported on this stack",
                            param="mode",
                        )
                    webm, poster, fps, frame_count = sd.video(
                        prompt=prompt,
                        width=width,
                        height=height,
                        seed=seed,
                        steps=steps,
                        frames=frames,
                    )
                    stack = self._stack
                    out_w = stack.sd.hires_width if stack is not None else None
                    out_h = stack.sd.hires_height if stack is not None else None
                else:
                    raise InvalidRequestError(
                        "video generate is not supported on this stack",
                        param="family",
                    )
            except Flux3Error:
                raise
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc
        return VideoResult(
            webm=webm,
            poster=poster,
            revised_prompt=prompt,
            width=out_w if out_w is not None else width,
            height=out_h if out_h is not None else height,
            fps=fps,
            frame_count=frame_count,
            checkpoint_id=checkpoint_id if family == "h3v-comfy" else None,
            source_id=source_id if family == "h3v-comfy" else None,
        )

    def _run(
        self,
        prompt: str,
        *,
        images: list[Image.Image] | None,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
        strength: float | None = None,
        mask: Image.Image | None = None,
        inpainting_mask_invert: bool = False,
    ) -> EngineResult:
        with self._lock:
            pup = self._pup
            sd = self._sd
            children = self._children
            if pup is None or sd is None or children is None or not children.alive():
                raise ServerError("model is still loading", status_code=503)
            try:
                family = self._stack.family if self._stack is not None else "klein"
                if family in {"h3v-sdcpp", "h3v-comfy"}:
                    raise InvalidRequestError(
                        "image generate is not supported on this stack",
                        param="family",
                    )
                resolve_loras(loras)
                clean = strip_lora_tags(prompt)
                if family in {"sdxl", "h3", "qwen"}:
                    if family == "h3" and self._stack.pup.auto_expand:
                        clean = pup.upsample(clean, images=images)
                    prefix = (self._stack.sd.prompt_prefix if self._stack is not None else "").strip()
                    if prefix and prefix.lower() not in clean.lower():
                        caption = f"{prefix} {clean}".strip()
                    else:
                        caption = clean
                    png = sd.generate(
                        prompt=caption,
                        width=width,
                        height=height,
                        seed=seed,
                        steps=steps,
                        images=images,
                        loras=loras,
                        negative_prompt=negative_prompt,
                        strength=strength,
                        mask=mask,
                        inpainting_mask_invert=inpainting_mask_invert,
                    )
                else:
                    caption = pup.upsample(clean, images=images)
                    png = sd.generate(
                        prompt=append_lora_tags(caption, loras),
                        width=width,
                        height=height,
                        seed=seed,
                        steps=steps,
                        images=images,
                        mask=mask,
                        inpainting_mask_invert=inpainting_mask_invert,
                        strength=strength if mask is not None else None,
                    )
                out_w, out_h = _png_size(png)
            except Flux3Error:
                raise
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc
        return EngineResult(
            png=png,
            revised_prompt=caption,
            width=width if width is not None else out_w,
            height=height if height is not None else out_h,
        )
