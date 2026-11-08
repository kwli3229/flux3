from __future__ import annotations

import atexit
import io
import threading
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from flux3.errors import Flux3Error, ServerError
from flux3.lora import LoraSpec, append_lora_tags, resolve_loras, strip_lora_tags
from flux3.pup_client import PupClient, load_system_prompts
from flux3.sd_client import SdClient
from flux3.supervisor import ChildServers, start_children
from flux3.weights import download_weights


@dataclass(frozen=True)
class EngineResult:
    png: bytes
    revised_prompt: str
    width: int
    height: int


class Engine(Protocol):
    def is_ready(self) -> bool: ...

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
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
    ) -> EngineResult: ...

    def caption(self, prompt: str, images: list[Image.Image]) -> str: ...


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
        atexit.register(self.close)

    def is_ready(self) -> bool:
        children = self._children
        return self._ready and children is not None and children.alive()

    def load(self) -> None:
        try:
            weights = download_weights()
            prompts = load_system_prompts(weights.prompts)
            children = start_children(weights)
            self._children = children
            self._pup = PupClient(children.llama_url, prompts=prompts)
            self._sd = SdClient(children.sd_url)
        except ServerError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ServerError(f"failed to start GGUF engines: {exc}", status_code=503) from exc
        self._ready = True

    def close(self) -> None:
        self._ready = False
        if self._children is not None:
            self._children.stop()
            self._children = None
        self._pup = None
        self._sd = None

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
    ) -> EngineResult:
        return self._run(
            prompt,
            images=None,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            loras=loras,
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
        )

    def caption(self, prompt: str, images: list[Image.Image]) -> str:
        if not self.is_ready():
            raise ServerError("model is still loading", status_code=503)
        with self._lock:
            if not self.is_ready():
                raise ServerError("model is still loading", status_code=503)
            pup = self._pup
            if pup is None:
                raise ServerError("model is still loading", status_code=503)
            try:
                return pup.upsample(prompt, images=images)
            except Flux3Error:
                raise
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc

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
    ) -> EngineResult:
        if not self.is_ready():
            raise ServerError("model is still loading", status_code=503)
        with self._lock:
            if not self.is_ready():
                raise ServerError("model is still loading", status_code=503)
            pup = self._pup
            sd = self._sd
            if pup is None or sd is None:
                raise ServerError("model is still loading", status_code=503)
            try:
                resolve_loras(loras)
                clean = strip_lora_tags(prompt)
                caption = pup.upsample(clean, images=images)
                png = sd.generate(
                    prompt=append_lora_tags(caption, loras),
                    width=width,
                    height=height,
                    seed=seed,
                    steps=steps,
                    images=images,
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
