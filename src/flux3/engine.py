from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from flux3.constants import HF_MODEL_ID
from flux3.errors import ServerError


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
    ) -> EngineResult: ...


def _use_fp8(torch_mod) -> bool:
    major, minor = torch_mod.cuda.get_device_capability()
    return (major, minor) >= (8, 9)


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


class DiffusersEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False
        self._pipe = None
        self._device = os.environ.get("FLUX3_DEVICE", "cuda")

    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        import torch
        from diffusers import ModularPipeline

        if self._device != "cuda" or not torch.cuda.is_available():
            raise ServerError(
                "CUDA is required (FLUX3_DEVICE=cuda)",
                status_code=503,
            )
        try:
            pipe = ModularPipeline.from_pretrained(HF_MODEL_ID)
            dtypes = {"vae": torch.float32, "default": torch.bfloat16}
            if _use_fp8(torch):
                try:
                    from diffusers import BFLQuantizationConfig, Flux3Transformer2DModel

                    transformer = Flux3Transformer2DModel.from_single_file(
                        f"https://huggingface.co/{HF_MODEL_ID}/blob/main/variants/fp8r/model.safetensors",
                        config=HF_MODEL_ID,
                        subfolder="transformer",
                        quantization_config=BFLQuantizationConfig(
                            compute_dtype=torch.bfloat16
                        ),
                        dtype=torch.bfloat16,
                    )
                    pipe.load_components(dtype=dtypes)
                    pipe.update_components(transformer=transformer)
                except Exception:
                    pipe.load_components(dtype=dtypes)
            else:
                pipe.load_components(dtype=dtypes)
            pipe.to("cuda")
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(
                f"failed to load Klein weights: {exc}",
                status_code=503,
            ) from exc
        self._pipe = pipe
        self._ready = True

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
    ) -> EngineResult:
        return self._run(
            prompt,
            images=None,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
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
    ) -> EngineResult:
        rgb = [im.convert("RGB") for im in images]
        return self._run(
            prompt,
            images=rgb,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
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
    ) -> EngineResult:
        if not self._ready or self._pipe is None:
            raise ServerError("model is still loading", status_code=503)
        import torch

        kwargs: dict = {
            "prompt": prompt,
            "num_inference_steps": steps,
            "output": ["images", "prompt"],
        }
        if width is not None:
            kwargs["width"] = width
        if height is not None:
            kwargs["height"] = height
        if images:
            kwargs["image"] = images
        if seed is not None:
            kwargs["generator"] = torch.Generator(device="cuda").manual_seed(seed)
        with self._lock:
            try:
                out = self._pipe(**kwargs)
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc
        image = out["images"][0]
        caption = out["prompt"] if isinstance(out["prompt"], str) else str(out["prompt"])
        out_w, out_h = image.size
        return EngineResult(
            png=_png_bytes(image),
            revised_prompt=caption,
            width=width if width is not None else out_w,
            height=height if height is not None else out_h,
        )
