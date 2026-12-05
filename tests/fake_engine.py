from __future__ import annotations

import threading
from io import BytesIO

from PIL import Image

from flux3.constants import MODEL_ID
from flux3.engine import EngineResult, VideoResult
from flux3.errors import InvalidRequestError, ServerError
from flux3.lora import LoraSpec
from flux3.stack import load_stack

_DEFAULT_STACK = load_stack(MODEL_ID)


def tiny_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (1, 1), (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


def tiny_jpeg_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (8, 8), (20, 40, 60)).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


class FakeEngine:
    def __init__(self) -> None:
        self.generate_calls: list[dict] = []
        self.edit_calls: list[dict] = []
        self.caption_calls: list[dict] = []
        self.video_calls: list[dict] = []
        self.stack_id = MODEL_ID
        try:
            self.stack = load_stack(MODEL_ID)
        except InvalidRequestError:
            self.stack = _DEFAULT_STACK
        self.switch_calls: list[str] = []

    def is_ready(self) -> bool:
        return True

    def is_loaded(self) -> bool:
        return self.is_ready()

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
        if self.stack.family in {"h3v-sdcpp", "h3v-comfy"}:
            raise InvalidRequestError(
                "image generate is not supported on this stack",
                param="family",
            )
        self.generate_calls.append(
            {
                "prompt": prompt,
                "width": width,
                "height": height,
                "seed": seed,
                "steps": steps,
                "loras": loras,
                "negative_prompt": negative_prompt,
            }
        )
        return EngineResult(
            png=tiny_png_bytes(),
            revised_prompt=f"upsampled: {prompt}",
            width=width,
            height=height,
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
        if self.stack.family in {"h3v-sdcpp", "h3v-comfy"}:
            raise InvalidRequestError(
                "image edit is not supported on this stack",
                param="family",
            )
        self.edit_calls.append(
            {
                "prompt": prompt,
                "n_images": len(images),
                "width": width,
                "height": height,
                "seed": seed,
                "steps": steps,
                "loras": loras,
                "negative_prompt": negative_prompt,
                "strength": strength,
                "mask": mask,
                "inpainting_mask_invert": inpainting_mask_invert,
            }
        )
        if width is None or height is None:
            width, height = images[0].size
        return EngineResult(
            png=tiny_png_bytes(),
            revised_prompt=f"upsampled: {prompt}",
            width=width,
            height=height,
        )

    def caption(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        format: str | None = None,
    ) -> str:
        if self.stack.family == "h3v-comfy":
            raise InvalidRequestError(
                "caption is not supported on this stack",
                param="family",
            )
        resolved = format if format else self.stack.pup.caption_format
        self.caption_calls.append(
            {"prompt": prompt, "n_images": len(images), "format": resolved}
        )
        return f"caption: {prompt}" if prompt else "caption: describe"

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
        self.video_calls.append(
            {
                "prompt": prompt,
                "width": width,
                "height": height,
                "seed": seed,
                "steps": steps,
                "frames": frames,
                "refiner": refiner,
                "refiner_steps": refiner_steps,
                "loras": loras,
                "mode": mode,
                "ref_images": None if not ref_images else [im.size for im in ref_images],
                "first_frame": None if first_frame is None else first_frame.size,
                "last_frame": None if last_frame is None else last_frame.size,
            }
        )
        stack = self.stack
        return VideoResult(
            webm=b"webm-fixture",
            poster=tiny_jpeg_bytes(),
            revised_prompt=prompt,
            width=stack.sd.hires_width or width,
            height=stack.sd.hires_height or height,
            fps=24,
            frame_count=frames,
        )

    def switch(self, stack_id: str) -> None:
        self.switch_calls.append(stack_id)
        self.stack_id = stack_id
        try:
            self.stack = load_stack(stack_id)
        except InvalidRequestError:
            pass


class LoadingEngine(FakeEngine):
    def is_ready(self) -> bool:
        return False

    def generate(self, *args, **kwargs) -> EngineResult:
        raise ServerError("model is still loading", status_code=503)

    def edit(self, *args, **kwargs) -> EngineResult:
        raise ServerError("model is still loading", status_code=503)

    def caption(self, *args, **kwargs) -> str:
        raise ServerError("model is still loading", status_code=503)

    def video(self, *args, **kwargs) -> VideoResult:
        raise ServerError("model is still loading", status_code=503)


class BoomEngine(FakeEngine):
    def generate(self, *args, **kwargs) -> EngineResult:
        raise ServerError("pipeline crashed", status_code=500)

    def edit(self, *args, **kwargs) -> EngineResult:
        raise ServerError("pipeline crashed", status_code=500)

    def caption(self, *args, **kwargs) -> str:
        raise ServerError("pipeline crashed", status_code=500)

    def video(self, *args, **kwargs) -> VideoResult:
        raise ServerError("pipeline crashed", status_code=500)


class BlockingEngine(FakeEngine):
    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def generate(self, *args, **kwargs) -> EngineResult:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise ServerError("BlockingEngine timed out", status_code=500)
        return super().generate(*args, **kwargs)

    def edit(self, *args, **kwargs) -> EngineResult:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise ServerError("BlockingEngine timed out", status_code=500)
        return super().edit(*args, **kwargs)

    def caption(self, *args, **kwargs) -> str:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise ServerError("BlockingEngine timed out", status_code=500)
        return super().caption(*args, **kwargs)
