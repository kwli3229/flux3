from __future__ import annotations

import threading
from io import BytesIO

from PIL import Image

from flux3.constants import MODEL_ID
from flux3.engine import EngineResult
from flux3.errors import ServerError
from flux3.lora import LoraSpec


def tiny_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (1, 1), (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class FakeEngine:
    def __init__(self) -> None:
        self.generate_calls: list[dict] = []
        self.edit_calls: list[dict] = []
        self.caption_calls: list[dict] = []
        self.stack_id = MODEL_ID
        self.switch_calls: list[str] = []

    def is_ready(self) -> bool:
        return True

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
        self.generate_calls.append(
            {
                "prompt": prompt,
                "width": width,
                "height": height,
                "seed": seed,
                "steps": steps,
                "loras": loras,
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
    ) -> EngineResult:
        self.edit_calls.append(
            {
                "prompt": prompt,
                "n_images": len(images),
                "width": width,
                "height": height,
                "seed": seed,
                "steps": steps,
                "loras": loras,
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

    def caption(self, prompt: str, images: list[Image.Image]) -> str:
        self.caption_calls.append({"prompt": prompt, "n_images": len(images)})
        return f"caption: {prompt}" if prompt else "caption: describe"

    def switch(self, stack_id: str) -> None:
        self.switch_calls.append(stack_id)
        self.stack_id = stack_id


class LoadingEngine(FakeEngine):
    def is_ready(self) -> bool:
        return False

    def generate(self, *args, **kwargs) -> EngineResult:
        raise ServerError("model is still loading", status_code=503)

    def edit(self, *args, **kwargs) -> EngineResult:
        raise ServerError("model is still loading", status_code=503)

    def caption(self, *args, **kwargs) -> str:
        raise ServerError("model is still loading", status_code=503)


class BoomEngine(FakeEngine):
    def generate(self, *args, **kwargs) -> EngineResult:
        raise ServerError("pipeline crashed", status_code=500)

    def edit(self, *args, **kwargs) -> EngineResult:
        raise ServerError("pipeline crashed", status_code=500)

    def caption(self, *args, **kwargs) -> str:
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
