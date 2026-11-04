from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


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
