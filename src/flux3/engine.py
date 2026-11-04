from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image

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


class DiffusersEngine:
    def __init__(self) -> None:
        self._ready = False

    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        raise ServerError(
            "DiffusersEngine.load is not implemented yet",
            status_code=503,
        )

    def generate(self, *args, **kwargs):
        raise ServerError("model is still loading", status_code=503)

    def edit(self, *args, **kwargs):
        raise ServerError("model is still loading", status_code=503)
