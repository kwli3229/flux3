from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
from PIL import Image

from flux3.errors import ServerError


def load_system_prompts(path: str) -> dict[str, str]:
    data = json.loads(Path(path).read_text())
    return {"t2i": data["t2i"], "i2i": data["i2i"]}


def _png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class PupClient:
    def __init__(
        self,
        base_url: str,
        *,
        prompts: dict[str, str],
        max_tokens: int,
        presence_penalty: float,
        i2i_scaffold: str,
        http: httpx.Client | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._prompts = prompts
        self._max_tokens = max_tokens
        self._presence_penalty = presence_penalty
        self._i2i_scaffold = i2i_scaffold
        self._http = http or httpx.Client(timeout=120.0)

    def upsample(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        *,
        system: str | None = None,
        user: str | None = None,
    ) -> str:
        if images:
            content: list | str = [
                *[
                    {"type": "image_url", "image_url": {"url": _png_data_url(im)}}
                    for im in images
                ],
                {
                    "type": "text",
                    "text": user if user is not None else self._i2i_scaffold.format(instruction=prompt),
                },
            ]
            sys_text = self._prompts["i2i"] if system is None else system
        else:
            content = prompt
            sys_text = self._prompts["t2i"]
        try:
            response = self._http.post(
                f"{self._base}/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": sys_text},
                        {"role": "user", "content": content},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "temperature": 0,
                    "presence_penalty": self._presence_penalty,
                    "max_tokens": self._max_tokens,
                },
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"] or ""
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(f"prompt upsampler failed: {exc}", status_code=500) from exc
        text = text.replace("<|im_end|>", "").strip()
        if not text:
            raise ServerError("prompt upsampler returned an empty caption", status_code=500)
        return text
