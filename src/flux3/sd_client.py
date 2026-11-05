from __future__ import annotations

import base64
import io
import time

import httpx
from PIL import Image

from flux3.errors import ServerError


def _png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SdClient:
    def __init__(
        self,
        base_url: str,
        *,
        http: httpx.Client | None = None,
        poll_s: float = 0.5,
        timeout_s: float = 600.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=600.0)
        self._poll_s = poll_s
        self._timeout_s = timeout_s

    def generate(
        self,
        *,
        prompt: str,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        images: list[Image.Image] | None,
    ) -> bytes:
        body: dict = {
            "prompt": prompt,
            "output_format": "png",
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": steps,
                "guidance": {"txt_cfg": 1.0},
            },
        }
        if width is not None:
            body["width"] = width
        if height is not None:
            body["height"] = height
        if seed is not None:
            body["seed"] = seed
        if images:
            body["ref_images"] = [_png_b64(im) for im in images]
        try:
            queued = self._http.post(f"{self._base}/sdcpp/v1/img_gen", json=body)
            queued.raise_for_status()
            job_id = queued.json()["id"]
            deadline = time.monotonic() + self._timeout_s
            while time.monotonic() <= deadline:
                job = self._http.get(f"{self._base}/sdcpp/v1/jobs/{job_id}")
                job.raise_for_status()
                payload = job.json()
                status = payload.get("status")
                if status == "completed":
                    b64 = payload["result"]["images"][0]["b64_json"]
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    return base64.b64decode(b64)
                if status in {"failed", "cancelled"}:
                    err = (payload.get("error") or {}).get("message") or status
                    raise ServerError(f"sd-server job {status}: {err}", status_code=500)
                time.sleep(self._poll_s)
            raise ServerError("timed out waiting for sd-server", status_code=500)
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(f"sd-server failed: {exc}", status_code=500) from exc
