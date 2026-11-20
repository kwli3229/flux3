from __future__ import annotations

import base64
import io
import time
from pathlib import Path

import httpx
from PIL import Image

from flux3.errors import ServerError
from flux3.lora import LoraSpec, resolve_lora_filename
from flux3.stack import Stack
from flux3.video import FLASH_4_SIGMAS, avi_to_mp4, mp4_first_frame_jpeg


def _png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_png_b64(image: Image.Image, *, invert: bool) -> str:
    gray = image.convert("L")
    if invert:
        gray = Image.eval(gray, lambda p: 255 - p)
    buf = io.BytesIO()
    gray.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SdClient:
    def __init__(
        self,
        base_url: str,
        *,
        stack: Stack,
        http: httpx.Client | None = None,
        poll_s: float = 0.5,
        timeout_s: float = 600.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._stack = stack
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
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
        strength: float | None = None,
        mask: Image.Image | None = None,
        inpainting_mask_invert: bool = False,
    ) -> bytes:
        stack = self._stack
        body: dict = {
            "prompt": prompt,
            "output_format": "png",
            "sample_params": {
                "sample_method": stack.sd.sampling_method,
                "sample_steps": steps,
                "guidance": {"txt_cfg": stack.sd.cfg_scale},
            },
        }
        if stack.sd.scheduler:
            body["sample_params"]["scheduler"] = stack.sd.scheduler
        if width is not None:
            body["width"] = width
        if height is not None:
            body["height"] = height
        if seed is not None:
            body["seed"] = seed
        if stack.family == "sdxl":
            body["negative_prompt"] = (
                stack.sd.negative_prompt if negative_prompt is None else negative_prompt
            )
            if stack.sd.clip_skip is not None:
                body["clip_skip"] = stack.sd.clip_skip
            lora_items = [
                {"path": Path(item.file).name, "multiplier": item.strength}
                for item in stack.always_loras
            ]
            lora_items.extend(
                {"path": resolve_lora_filename(spec), "multiplier": spec.strength} for spec in loras
            )
            body["lora"] = lora_items
            if images:
                body["init_image"] = _png_b64(images[0])
                if strength is not None:
                    body["strength"] = strength
                elif stack.sd.default_strength is not None:
                    body["strength"] = stack.sd.default_strength
        else:
            if stack.family == "qwen":
                body["negative_prompt"] = (
                    stack.sd.negative_prompt if negative_prompt is None else negative_prompt
                )
            if stack.always_loras:
                lora_items = [
                    {"path": Path(item.file).name, "multiplier": item.strength}
                    for item in stack.always_loras
                ]
                lora_items.extend(
                    {"path": resolve_lora_filename(spec), "multiplier": spec.strength} for spec in loras
                )
                body["lora"] = lora_items
            if images:
                body["ref_images"] = [_png_b64(im) for im in images]
        if mask is not None:
            if not images:
                raise ServerError("mask requires an image", status_code=500)
            body["init_image"] = _png_b64(images[0])
            body["mask_image"] = _mask_png_b64(mask, invert=inpainting_mask_invert)
            body["strength"] = 1.0 if strength is None else strength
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

    def video(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        frames: int,
        timeout_s: float | None = None,
    ) -> tuple[bytes, bytes, int, int]:
        stack = self._stack
        body: dict = {
            "prompt": prompt,
            "width": width,
            "height": height,
            "video_frames": frames,
            "fps": 24,
            "output_format": "avi",
            "sample_params": {
                "sample_method": stack.sd.sampling_method,
                "sample_steps": steps,
                "guidance": {"txt_cfg": stack.sd.cfg_scale},
            },
            "hires": {
                "enabled": True,
                "upscaler": stack.sd.hires_upscaler,
                "target_width": stack.sd.hires_width,
                "target_height": stack.sd.hires_height,
                "steps": steps,
            },
        }
        if stack.sd.sigmas == "hyperflow-h3-flash-4":
            sigmas = list(FLASH_4_SIGMAS)
            body["sample_params"]["custom_sigmas"] = sigmas
            body["hires"]["custom_sigmas"] = sigmas
        if seed is not None:
            body["seed"] = seed
        timeout = 1800.0 if timeout_s is None else timeout_s
        try:
            queued = self._http.post(f"{self._base}/sdcpp/v1/vid_gen", json=body)
            queued.raise_for_status()
            job_id = queued.json()["id"]
            deadline = time.monotonic() + timeout
            while time.monotonic() <= deadline:
                job = self._http.get(f"{self._base}/sdcpp/v1/jobs/{job_id}")
                job.raise_for_status()
                payload = job.json()
                status = payload.get("status")
                if status == "completed":
                    result = payload["result"]
                    b64 = result["b64_json"]
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    blob = avi_to_mp4(base64.b64decode(b64))
                    poster = mp4_first_frame_jpeg(blob)
                    fps = int(result.get("fps") or 24)
                    frame_count = int(result.get("frame_count") or frames)
                    return blob, poster, fps, frame_count
                if status in {"failed", "cancelled"}:
                    err = (payload.get("error") or {}).get("message") or status
                    raise ServerError(f"sd-server job {status}: {err}", status_code=500)
                time.sleep(self._poll_s)
            raise ServerError("timed out waiting for sd-server", status_code=500)
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(f"sd-server failed: {exc}", status_code=500) from exc

