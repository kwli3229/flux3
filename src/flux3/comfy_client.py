from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import httpx

from flux3.errors import ServerError
from flux3.stack import Stack
from flux3.video import avi_to_mp4, mp4_first_frame_jpeg


def load_workflow(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as trans:
        raise ServerError(f"invalid comfy workflow: {trans}", status_code=503) from trans
    if not isinstance(data, dict) or not data:
        raise ServerError("comfy workflow is empty", status_code=503)
    return data


def patch_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int | None,
) -> dict:
    graph = copy.deepcopy(workflow)
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        title = ""
        meta = node.get("_meta")
        if isinstance(meta, dict) and isinstance(meta.get("title"), str):
            title = meta["title"].lower()
        class_type = str(node.get("class_type") or "")
        if title == "positive" or class_type == "CLIPTextEncode":
            if "text" in inputs:
                inputs["text"] = prompt
        if "width" in inputs:
            inputs["width"] = width
        if "height" in inputs:
            inputs["height"] = height
        if "frames" in inputs:
            inputs["frames"] = frames
        if "steps" in inputs:
            inputs["steps"] = steps
        if seed is not None and "seed" in inputs:
            inputs["seed"] = seed
    return graph


def _history_error(entry: dict) -> str | None:
    status = entry.get("status")
    if isinstance(status, dict):
        messages = status.get("messages")
        if isinstance(messages, list):
            for item in messages:
                if isinstance(item, list) and item and item[0] == "execution_error":
                    return str(item)
        if status.get("status_str") == "error":
            return str(status)
    return None


def _output_file(entry: dict) -> Path | None:
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return None
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for key in ("gifs", "videos", "images"):
            items = node_out.get(key)
            if not isinstance(items, list):
                continue
            for item in items:
                if not isinstance(item, dict):
                    continue
                folder = item.get("fullpath") or item.get("abs_path")
                if isinstance(folder, str) and Path(folder).is_file():
                    return Path(folder)
                filename = item.get("filename")
                directory = item.get("output_directory")
                sub = item.get("subfolder") or ""
                if isinstance(filename, str) and isinstance(directory, str):
                    path = Path(directory) / str(sub) / filename
                    if path.is_file():
                        return path
    return None


def _to_mp4(raw: bytes) -> bytes:
    if len(raw) >= 8 and raw[4:8] == b"ftyp":
        return raw
    return avi_to_mp4(raw)


class ComfyClient:
    def __init__(
        self,
        base_url: str,
        stack: Stack,
        *,
        http: httpx.Client | None = None,
        poll_s: float = 1.0,
        timeout_s: float = 1800.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._stack = stack
        self._http = http or httpx.Client(base_url=self._base, timeout=30.0)
        self._poll_s = poll_s
        self._timeout_s = timeout_s

    def video(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        frames: int,
    ) -> tuple[bytes, bytes, int, int]:
        path = self._stack.workflow_path()
        if path is None:
            raise ServerError("comfy workflow is not configured", status_code=503)
        graph = patch_workflow(
            load_workflow(path),
            prompt=prompt,
            width=width,
            height=height,
            frames=frames,
            steps=steps,
            seed=seed,
        )
        posted = self._http.post(
            f"{self._base}/prompt",
            json={"prompt": graph, "client_id": "flux3"},
        )
        if posted.status_code >= 400:
            raise ServerError(f"comfy prompt failed: {posted.text[:300]}", status_code=502)
        body = posted.json()
        prompt_id = body.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ServerError("comfy prompt returned no prompt_id", status_code=502)
        deadline = time.monotonic() + self._timeout_s
        while time.monotonic() <= deadline:
            hist = self._http.get(f"{self._base}/history/{prompt_id}")
            if hist.status_code == 200:
                payload = hist.json()
                entry = payload.get(prompt_id) if isinstance(payload, dict) else None
                if isinstance(entry, dict):
                    err = _history_error(entry)
                    if err:
                        raise ServerError(f"comfy job failed: {err}", status_code=502)
                    out = _output_file(entry)
                    if out is not None:
                        raw = out.read_bytes()
                        mp4 = _to_mp4(raw)
                        poster = mp4_first_frame_jpeg(mp4)
                        return mp4, poster, 24, frames
            time.sleep(self._poll_s)
        raise ServerError("timed out waiting for comfy job", status_code=504)
