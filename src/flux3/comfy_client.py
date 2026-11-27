from __future__ import annotations

import copy
import json
import os
import time
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

from flux3.errors import ServerError
from flux3.checkpoints import publish_shot
from flux3.comfy_dependencies import comfy_dependencies
from flux3.source import SourceStore, replay_source, workflow_sha256
from flux3.lora import LoraSpec
from flux3.stack import Stack, repo_root
from flux3.video import align_video_dim, avi_to_mp4, mp4_first_frame_jpeg


def load_workflow(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as trans:
        raise ServerError(f"invalid comfy workflow: {trans}", status_code=503) from trans
    if not isinstance(data, dict) or not data:
        raise ServerError("comfy workflow is empty", status_code=503)
    return data


def _is_link(value: object) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str)


def _axis_tile(total: int, count: int, overlap: int) -> tuple[int, int]:
    if count <= 1:
        return total, 0
    tile = align_video_dim((total + overlap * (count - 1)) / count)
    if tile >= total:
        return total, 0
    return tile, overlap


def patch_workflow(
    workflow: dict,
    *,
    prompt: str,
    width: int,
    height: int,
    frames: int,
    steps: int,
    seed: int | None,
    first_frame_name: str | None = None,
    last_frame_name: str | None = None,
    mode: str = "generate",
    ref_image_names: list[str] | None = None,
    loras: tuple[LoraSpec, ...] = (),
    tile_cols: int = 2,
    tile_rows: int = 1,
    tile_overlap: int = 128,
    tile_fade: int = 64,
    masked_area_noise: float = 0.08,
    ref_image_size: str = "max",
    refiner_steps: int = 6,
) -> dict:
    graph = copy.deepcopy(workflow)
    duration = round(frames / 24, 4)
    stage2_w = align_video_dim(width)
    stage2_h = align_video_dim(height)
    stage1_w = align_video_dim(stage2_w / 2)
    stage1_h = align_video_dim(stage2_h / 2)
    tile_w, overlap_w = _axis_tile(stage2_w, tile_cols, tile_overlap)
    tile_h, overlap_h = _axis_tile(stage2_h, tile_rows, tile_overlap)
    fade_w = min(tile_fade, overlap_w) if overlap_w else 0
    fade_h = min(tile_fade, overlap_h) if overlap_h else 0
    seam_noise = masked_area_noise if (overlap_w or overlap_h) else 0.0
    for node in graph.values():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue
        class_type = str(node.get("class_type") or "")
        if "prompt" in inputs and "unet_name" in inputs:
            inputs["prompt"] = prompt
            inputs["width"] = stage1_w
            inputs["height"] = stage1_h
            if not _is_link(inputs.get("steps")):
                inputs["steps"] = steps
            inputs["value_1"] = duration
            if seed is not None and "noise_seed" in inputs:
                inputs["noise_seed"] = seed
            continue
        title = ""
        meta = node.get("_meta")
        if isinstance(meta, dict) and isinstance(meta.get("title"), str):
            title = meta["title"].lower()
        if title == "positive" or class_type in {"CLIPTextEncode", "MiniMaxH3DistilledImageToVideo"}:
            if "text" in inputs and not _is_link(inputs.get("text")):
                inputs["text"] = prompt
            if "prompt" in inputs and not _is_link(inputs.get("prompt")):
                inputs["prompt"] = prompt
        if class_type == "MiniMaxH3DistilledImageToVideo" and title == "positive":
            if "width" in inputs and not _is_link(inputs.get("width")):
                inputs["width"] = stage1_w
            if "height" in inputs and not _is_link(inputs.get("height")):
                inputs["height"] = stage1_h
        elif class_type == "MiniMaxH3DistilledImageToVideo":
            if "width" in inputs and not _is_link(inputs.get("width")):
                inputs["width"] = stage2_w
            if "height" in inputs and not _is_link(inputs.get("height")):
                inputs["height"] = stage2_h
        if class_type == "MMH3LatentUpscaleWithModelParams":
            if "width" in inputs and not _is_link(inputs.get("width")):
                inputs["width"] = stage2_w
            if "height" in inputs and not _is_link(inputs.get("height")):
                inputs["height"] = stage2_h
        if class_type == "MMH3SpatialSplitParams":
            if "upscale_width" in inputs and not _is_link(inputs.get("upscale_width")):
                inputs["upscale_width"] = stage2_w
            if "upscale_height" in inputs and not _is_link(inputs.get("upscale_height")):
                inputs["upscale_height"] = stage2_h
            if "tile_width" in inputs and not _is_link(inputs.get("tile_width")):
                inputs["tile_width"] = tile_w
            if "tile_height" in inputs and not _is_link(inputs.get("tile_height")):
                inputs["tile_height"] = tile_h
            if "grid_cols" in inputs and not _is_link(inputs.get("grid_cols")):
                inputs["grid_cols"] = tile_cols
            if "grid_rows" in inputs and not _is_link(inputs.get("grid_rows")):
                inputs["grid_rows"] = tile_rows
            if "spatial_w_overlap" in inputs and not _is_link(inputs.get("spatial_w_overlap")):
                inputs["spatial_w_overlap"] = overlap_w
            if "spatial_h_overlap" in inputs and not _is_link(inputs.get("spatial_h_overlap")):
                inputs["spatial_h_overlap"] = overlap_h
            if "fade_width" in inputs and not _is_link(inputs.get("fade_width")):
                inputs["fade_width"] = fade_w
            if "fade_height" in inputs and not _is_link(inputs.get("fade_height")):
                inputs["fade_height"] = fade_h
            if "masked_area_noise" in inputs and not _is_link(inputs.get("masked_area_noise")):
                inputs["masked_area_noise"] = seam_noise
        if class_type == "PrimitiveFloat" and "duration" in title:
            if "value" in inputs and not _is_link(inputs.get("value")):
                inputs["value"] = duration
        if class_type == "RandomNoise" and seed is not None:
            if "noise_seed" in inputs and not _is_link(inputs.get("noise_seed")):
                inputs["noise_seed"] = seed
        if class_type == "BasicScheduler":
            is_stage2 = "stage 2" in title
            if "steps" in inputs and not _is_link(inputs.get("steps")):
                inputs["steps"] = refiner_steps if is_stage2 else steps
        if seed is not None and "seed" in inputs and not _is_link(inputs.get("seed")):
            inputs["seed"] = seed
    if any(spec.strength for spec in loras):
        _patch_model_loras(graph, loras)

    if first_frame_name or last_frame_name:
        used = {int(nid) for nid in graph if str(nid).isdigit()}
        next_id = (max(used) + 1) if used else 201
        positive = None
        for nid, node in graph.items():
            if not isinstance(node, dict):
                continue
            if str(node.get("class_type") or "") != "MiniMaxH3DistilledImageToVideo":
                continue
            title = ""
            meta = node.get("_meta")
            if isinstance(meta, dict) and isinstance(meta.get("title"), str):
                title = meta["title"].lower()
            if title == "positive" or positive is None:
                positive = node
                if title == "positive":
                    break
        if positive is None:
            raise ServerError("comfy workflow has no MiniMaxH3DistilledImageToVideo node", status_code=503)
        inputs = positive.setdefault("inputs", {})
        if first_frame_name:
            fid = str(next_id)
            next_id += 1
            graph[fid] = {
                "class_type": "LoadImage",
                "inputs": {"image": first_frame_name},
                "_meta": {"title": "first_frame"},
            }
            inputs["first_frame"] = [fid, 0]
        if last_frame_name:
            lid = str(next_id)
            graph[lid] = {
                "class_type": "LoadImage",
                "inputs": {"image": last_frame_name},
                "_meta": {"title": "last_frame"},
            }
            inputs["last_frame"] = [lid, 0]
    if mode == "reference":
        names = [n for n in (ref_image_names or []) if n]
        if not names:
            raise ServerError("reference mode needs at least one ref image", status_code=400)
        used = {int(nid) for nid in graph if str(nid).isdigit()}
        next_id = (max(used) + 1) if used else 201
        loaders = []
        for i, name in enumerate(names[:9]):
            nid = str(next_id)
            next_id += 1
            graph[nid] = {
                "class_type": "LoadImage",
                "inputs": {"image": name},
                "_meta": {"title": f"Picture {i + 1}"},
            }
            loaders.append([nid, 0])
        tags = " ".join(f"<Picture {i + 1}>" for i in range(len(loaders)))
        for node in graph.values():
            if not isinstance(node, dict):
                continue
            if str(node.get("class_type") or "") != "MiniMaxH3DistilledImageToVideo":
                continue
            inputs = node.setdefault("inputs", {})
            node["class_type"] = "MiniMaxH3ReferenceToVideo"
            for key in ("distilled_adapter", "alpha", "magnitude_match", "first_frame", "last_frame"):
                inputs.pop(key, None)
            text = str(inputs.get("prompt") or prompt)
            if "<Picture" not in text:
                text = tags + "\n" + text
            inputs["prompt"] = text
            inputs["ref_image_size"] = ref_image_size if ref_image_size in {"match", "max"} else "max"
            for i, link in enumerate(loaders):
                inputs[f"ref_images.ref_image_{i}"] = link
    return graph


def _patch_model_loras(graph: dict, loras: tuple[LoraSpec, ...]) -> None:
    unet_ids = {
        node_id for node_id, node in graph.items()
        if isinstance(node, dict) and node.get("class_type") == "UNETLoader"
    }
    targets = []
    for node in graph.values():
        if not isinstance(node, dict) or node.get("class_type") != "ModelAttentionBackend":
            continue
        inputs = node.get("inputs", {})
        link = inputs.get("model")
        if _is_link(link) and link[0] in unet_ids and link[1] == 0:
            targets.append(inputs)
    if len(targets) != 1:
        raise ServerError("comfy workflow needs one UNETLoader → ModelAttentionBackend link for LoRAs", status_code=503)

    model = targets[0]["model"]
    next_id = max((int(node_id) for node_id in graph if node_id.isdigit()), default=200) + 1
    for spec in loras:
        if spec.strength == 0:
            continue
        filename = spec.name
        if not filename.endswith((".safetensors", ".ckpt")):
            filename += ".safetensors"
        node_id = str(next_id)
        next_id += 1
        graph[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": model, "lora_name": filename, "strength_model": spec.strength},
        }
        model = [node_id, 0]
    targets[0]["model"] = model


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


def _comfy_root() -> Path:
    return Path(os.environ.get("FLUX3_COMFY_ROOT") or (repo_root() / "vendor" / "comfyui"))


def _comfy_output_dir() -> Path:
    override = os.environ.get("FLUX3_COMFY_OUTPUT_DIR")
    return Path(override) if override else _comfy_root() / "output"


def _item_path(item: dict) -> Path | None:
    folder = item.get("fullpath") or item.get("abs_path")
    if isinstance(folder, str) and Path(folder).is_file():
        return Path(folder)
    filename = item.get("filename")
    if not isinstance(filename, str) or not filename:
        return None
    sub = item.get("subfolder") or ""
    directory = item.get("output_directory")
    bases: list[Path] = []
    if isinstance(directory, str) and directory:
        bases.append(Path(directory))
    bases.append(_comfy_output_dir())
    for base in bases:
        path = base / str(sub) / filename
        if path.is_file():
            return path
    return None


def _output_file(entry: dict) -> Path | None:
    outputs = entry.get("outputs")
    if not isinstance(outputs, dict):
        return None
    found: list[Path] = []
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
                path = _item_path(item)
                if path is not None:
                    found.append(path)
    for path in found:
        if "UltimateUpscale" in path.name:
            return path
    return found[0] if found else None


def _checkpoint_files(entry: dict) -> list[Path]:
    found: list[Path] = []
    def walk(value: object) -> None:
        if isinstance(value, dict):
            filename = value.get("filename")
            if isinstance(filename, str) and ("checkpoint" in str(value.get("stage", "")).lower() or filename.startswith("ckpt_")):
                path = _item_path(value)
                if path is not None and path not in found:
                    found.append(path)
            for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    walk(entry.get("outputs", {}))
    return found


def _checkpoint_ids(entry: dict) -> dict[str, str]:
    ids: dict[str, str] = {}
    def walk(value: object) -> None:
        if isinstance(value, dict):
            name, stage = value.get("filename"), value.get("stage")
            if isinstance(name, str) and name.startswith("ckpt_") and isinstance(stage, str): ids[stage] = name
            for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    walk(entry.get("outputs", {}))
    return ids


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
        self._last_source_id: str | None = None

    @property
    def last_source_id(self) -> str | None:
        return self._last_source_id

    def _upload_image(self, image: Image.Image, name: str) -> tuple[str, bytes]:
        buf = BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        data = buf.getvalue()
        posted = self._http.post(
            f"{self._base}/upload/image",
            files={"image": (name, data, "image/png")},
            data={"overwrite": "true", "type": "input"},
        )
        if posted.status_code >= 400:
            raise ServerError(f"comfy upload failed: {posted.text[:300]}", status_code=502)
        body = posted.json()
        filename = body.get("name")
        if not isinstance(filename, str) or not filename:
            raise ServerError("comfy upload returned no name", status_code=502)
        return filename, data

    def replay_submission(self, source_id: str) -> str:
        """Restore a source package, re-upload inputs, remap loaders, and submit it."""
        record = replay_source(source_id, expected_dependencies={"stack_id": self._stack.id})
        graph = record["workflow"]
        saved = record["metadata"]["dependencies"]
        if saved.get("workflow_sha256") != workflow_sha256(graph):
            raise ValueError("source workflow hash missing or mismatched")
        if "model_files" not in saved or "runtime" not in saved:
            raise ValueError("source has no verifiable Comfy dependencies")
        current = comfy_dependencies(graph, _comfy_root())
        mismatched = [key for key, value in current.items() if saved.get(key) != value]
        if mismatched:
            raise ValueError(f"source Comfy dependencies changed: {', '.join(mismatched)}")

        names = record["replay"]["inputs"]
        loaders = [
            node["inputs"] for node in graph.values()
            if node.get("class_type") == "LoadImage"
            and isinstance(node["inputs"].get("image"), str)
        ]
        if {inputs["image"] for inputs in loaders} != names.keys():
            raise ValueError("source inputs do not match the saved LoadImage nodes")
        remap = {}
        for name, data in names.items():
            posted = self._http.post(f"{self._base}/upload/image", files={"image": (Path(name).name, data, "image/png")}, data={"overwrite": "false", "type": "input"})
            if posted.status_code >= 400:
                raise ServerError(f"comfy replay upload failed: {posted.text[:300]}", status_code=502)
            uploaded = posted.json().get("name")
            if not isinstance(uploaded, str) or not uploaded:
                raise ServerError("comfy replay upload returned no name", status_code=502)
            remap[name] = uploaded
        for inputs in loaders:
            inputs["image"] = remap[inputs["image"]]
        response = self._http.post(f"{self._base}/prompt", json={"prompt": graph, "client_id": "flux3-replay"})
        if response.status_code >= 400:
            raise ServerError(f"comfy replay prompt failed: {response.text[:300]}", status_code=502)
        prompt_id = response.json().get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            raise ServerError("comfy replay prompt returned no prompt_id", status_code=502)
        return prompt_id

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
        refiner: str | None = None,
        refiner_steps: int | None = None,
        loras: tuple[LoraSpec, ...] = (),
    ) -> tuple[bytes, bytes, int, int, str | None]:
        self._last_source_id = None
        path = self._stack.workflow_path()
        if path is None:
            raise ServerError("comfy workflow is not configured", status_code=503)
        first_name = None
        last_name = None
        ref_names: list[str] = []
        source_inputs: list[tuple[str, bytes]] = []

        def upload(image: Image.Image, filename: str) -> str:
            name, data = self._upload_image(image, filename)
            source_inputs.append((name, data))
            return name

        if mode == "reference":
            for i, image in enumerate((ref_images or [])[:9]):
                ref_names.append(upload(image, f"flux3-ref-{i}.png"))
        else:
            if first_frame is not None:
                first_name = upload(first_frame, "flux3-first.png")
            if last_frame is not None:
                last_name = upload(last_frame, "flux3-last.png")
        tiles = self._stack.comfy
        graph = patch_workflow(
            load_workflow(path),
            prompt=prompt,
            width=width,
            height=height,
            frames=frames,
            steps=steps,
            seed=seed,
            first_frame_name=first_name,
            last_frame_name=last_name,
            mode=mode,
            ref_image_names=ref_names or None,
            loras=loras,
            tile_cols=tiles.tile_cols,
            tile_rows=tiles.tile_rows,
            tile_overlap=tiles.tile_overlap,
            tile_fade=tiles.tile_fade,
            masked_area_noise=tiles.masked_area_noise,
            ref_image_size=tiles.ref_image_size,
            refiner_steps=tiles.refiner_steps if refiner_steps is None else refiner_steps,
        )
        if (refiner or tiles.refiner) == 'synctile':
            from flux3.synctile import configure_synctile
            configure_synctile(graph)
        return self._render_graph(graph, source_inputs, prompt, seed, frames, path)

    def _render_graph(self, graph, source_inputs, prompt, seed, frames, path, *,
                      source_metadata=None):
        dependencies = comfy_dependencies(graph, _comfy_root())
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
                        checkpoint_id = None
                        source_id = None
                        ids = _checkpoint_ids(entry)
                        if set(ids) == {"stage1", "refined"}:
                            checkpoint_id = publish_shot(ids, {"prompt": prompt, "stack": self._stack.id, "seed": seed, "frames": frames})
                        source_id = SourceStore().create(
                            workflow=graph,
                            inputs=source_inputs,
                            metadata={
                                "prompt": prompt,
                                "stack": self._stack.id,
                                "seed": seed,
                                "frames": frames,
                                "checkpoint_id": checkpoint_id,
                                **(source_metadata or {}),
                                "dependencies": {
                                    "stack_id": self._stack.id,
                                    "workflow_sha256": workflow_sha256(graph),
                                    **dependencies,
                                    "models": asdict(self._stack.weights),
                                    "workflow_path": str(path),
                                },
                            },
                            mp4=mp4,
                        )
                        self._last_source_id = source_id
                        return mp4, poster, 24, frames, checkpoint_id
            time.sleep(self._poll_s)
        raise ServerError("timed out waiting for comfy job", status_code=504)
