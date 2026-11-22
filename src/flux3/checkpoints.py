"""Read durable H3 checkpoint records without requiring torch at import time."""
from __future__ import annotations
import json
import os
import re
from pathlib import Path
from typing import Any


def _read_tensor_bundle(path: Path, structure: Any) -> Any:
    from safetensors.torch import load_file
    from comfy.nested_tensor import NestedTensor
    tensors = load_file(str(path))
    def unpack(value):
        if isinstance(value, dict) and "__tensor__" in value: return tensors[value["__tensor__"]]
        if isinstance(value, dict) and "__nested__" in value: return NestedTensor([unpack(x) for x in value["__nested__"]])
        if isinstance(value, dict) and "__dict__" in value: return {k: unpack(v) for k, v in value["__dict__"]}
        if isinstance(value, dict) and "__list__" in value: return [unpack(x) for x in value["__list__"]]
        if isinstance(value, dict) and "__tuple__" in value: return tuple(unpack(x) for x in value["__tuple__"])
        return value
    return unpack(structure)


def checkpoint_root() -> Path:
    return Path(os.environ.get("FLUX3_CHECKPOINT_DIR", "~/.cache/flux3/checkpoints")).expanduser()

def _safe_id(value: str) -> bool:
    return bool(re.fullmatch(r"ckpt_[0-9a-f]{32}", value))

def load_checkpoint(checkpoint_id: str, root: Path | None = None) -> dict[str, Any]:
    if not _safe_id(checkpoint_id): raise FileNotFoundError(checkpoint_id)
    directory = (root or checkpoint_root()) / checkpoint_id
    metadata = json.loads((directory / "metadata.json").read_text())
    if metadata.get("checkpoint_id") != checkpoint_id: raise ValueError("checkpoint id mismatch")
    if metadata.get("kind") == "shot":
        stages = metadata.get("stages")
        if not isinstance(stages, list) or len(stages) != 2:
            raise ValueError("invalid shot checkpoint")
        return {"checkpoint_id": checkpoint_id, "metadata": metadata, "stages": stages}
    tensor_path = directory / "tensors.safetensors"
    if not tensor_path.is_file(): raise FileNotFoundError(tensor_path)
    return {"checkpoint_id": checkpoint_id, "metadata": metadata, "tensors_path": tensor_path, "payload": metadata["structure"]}

def reconstruct_checkpoint(checkpoint_id: str, root: Path | None = None) -> Any:
    record = load_checkpoint(checkpoint_id, root)
    if "stages" in record:
        return {"stage1": reconstruct_checkpoint(record["stages"][0], root), "refined": reconstruct_checkpoint(record["stages"][1], root)}
    return _read_tensor_bundle(record["tensors_path"], record["payload"])

def publish_shot(stage_ids: dict[str, str], metadata: dict[str, Any], root: Path | None = None) -> str:
    if set(stage_ids) != {"stage1", "refined"}:
        raise ValueError("shot requires stage1 and refined checkpoints")
    root = (root or checkpoint_root()); root.mkdir(parents=True, exist_ok=True)
    from uuid import uuid4
    shot_id = "ckpt_" + uuid4().hex
    directory = root / shot_id; directory.mkdir(mode=0o700)
    stages = [stage_ids["stage1"], stage_ids["refined"]]
    for stage_id in stages:
        load_checkpoint(stage_id, root)
    manifest = {"version": 1, "checkpoint_id": shot_id, "kind": "shot", "stages": stages, "metadata": metadata}
    tmp = directory / ".metadata.tmp"; tmp.write_text(json.dumps(manifest, sort_keys=True) + "\n"); os.replace(tmp, directory / "metadata.json")
    return shot_id



def checkpoint_exists(checkpoint_id: str, root: Path | None = None) -> bool:
    try: load_checkpoint(checkpoint_id, root); return True
    except (OSError, ValueError, KeyError, json.JSONDecodeError): return False
