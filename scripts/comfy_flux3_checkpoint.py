"""ComfyUI output node for exact, durable H3 latent checkpoints."""
from __future__ import annotations
import json, os, re, tempfile, uuid
from pathlib import Path
from typing import Any

from safetensors.torch import save_file


def _pack(value: Any, tensors: dict[str, Any], path: str = "") -> Any:
    # Avoid importing Comfy's optional module when installed outside ComfyUI.
    if hasattr(value, "tensors") and getattr(value, "is_nested", False):
        return {"__nested__": [_pack(t, tensors, f"{path}.{i}") for i, t in enumerate(value.tensors)]}
    if hasattr(value, "detach") and hasattr(value, "dtype"):
        key = path or "tensor"
        tensors[key] = value.detach().cpu().contiguous()
        return {"__tensor__": key, "dtype": str(value.dtype), "shape": list(value.shape)}
    if isinstance(value, dict):
        return {"__dict__": [[str(k), _pack(v, tensors, f"{path}.{k}")] for k, v in value.items()]}
    if isinstance(value, list):
        return {"__list__": [_pack(v, tensors, f"{path}.{i}") for i, v in enumerate(value)]}
    if isinstance(value, tuple):
        return {"__tuple__": [_pack(v, tensors, f"{path}.{i}") for i, v in enumerate(value)]}
    return value


class Flux3SaveLatent:
    OUTPUT_NODE = True
    CATEGORY = "flux3/checkpoints"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "save"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",), "stage": ("STRING", {"default": "stage1"})}}

    def save(self, latent, stage):
        root = Path(os.environ.get("FLUX3_CHECKPOINT_DIR", "~/.cache/flux3/checkpoints")).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        checkpoint_id = "ckpt_" + uuid.uuid4().hex
        directory = root / checkpoint_id
        directory.mkdir(mode=0o700)
        tensors: dict[str, Any] = {}
        structure = _pack(latent, tensors)
        metadata = {"version": 1, "checkpoint_id": checkpoint_id, "stage": stage, "structure": structure}
        tensor_path = directory / "tensors.safetensors"
        metadata_path = directory / "metadata.json"
        tmp_tensor = directory / ".tensors.tmp"
        tmp_meta = directory / ".metadata.tmp"
        save_file(tensors, str(tmp_tensor), metadata={"checkpoint_id": checkpoint_id, "stage": stage})
        tmp_meta.write_text(json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n")
        os.replace(tmp_tensor, tensor_path)
        os.replace(tmp_meta, metadata_path)
        return {"ui": {"flux3_checkpoints": [{"filename": checkpoint_id, "stage": stage}]}, "result": (latent,)}


NODE_CLASS_MAPPINGS = {"Flux3SaveLatent": Flux3SaveLatent}
NODE_DISPLAY_NAME_MAPPINGS = {"Flux3SaveLatent": "Flux3 Save H3 Latent"}
