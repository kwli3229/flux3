"""File identities for the local ComfyUI runtime and generated 10Eros graphs."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from functools import lru_cache
from pathlib import Path

from flux3.supervisor import _comfy_python

_MODEL_INPUTS = {
    "UNETLoader": ("unet_name", "diffusion_models"),
    "CLIPLoader": ("clip_name", "text_encoders"),
    "VAELoader": ("vae_name", "vae"),
    "LoraLoaderModelOnly": ("lora_name", "loras"),
    "MMH3LatentUpscaleWithModelParams": ("model_name", "latent_upscale_models"),
    "MiniMaxH3DistilledImageToVideo": ("distilled_adapter", "semantic_bridge"),
}

# Use Comfy's own folder aliases and search order without importing torch or starting it.
_PROBE = """
import json, sys
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
import folder_paths
from comfyui_version import __version__
from utils.extra_config import load_extra_path_config

config = Path('extra_model_paths.yaml')
if config.is_file():
    load_extra_path_config(str(config))
folder_paths.add_model_folder_path('semantic_bridge', str(Path(folder_paths.models_dir) / 'semantic_bridge'))
packages = {}
for package in ('torch', 'comfy-aimdo', 'comfy-kitchen', 'safetensors', 'triton'):
    try:
        packages[package] = version(package)
    except PackageNotFoundError:
        packages[package] = None
print(json.dumps({
    'python': sys.version.split()[0],
    'comfyui': __version__,
    'packages': packages,
    'models': [folder_paths.get_full_path(slot, name) for slot, name in json.load(sys.stdin)],
    'custom_nodes': folder_paths.get_folder_paths('custom_nodes'),
}))
"""


def _stat_key(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=8192)
def _file_hash(path: Path, key: tuple[int, ...]) -> str:
    with path.open("rb") as stream:
        if _stat_key(os.fstat(stream.fileno())) != key:
            raise ValueError(f"Comfy dependency changed while opening {path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if _stat_key(os.fstat(stream.fileno())) != key:
            raise ValueError(f"Comfy dependency changed while hashing {path}")
    return digest


def _identity(path: Path) -> dict:
    target = path.resolve(strict=True)
    info = target.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Comfy dependency is not a regular file: {path}")
    key = _stat_key(info)
    digest = _file_hash(target, key)
    if _stat_key(path.stat()) != key:
        raise ValueError(f"Comfy dependency changed while checking {path}")
    return {"sha256": digest, "size": info.st_size}


def _code_identity(files, root: Path) -> str:
    entries = {str(path.relative_to(root)): _identity(path) for path in sorted(files)}
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def comfy_dependencies(graph: dict, root: Path) -> dict:
    """Resolve the model names used in the graph and fingerprint installed files."""
    refs = set()
    for node in graph.values():
        loader = _MODEL_INPUTS.get(node.get("class_type"))
        if loader is None:
            continue
        field, slot = loader
        name = node["inputs"].get(field)
        if not isinstance(name, str) or not name or Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"cannot resolve Comfy model input {slot}/{name}")
        refs.add((slot, name))
    ordered_refs = sorted(refs)
    try:
        probe = subprocess.run(
            [_comfy_python(), "-c", _PROBE], cwd=root, input=json.dumps(ordered_refs),
            capture_output=True, text=True, check=True, timeout=30,
        )
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"cannot inspect Comfy dependencies: {exc.stderr.strip()}") from exc
    runtime = json.loads(probe.stdout)
    models = {}
    for (slot, name), path in zip(ordered_refs, runtime.pop("models"), strict=True):
        if path is None:
            raise FileNotFoundError(f"missing Comfy dependency: {slot}/{name}")
        model = Path(path)
        models[f"{slot}/{name}"] = _identity(model)
        if slot == "diffusion_models":
            sidecar = model.with_name(model.name + ".quantization.json")
            models[f"{slot}/{name}.quantization.json"] = (
                _identity(sidecar) if sidecar.exists() or sidecar.is_symlink() else None
            )
    core = [*root.glob("*.py")]
    for directory in ("comfy", "comfy_api", "comfy_api_nodes", "comfy_execution", "comfy_extras", "utils"):
        core.extend((root / directory).rglob("*.py"))
    runtime["source_sha256"] = _code_identity(core, root)
    runtime["custom_nodes_sha256"] = [
        _code_identity(Path(directory).rglob("*.py"), Path(directory))
        for directory in runtime.pop("custom_nodes")
    ]
    return {"model_files": models, "runtime": runtime}
