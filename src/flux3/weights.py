from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from flux3.constants import HF_KLEIN_ID, VAE_NAME
from flux3.errors import ServerError
from flux3.lora import embedding_dir, hires_upscaler_dir, lora_dir, models_dir
from flux3.stack import Stack


@dataclass(frozen=True)
class WeightPaths:
    pup: str
    mmproj: str
    prompts: str
    te: str = ""
    dit: str = ""
    vae: str = ""
    audio_vae: str = ""
    checkpoint: str = ""
    te_vision: str = ""


def _local_klein_vae() -> str | None:
    path = try_to_load_from_cache(HF_KLEIN_ID, VAE_NAME)
    if path and Path(path).is_file():
        return str(path)
    return None


def _hub(repo_id: str, filename: str) -> str:
    try:
        return hf_hub_download(repo_id, filename)
    except Exception as exc:
        raise ServerError(
            f"failed to download {repo_id}/{filename}: {exc}",
            status_code=503,
        ) from exc


def _symlink_model(src: str, slot: str) -> None:
    dest_dir = models_dir() / slot
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / Path(src).name
    target = Path(src).resolve()
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    dest.symlink_to(target)


def download_weights(stack: Stack) -> WeightPaths:
    w = stack.weights
    if stack.family == "h3v-comfy":
        assert w.dit_repo and w.dit_file and w.vae_repo and w.vae_file
        assert w.audio_vae_repo and w.audio_vae_file and w.te_repo and w.te_file
        dit = _hub(w.dit_repo, w.dit_file)
        vae = _hub(w.vae_repo, w.vae_file)
        audio = _hub(w.audio_vae_repo, w.audio_vae_file)
        te = _hub(w.te_repo, w.te_file)
        _symlink_model(dit, "diffusion_models")
        sidecar = w.dit_file + ".quantization.json"
        try:
            _symlink_model(_hub(w.dit_repo, sidecar), "diffusion_models")
        except ServerError:
            pass
        _symlink_model(vae, "vae")
        _symlink_model(audio, "vae")
        _symlink_model(te, "text_encoders")
        if w.hires_upscaler_repo and w.hires_upscaler_file:
            src = _hub(w.hires_upscaler_repo, w.hires_upscaler_file)
            dest = hires_upscaler_dir() / w.hires_upscaler_dest_name()
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(src).resolve() != dest.resolve():
                shutil.copy2(src, dest)
        if w.semantic_bridge_repo and w.semantic_bridge_file:
            _symlink_model(
                _hub(w.semantic_bridge_repo, w.semantic_bridge_file),
                "semantic_bridge",
            )
        return WeightPaths(pup="", mmproj="", prompts="", te=te, dit=dit, vae=vae, audio_vae=audio)
    pup = _hub(w.pup_repo, w.pup_file)
    mmproj = _hub(w.pup_repo, w.mmproj_file)
    prompts = _hub(w.pup_repo, w.prompts_file)
    for lora in stack.always_loras:
        src = _hub(lora.repo, lora.file)
        dest = lora_dir() / Path(lora.file).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(src).resolve() != dest.resolve():
            shutil.copy2(src, dest)
    for embedding in stack.embeddings:
        src = _hub(embedding.repo, embedding.file)
        dest = embedding_dir() / embedding.dest_name()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(src).resolve() != dest.resolve():
            shutil.copy2(src, dest)
    if stack.family == "sdxl":
        assert w.checkpoint_repo is not None and w.checkpoint_file is not None
        return WeightPaths(
            pup=pup, mmproj=mmproj, prompts=prompts,
            checkpoint=_hub(w.checkpoint_repo, w.checkpoint_file),
        )
    if stack.family in {"h3", "qwen"}:
        assert w.te_repo is not None and w.te_file is not None
        assert w.dit_repo is not None and w.dit_file is not None
        assert w.vae_repo is not None and w.vae_file is not None
        te_vision = ""
        if w.te_vision_file:
            te_vision = _hub(w.te_repo, w.te_vision_file)
        return WeightPaths(
            pup=pup, mmproj=mmproj, prompts=prompts,
            te=_hub(w.te_repo, w.te_file),
            dit=_hub(w.dit_repo, w.dit_file),
            vae=_hub(w.vae_repo, w.vae_file),
            te_vision=te_vision,
        )
    if stack.family == "h3v-sdcpp":
        assert w.te_repo is not None and w.te_file is not None
        assert w.dit_repo is not None and w.dit_file is not None
        assert w.vae_repo is not None and w.vae_file is not None
        assert w.audio_vae_repo is not None and w.audio_vae_file is not None
        if w.hires_upscaler_repo and w.hires_upscaler_file:
            src = _hub(w.hires_upscaler_repo, w.hires_upscaler_file)
            dest = hires_upscaler_dir() / w.hires_upscaler_dest_name()
            dest.parent.mkdir(parents=True, exist_ok=True)
            if Path(src).resolve() != dest.resolve():
                shutil.copy2(src, dest)
        return WeightPaths(
            pup=pup, mmproj=mmproj, prompts=prompts,
            te=_hub(w.te_repo, w.te_file),
            dit=_hub(w.dit_repo, w.dit_file),
            vae=_hub(w.vae_repo, w.vae_file),
            audio_vae=_hub(w.audio_vae_repo, w.audio_vae_file),
        )
    assert w.te_repo is not None and w.te_file is not None
    assert w.dit_repo is not None and w.dit_file is not None
    assert w.vae_repo is not None and w.vae_file is not None
    vae = _local_klein_vae() or _hub(w.vae_repo, w.vae_file)
    return WeightPaths(
        pup=pup, mmproj=mmproj, prompts=prompts,
        te=_hub(w.te_repo, w.te_file),
        dit=_hub(w.dit_repo, w.dit_file),
        vae=vae,
    )
