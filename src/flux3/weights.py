from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from flux3.constants import (
    DIT_GGUF,
    HF_DIT_ID,
    HF_KLEIN_ID,
    HF_PUP_ID,
    HF_TE_ID,
    PUP_GGUF,
    PUP_MMPROJ,
    PUP_PROMPTS,
    TE_GGUF,
    VAE_NAME,
    VAE_REPO_PATH,
)
from flux3.errors import ServerError


@dataclass(frozen=True)
class WeightPaths:
    pup: str
    mmproj: str
    prompts: str
    te: str
    dit: str
    vae: str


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


def download_weights() -> WeightPaths:
    vae = _local_klein_vae() or _hub(HF_DIT_ID, VAE_REPO_PATH)
    return WeightPaths(
        pup=_hub(HF_PUP_ID, PUP_GGUF),
        mmproj=_hub(HF_PUP_ID, PUP_MMPROJ),
        prompts=_hub(HF_PUP_ID, PUP_PROMPTS),
        te=_hub(HF_TE_ID, TE_GGUF),
        dit=_hub(HF_DIT_ID, DIT_GGUF),
        vae=vae,
    )
