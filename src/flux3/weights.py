from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from flux3.constants import HF_KLEIN_ID, VAE_NAME
from flux3.errors import ServerError
from flux3.stack import Stack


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


def download_weights(stack: Stack) -> WeightPaths:
    w = stack.weights
    vae = _local_klein_vae() or _hub(w.vae_repo, w.vae_file)
    return WeightPaths(
        pup=_hub(w.pup_repo, w.pup_file),
        mmproj=_hub(w.pup_repo, w.mmproj_file),
        prompts=_hub(w.pup_repo, w.prompts_file),
        te=_hub(w.te_repo, w.te_file),
        dit=_hub(w.dit_repo, w.dit_file),
        vae=vae,
    )
