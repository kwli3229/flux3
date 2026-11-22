#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMFY_ROOT="${FLUX3_COMFY_ROOT:-$ROOT/vendor/comfyui}"
# Pinned ComfyUI master at plan time; bump when the 10Eros graph needs a newer node.
COMFY_COMMIT="${FLUX3_COMFY_COMMIT:-master}"

mkdir -p "$(dirname "$COMFY_ROOT")"
if [[ ! -d "$COMFY_ROOT/.git" ]]; then
  git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git "$COMFY_ROOT"
fi
git -C "$COMFY_ROOT" fetch --depth 1 origin "$COMFY_COMMIT"
git -C "$COMFY_ROOT" checkout --force FETCH_HEAD

cp "$ROOT/scripts/extra_model_paths.yaml" "$COMFY_ROOT/extra_model_paths.yaml"

if [[ ! -x "$COMFY_ROOT/.venv/bin/python" ]]; then
  python3 -m venv "$COMFY_ROOT/.venv"
fi
"$COMFY_ROOT/.venv/bin/pip" install -U pip
"$COMFY_ROOT/.venv/bin/pip" install -r "$COMFY_ROOT/requirements.txt"
"$COMFY_ROOT/.venv/bin/pip" install requests

NODES="$COMFY_ROOT/custom_nodes"
mkdir -p "$NODES"
if [[ ! -d "$NODES/Comfyui-MMH3-UltimateUpscale/.git" ]]; then
  git clone --depth 1 https://github.com/bbaudio-2025/Comfyui-MMH3-UltimateUpscale.git \
    "$NODES/Comfyui-MMH3-UltimateUpscale"
fi

export HF_HOME="${HF_HOME:-$ROOT/.hf-cache}"
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
"$ROOT/.venv/bin/python" - "$NODES" <<'PY'
import zipfile
from pathlib import Path
import sys

from huggingface_hub import hf_hub_download

nodes = Path(sys.argv[1])
dest = nodes / "MiniMax_H3_Semantic_Bridge"
zip_path = hf_hub_download(
    "speach1sdef178/MiniMax-H3-Semantic-Bridge",
    "MiniMax_H3_Semantic_Bridge_v1.0.zip",
)
if not (dest / "__init__.py").is_file():
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    nested = dest / "MiniMax_H3_Semantic_Bridge"
    if (nested / "__init__.py").is_file() and not (dest / "__init__.py").is_file():
        for child in nested.iterdir():
            child.rename(dest / child.name)
        nested.rmdir()
    print("extracted semantic bridge nodes", dest)
else:
    print("semantic bridge nodes exist", dest)
PY

mkdir -p "$ROOT/models/semantic_bridge"
cp "$ROOT/scripts/comfy_flux3_checkpoint.py" "$NODES/Flux3Checkpoint.py"
mkdir -p "$NODES/flux3_synctile"
cp "$ROOT"/scripts/flux3_synctile/*.py "$ROOT/scripts/flux3_synctile/LICENSE" "$NODES/flux3_synctile/"
python3 "$ROOT/scripts/install_longtake_nodes.py" "$NODES"
echo "ok comfy $COMFY_ROOT"
echo "start with FLUX3_STACK=10eros-max-turbo-beta7 ./start.sh start"
