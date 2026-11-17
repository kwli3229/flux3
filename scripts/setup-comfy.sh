#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMFY_ROOT="${FLUX3_COMFY_ROOT:-$ROOT/vendor/comfyui}"
# Pinned ComfyUI master at plan time; bump when the 10Eros graph needs a newer node.
COMFY_COMMIT="${FLUX3_COMFY_COMMIT:-v0.3.66}"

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

echo "ok comfy $COMFY_ROOT"
echo "start with FLUX3_STACK=10eros-max-turbo-beta7 ./start.sh start"
