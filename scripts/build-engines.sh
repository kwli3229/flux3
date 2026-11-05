#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$ROOT/vendor" "$ROOT/bin"

LLAMA_COMMIT="d4c345d6c4c0396be18b5878fbf78359124a68bf"
SD_COMMIT="58bb3c1b1cd4749e94e39f537e9adfce295dcaee"

# Shallow fetch of an unadvertised SHA often fails. Fall back to fetching the
# default branch, then the pinned commit.
fetch_commit() {
  local repo="$1"
  local sha="$2"
  if git -C "$repo" cat-file -e "${sha}^{commit}" 2>/dev/null; then
    git -C "$repo" checkout --detach "$sha"
    return
  fi
  if git -C "$repo" fetch --depth 1 origin "$sha"; then
    git -C "$repo" checkout --detach "$sha"
    return
  fi
  git -C "$repo" fetch --depth 1 origin master \
    || git -C "$repo" fetch --depth 1 origin main
  git -C "$repo" fetch origin "$sha"
  git -C "$repo" checkout --detach "$sha"
}

if [[ ! -d "$ROOT/vendor/llama.cpp/.git" ]]; then
  git clone https://github.com/ggml-org/llama.cpp "$ROOT/vendor/llama.cpp"
fi
fetch_commit "$ROOT/vendor/llama.cpp" "$LLAMA_COMMIT"
cmake -S "$ROOT/vendor/llama.cpp" -B "$ROOT/vendor/llama.cpp/build" \
  -DGGML_CUDA=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$ROOT/vendor/llama.cpp/build" --target llama-server -j"$(nproc)"
cp "$ROOT/vendor/llama.cpp/build/bin/llama-server" "$ROOT/bin/llama-server"

if [[ ! -d "$ROOT/vendor/stable-diffusion.cpp/.git" ]]; then
  git clone https://github.com/leejet/stable-diffusion.cpp "$ROOT/vendor/stable-diffusion.cpp"
fi
fetch_commit "$ROOT/vendor/stable-diffusion.cpp" "$SD_COMMIT"
# ggml is a git submodule; non-recursive clone leaves it empty and cmake fails.
# Init ggml only — do not pull frontend/cutlass/libwebp.
git -C "$ROOT/vendor/stable-diffusion.cpp" submodule update --init ggml
cmake -S "$ROOT/vendor/stable-diffusion.cpp" -B "$ROOT/vendor/stable-diffusion.cpp/build" \
  -DSD_CUDA=ON \
  -DSD_BUILD_EXAMPLES=ON \
  -DSD_SERVER_BUILD_FRONTEND=OFF \
  -DSD_CUDA_CUTLASS_PATH= \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$ROOT/vendor/stable-diffusion.cpp/build" --target sd-server -j"$(nproc)"
# sd-server lands in build/bin (or build/bin/Release)
cp "$ROOT/vendor/stable-diffusion.cpp/build/bin/sd-server" "$ROOT/bin/sd-server" \
  || cp "$ROOT/vendor/stable-diffusion.cpp/build/bin/Release/sd-server" "$ROOT/bin/sd-server"

chmod +x "$ROOT/bin/llama-server" "$ROOT/bin/sd-server"
echo "built $ROOT/bin/llama-server and $ROOT/bin/sd-server"
