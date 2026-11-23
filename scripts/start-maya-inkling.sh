#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
git_dir=$(git -C "$script_dir" rev-parse --path-format=absolute --git-common-dir)
root=$(dirname -- "$git_dir")
engine="$root/vendor/maya-inkling-mini"
config="$script_dir/maya-inkling-4090.json"
port=${MAYA_INKLING_PORT:-18000}

cd -- "$engine"
for file in build/maya-ik2 build-vision/bin/maya-vision .venv/bin/python; do
    if [[ ! -x $file ]]; then
        printf 'Missing %s/%s. See docs/maya-inkling.md.\n' "$engine" "$file" >&2
        exit 1
    fi
done
for file in Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-BF16.gguf; do
    if [[ ! -r $root/models/inkling-2-mini/maya/$file ]]; then
        printf 'Missing Maya asset %s from Unsloth revision bfb41c017f4f78a680505b5d38b5789e886bd31c. See docs/maya-inkling.md.\n' "$file" >&2
        exit 1
    fi
done
mkdir -p .flux3-logs

# Maya writes runtime state beside the config. Keep it under the vendor checkout.
# Replace the runtime config only after getting the GPU lock.
exec flock --nonblock --conflict-exit-code 75 --no-fork /tmp/flux3-source-gpu.lock \
    bash -c '
        set -e
        runtime_config=.flux3-logs/maya-inkling-4090.json
        cp -- "$1" "$runtime_config"
        exec .venv/bin/python serve/server.py --engine maya --config "$runtime_config" \
            --host 127.0.0.1 --port "$2"
    ' _ "$config" "$port"
