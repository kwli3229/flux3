# Maya Inkling 2 Mini on RTX 4090

The standalone launcher uses Maya’s SM89 text engine, CPU vision, an 8,192-token context, and no drafter. It serves `inkling-2-mini` at `http://127.0.0.1:18000/v1`. Run installation from the Flux3 checkout or a linked worktree. Builds, the Python environment, and model files live under the primary checkout. Flux3 also provides the abliterated stack `inkling-2-mini-abliterated-ud-q4-xl-maya` using the same Maya backend and projector.

## Build

Requires Linux, Git, CMake, Ninja, a C++ compiler, CUDA with `nvcc` on `PATH`, UV, Python 3.10+, and the Hugging Face `hf` CLI. The local build used CUDA 13.5 and CMake 4.5.1.

```bash
root=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
engine="$root/vendor/maya-inkling-mini"
test -d "$engine/.git" || git clone https://github.com/alesha-pro/maya-inkling-mini.git "$engine"
cd "$engine"
git switch --detach fcd523faca0c825131df45100b24eacb47dd2cf1
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DSTRATA_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_BUILD_TESTS=OFF
cmake --build build -j 8 --target maya-ik2

vision=third_party/llama.cpp-b12590
test -d "$vision/.git" || git clone --depth 1 --branch b12590 https://github.com/ggml-org/llama.cpp.git "$vision"
test "$(git -C "$vision" rev-parse HEAD)" = 34ff2e047ce520b1d83bd274bf3ff0bfbc72a69b
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=OFF -DLLAMA_DIR="$engine/$vision"
cmake --build build-vision -j 8 --target maya-vision

uv venv --allow-existing .venv
uv pip install --python .venv/bin/python numpy jinja2 regex pyyaml tqdm \
  requests pillow psutil 'jsonschema>=4.18,<5' huggingface_hub
```

Maya’s text build fetches llama.cpp revision `3cf03257f219afbe7334045ff7c6a06ac68c627d` for ggml. The CPU vision helper has its own pinned llama.cpp checkout.

## Download and verify the model

The original stack uses the Unsloth root files at revision `bfb41c017f4f78a680505b5d38b5789e886bd31c`. The abliterated stack uses `onemunanoyo/Inkling-2-Mini-Abliterated-GGUF` at revision `97c9d0175d9ab211a64b5fbd562180a48420b349`, specifically `Inkling-2-Mini-UD-Q4_K_XL-Abliterated.gguf` and the repository's `mmproj-BF16.gguf`. The model is an `inkling2` GGUF with `inkling2.block_count`, loop metadata, and Unsloth's `GGUF_shard_rewrite` tensor layout. Maya's loader supports that layout as well as the older PR #32187 layout; the earlier warning about `inkling2_loop` applies to the incompatible mainline revision, not this verified abliterated file.

The abliterated model SHA-256 is `c825682fa13e891eeef1dddb6b1045a1688e765473971f9a9aff5e3ecd13c2e9`; the BF16 projector SHA-256 is `2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7`. Keep these files in the shared model cache; weights are not committed.

Run from the Maya checkout with `root` and `engine` set as above.

```bash
repo=unsloth/Inkling-2-Mini-GGUF
revision=bfb41c017f4f78a680505b5d38b5789e886bd31c
assets="$root/models/inkling-2-mini/maya"
mkdir -p "$assets"
for name in Inkling-2-Mini-UD-Q4_K_XL.gguf mmproj-BF16.gguf; do
  path=$(HF_HOME="$root/.hf-cache" HF_HUB_CACHE="$root/.hf-cache/hub" \
    hf download "$repo" "$name" --revision "$revision" --quiet) || exit 1
  ln -sfn -- "$path" "$assets/$name"
done
(
  cd "$assets" || exit 1
  sha256sum --check <<'SHA256'
e62d463c135ffe283df8d94b279a96ca145ac128b52ce854478613045bf4de15  Inkling-2-Mini-UD-Q4_K_XL.gguf
2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7  mmproj-BF16.gguf
SHA256
) || exit 1
.venv/bin/python tools/strata_tokenizer.py --gguf "$assets/Inkling-2-Mini-UD-Q4_K_XL.gguf" \
  --out ik2 --chat-template tools/ik2/chat_template.jinja --check
```

The text model is 17,629,759,456 bytes. The projector is 641,805,760 bytes.

## Start

After checking Studio’s job queue and confirming that the GPU is available, run `scripts/start-maya-inkling.sh` from the Flux3 worktree. Use `MAYA_INKLING_PORT` to change the port. The launcher holds `/tmp/flux3-source-gpu.lock` for the server’s lifetime and returns exit code 75 if the lock is busy. The server runs in the foreground and writes to `vendor/maya-inkling-mini/.flux3-logs/server.log`. Stop it with Ctrl+C.

Check `GET /health` and `GET /v1/models` for readiness. An explicit `model` naming a known text stack automatically loads or switches to it when idle; no separate `/v1/stacks/load` call is required. The reservation covers loading and the entire completion, including SSE streaming and disconnect cleanup. A switch never interrupts active chats, image/video work, or a scheduled Ask batch, and never jumps queued jobs: busy requests return HTTP 409 in the usual error envelope and can be retried after work drains. Requests for the already-loaded text model retain shared chat admission (up to eight requests, HTTP 429 at the limit), subject to queued work taking priority. Unknown or non-text models return HTTP 400 with `param: "model"` without switching. Loader failures return HTTP 503 (or the loader’s existing error), and release the reservation. Omitting `model` uses the current ready text stack and does not trigger loading. Explicit `/v1/stacks/load` behavior is unchanged. Send requests to `POST /v1/chat/completions`. Use `"reasoning_effort": "none"` for short direct answers, `"stream": true` for SSE, and a base64 `image_url` content part followed by a text content part for image input.

## Use through Flux3

After installing the assets above, start Flux3 as usual. To use an installation outside the checkout, set `FLUX3_MAYA_ROOT` to the Maya checkout and `FLUX3_MODELS_DIR` to the directory containing `inkling-2-mini/maya/`. A linked worktree can point these variables at the primary checkout. Flux3 starts Maya on a private loopback port and stops it when switching stacks or shutting down.

```bash
ax "$FLUX3_URL/v1/stacks/load" --body -H 'Content-Type: application/json' \
  -d '{"id":"inkling-2-mini-ud-q4-xl-maya"}'

ax "$FLUX3_URL/v1/chat/completions" --body -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini-ud-q4-xl-maya","messages":[{"role":"user","content":"What is the capital of France?"}],"reasoning_effort":"none","max_tokens":32}'
```

Set `"stream": true` in the request for server-sent events. Each completion uses the public stack ID as `model`. To use the abliterated stack, load `inkling-2-mini-abliterated-ud-q4-xl-maya`; its API capabilities and image routing are the same as the original Maya stack. For an image request, send the following `messages` entry with the actual base64 bytes in the data URL.

```json
{
  "role": "user",
  "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BASE64_BYTES"}},
    {"type": "text", "text": "What do you see?"}
  ]
}
```

The endpoint accepts up to four inline PNG, JPEG, or WebP images per request and has a 16 MiB JSON body limit. It accepts `system`, `user`, `assistant`, and `tool` messages. Only `user` messages may contain images. Image inputs must be inline data URLs. The 262,144-token stack uses a 300-second upstream read timeout and a 600-second total deadline. A disconnect closes the upstream request.

Use OpenAI function tools with `tool_choice` set to `auto`, `none`, `required`, or a declared function. The client runs the function and sends its result as a `tool` message with the matching `tool_call_id`. Flux3 forwards the calls and results, including streamed argument deltas. Strict function schemas and server-side tools are unsupported. Tools that return images should return a text description when using this endpoint.

`/health` and `/v1/models` report text and image inputs, text output, and the configured context length. The Flux3 stack configures 262,144 tokens with CPU vision. On the Maya stack, generation, image editing, and the dedicated caption endpoint return HTTP 400. Switch back with `POST /v1/stacks/load` and `{"id":"flux-3-klein"}` or another installed stack ID.

### Pi coding agent

Add this provider under `providers` in `~/.pi/agent/models.json`. Set `baseUrl` to your Flux3 instance. `apiKey` is a placeholder for Pi's provider selection.

```json
{
  "baseUrl": "http://100.64.235.68:3333/v1",
  "api": "openai-completions",
  "apiKey": "flux3-local",
  "models": [{
    "id": "inkling-2-mini-ud-q4-xl-maya",
    "name": "Inkling 2 Mini (Flux3 Maya)",
    "input": ["text", "image"],
    "contextWindow": 262144,
    "maxTokens": 1024,
    "reasoning": false,
    "samplingParams": {"reasoning_effort": "none"},
    "compat": {
      "supportsStore": false,
      "supportsDeveloperRole": false,
      "supportsStrictMode": false,
      "requiresToolResultName": false,
      "maxTokensField": "max_tokens"
    }
  }]
}
```

With the provider key `flux3-maya`, start Pi with the read tool enabled using `pi --model flux3-maya/inkling-2-mini-ud-q4-xl-maya --tools read`. Set Pi’s context window to match the value in `/health`. Prompts, images, tool definitions, tool results, and generated output share that window.

## RTX 4090 smoke test

The Flux3 stack loaded with a 262,144-token context and CPU vision. It returned the correct code word from a 257,995-token prompt in 73.18 seconds. The GPU reported 22,470 MiB in use during prefill. Short text, streaming, and inline PNG requests also passed at this context setting.

The standalone server reached `/health` in 3.26 s at 8,192 context with CPU vision. Both `/health` and `/v1/models` returned HTTP 200. All three chat requests returned HTTP 200 and `finish_reason: stop`.

| Request | Result | Client time | Engine decode |
| --- | --- | ---: | ---: |
| Text | `Paris` | 136 ms total | 179.4 tokens/s |
| Streaming text | Correctly named red, green, and blue. Received 16 SSE events and `[DONE]`. | 48 ms to first content, 145 ms total | 166.3 tokens/s |
| Base64 PNG and text | Correctly identified a red circle | 1.68 s total | 169.3 tokens/s |

Sampled peaks were 18,502 MiB of GPU device memory and 18.27 GiB of summed RSS across the server and its two child processes. These are short smoke requests with the files already cached locally.
