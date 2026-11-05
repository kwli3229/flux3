# Flux3 GGUF engine (llama.cpp + stable-diffusion.cpp)

Replace the Diffusers / PyTorch Klein engine with persistent GGUF servers. Keep the existing `flux3` CLI and OpenAI Images API on Tailscale `:3333`.

This spec supersedes the **Stack**, **Engine**, CLI in-process fallback, and **Project layout** engine notes in `2026-11-04-flux3-cli-api-design.md`. Public CLI/API routes, validation, error envelope, Tailscale bind, and `b64_json` / `n=1` stay as in that document.

## Goal

`flux3 serve` starts two localhost CUDA processes, then serves the same HTTP API:

1. `llama-server` — AtomicChat uncensored Klein prompt upsampler (Qwen3.5-9B GGUF)
2. `sd-server` — AtomicChat Klein DiT GGUF + uncensored Qwen3-VL-4B text encoder GGUF + FLUX.2 VAE

Python owns Tailscale bind, validation, GPU lock, pup → image sequencing, and PNG / `revised_prompt` responses.

## Non-goals

- Diffusers, PyTorch, FLA, or causal-conv1d on the serve path
- ComfyUI, BFL official `flux3` package, or BFL cloud
- Klein Base, LoRA, bounding-box / `t2i_bbox` pup mode
- In-process one-shot CLI (starting both C++ servers per `generate` is out)
- Binding `llama-server` or `sd-server` to Tailscale or `0.0.0.0`
- Quant ladder / runtime model switching in v1
- sd-server web UI as the public product

## Architecture

```
CLI  --HTTP-->  FastAPI :3333 (Tailscale IPv4 only)
                    |
                    v
              Python engine (threading.Lock)
                 |            |
                 v            v
        llama-server      sd-server
        127.0.0.1:ephemeral   127.0.0.1:ephemeral
        pup GGUF + mmproj     DiT + TE + VAE
```

- `flux3 serve` is a supervisor: download missing GGUFs, spawn both children, wait until both have loaded weights, then bind Tailscale.
- One GPU lock for the whole pup-then-image sequence. The two CUDA processes never infer at the same time.
- Children listen on `127.0.0.1` with OS-assigned free ports. flux3 records the ports.
- Children are killed when flux3 exits (atexit + SIGTERM on SIGINT/SIGTERM).
- If either child exits after ready, health becomes not-ok and generate/edit return 503.

CLI `generate` / `edit` still prefer `FLUX3_BASE_URL` or `http://<tailscale-ipv4>:<port>`. Reachable means `GET /health` is 200. 503: poll every 2 seconds for up to 10 minutes, then fail. Connection refused: exit 1 with “start flux3 serve” (no in-process fallback).

## Weights

Download with `huggingface_hub.hf_hub_download` into `HF_HOME` (repo default `.hf-cache`). AtomicChat files are ungated. Klein `ae.safetensors` is already in the local gated snapshot when present.

| Role | Repo | File |
|---|---|---|
| Prompt upsampler | `AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF` | `FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf` |
| Pup vision projector | same | `mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf` |
| Pup system prompts | same | `system_prompts.json` (`t2i`, `i2i` only; ignore bbox keys) |
| Text encoder | `AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF` | `Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf` |
| DiT | `AtomicChat/FLUX-3-Image-Klein-GGUF` | `FLUX-3-Image-Klein-AD-Q5_K.gguf` |
| VAE | local Klein snapshot `ae.safetensors` if present; else `AtomicChat/FLUX-3-Image-Klein-GGUF` `vae/ae.safetensors` | |

Do not load stock BFL `text_encoder/` or `flux-3-image-klein-pup` safetensors.

## Child processes

Pinned sources (CUDA 13.4, `/opt/cuda`):

| Binary | Repo | Commit |
|---|---|---|
| `llama-server` | `https://github.com/ggml-org/llama.cpp` | `d4c345d6c4c0396be18b5878fbf78359124a68bf` |
| `sd-server` | `https://github.com/leejet/stable-diffusion.cpp` | `58bb3c1b1cd4749e94e39f537e9adfce295dcaee` |

Build into gitignored `bin/llama-server` and `bin/sd-server` via `scripts/build-engines.sh`. `SD_SERVER_BUILD_FRONTEND=OFF` (no pnpm). Override paths with `FLUX3_LLAMA_SERVER` and `FLUX3_SD_SERVER`.

`llama-server` argv (conceptually):

```
llama-server
  --host 127.0.0.1 --port <ephemeral>
  -m <pup-q5>
  --mmproj <mmproj-f16>
  --jinja -ngl 99 -c 8192
```

Ready: `GET http://127.0.0.1:<port>/health` returns 200.

`sd-server` argv (conceptually):

```
sd-server
  --listen-ip 127.0.0.1 --listen-port <ephemeral>
  --diffusion-model <dit-ad-q5>
  --llm <te-uncensored-q8>
  --vae <ae.safetensors>
  --cfg-scale 1.0
  --sampling-method euler
```

Ready: `GET /sdcpp/v1/models/status` reports `state: ready` (command-line preload). Missing CUDA or failed load: serve exits 1.

## Engine flow

Protocol stays `Engine` (`is_ready`, `generate`, `edit` → `EngineResult` with PNG bytes, `revised_prompt`, width, height).

Shared rules from the original spec: size multiple of 16 and ≥64; generate default `1024x1024`; edit default size omitted (first reference); steps 4–16 default 16; seed optional; max 10 RGB images.

### Upsample (`llama-server` `POST /v1/chat/completions`)

| | Generate (`t2i`) | Edit (`i2i`) |
|---|---|---|
| system | `system_prompts.json` `t2i` | `system_prompts.json` `i2i` |
| user | short prompt string | BFL user scaffold plus the 1–10 images as `image_url` data-URLs, then the short instruction |
| thinking | `"chat_template_kwargs": {"enable_thinking": false}` | same |
| sampling | `temperature: 0`, `presence_penalty: 1.5`, greedy | same |
| max tokens | 3584 | 3584 |

Edit user text:

```
Reference images follow in order (the first image, the second image, ...).
User request: {instruction}
Output the caption.
```

Assistant content (strip a trailing `<|im_end|>` if present) is `revised_prompt`. Empty caption is a 500.

### Image (`sd-server` `POST /sdcpp/v1/img_gen`)

Native sdcpp API, not sd-server’s public OpenAI routes (those stay internal-only; flux3 is the Tailscale OpenAI surface). Required fields:

- `prompt`: pup caption
- `width` / `height` when the client set size (edit may omit)
- `cfg_scale`: `1.0`
- sampling method `euler`
- steps: caller value (default 16)
- `seed` when the client set it
- edit: the same 1–10 images as `ref_images` (PNG bytes, order preserved)

If `img_gen` is async, poll `GET /sdcpp/v1/jobs/{id}` until complete. JSON field names are those in the pinned sd.cpp `examples/server/api.md` (`sd_cpp_extra_args` schema). The semantic payload above is required. Decode the first returned image as PNG for `EngineResult.png`.

Lock order: acquire → upsample → img_gen → release. Release on failure too.

## CLI, API, health

Unchanged from `2026-11-04-flux3-cli-api-design.md` except:

- `GET /health` is 503 `{"status":"loading"}` until **both** children are ready; then `200 {"status":"ok","model":"flux-3-klein"}`.
- Child death after start → 503 on generate/edit and health not-ok.
- CLI connection refused → exit 1, “start flux3 serve”.
- CUDA required: children are CUDA builds; serve fails at start if they cannot load on GPU.

## Errors

Same OpenAI envelope. Additions:

| Case | CLI | API |
|---|---|---|
| Binaries missing | exit 1 | 503 `server_error` |
| GGUF download failed | exit 1 | 503 `server_error` |
| llama-server or sd-server fail to become ready | exit 1 | 503 `server_error` |
| Child crash mid-request | exit 1, lock released | 500 `server_error`, lock released |
| Pup empty caption | exit 1, lock released | 500 `server_error`, lock released |

Weights-missing / CUDA-missing stay 503 / exit 1 as in the original spec. `HF_TOKEN` is not required for AtomicChat files; it is only needed if VAE is taken from the gated Klein snapshot and that snapshot is absent.

## Configuration

Keep `HF_HOME`, `HF_ENDPOINT`, `FLUX3_PORT`, `FLUX3_BASE_URL`. Add:

| Name | Default | Meaning |
|---|---|---|
| `FLUX3_LLAMA_SERVER` | `bin/llama-server` | llama-server binary |
| `FLUX3_SD_SERVER` | `bin/sd-server` | sd-server binary |
| `FLUX3_LLAMA_HOST` | `127.0.0.1` | llama-server bind |
| `FLUX3_SD_HOST` | `127.0.0.1` | sd-server bind |

Drop `FLUX3_DEVICE` as a runtime switch. Serve always uses the CUDA children.

## Packaging

Python runtime: FastAPI, uvicorn, Typer, httpx, Pillow, python-multipart, huggingface-hub. Remove torch, torchvision, diffusers, transformers, accelerate, einops, flash-linear-attention, causal-conv1d. Drop the PyTorch cu134 index from `pyproject.toml`. Regenerate `uv.lock`.

C++ clones live in gitignored `vendor/`. Binaries in gitignored `bin/`. `scripts/build-engines.sh` clones the pinned commits and builds CUDA 13.4.

## Testing

Engine is still an injectable protocol. Unit tests do not start real C++ servers.

- Existing size / API / CLI contract tests stay.
- New engine tests with fake llama-server and sd-server HTTP:
  - generate sends `t2i` system prompt, thinking off, presence 1.5, then img_gen with the caption
  - edit sends `i2i` + N images, then img_gen with the same N refs
  - GPU lock: overlapping calls serialize
  - health 503 until both fakes report ready
  - child 500 → 500 envelope, lock released
- `@pytest.mark.gpu` live generate + edit remain optional (`FLUX3_GPU_TESTS=1`), now against the GGUF stack.

## Cutover

1. Build `bin/llama-server` and `bin/sd-server`.
2. Stop the Diffusers serve pane.
3. `uv sync` on the slim Python deps.
4. `flux3 serve` (downloads GGUFs on first run).
5. Smoke generate + edit on Tailscale `:3333`.

Existing Klein/pup safetensors in `.hf-cache` stay unused until deleted by the operator.

## Decisions (locked)

- Keep flux3 CLI + OpenAI API on Tailscale `:3333`
- `llama-server` + `sd-server` persistent on localhost
- AtomicChat uncensored pup Q5_K_M + uncensored TE Q8_0 + Klein AD-Q5_K
- Prompt upsampler always on
- No in-process CLI fallback
- CUDA 13.4 builds of llama.cpp and stable-diffusion.cpp
