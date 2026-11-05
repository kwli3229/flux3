# Flux3 CLI + OpenAI-compatible API (local Klein)

> Engine superseded by `2026-11-05-flux3-sdcpp-gguf-design.md` (llama.cpp + stable-diffusion.cpp GGUF). This document remains the CLI/API contract. Ignore Stack, Engine load, FP8, and in-process CLI fallback here.

Local text-to-image and image editing with FLUX 3 Image Klein, used from a CLI and exposed as an OpenAI Images HTTP API on the Tailscale network.

## Goal

A single Python app that:

- Generates images from a prompt
- Edits images from a prompt plus 1–10 reference images
- Runs Klein locally through Hugging Face Diffusers (no BFL hosted API)
- Serves `POST /v1/images/generations` and `POST /v1/images/edits`
- Binds only to the machine’s Tailscale IPv4, with no authentication

## Non-goals (v1)

- Bounding-box layout control
- Klein Base checkpoint, LoRA, or fine-tuning
- BFL official `flux3` package or BFL cloud API
- Rust, Candle, ComfyUI, or a native binary engine
- API keys, Tailscale Serve/Funnel, or binding `0.0.0.0`
- `response_format=url`, `n > 1`, OpenAI `mask` inpainting
- Video, audio, or other FLUX 3 models

## Architecture

One Python package, three layers sharing an engine:

```
CLI (flux3)  --HTTP-->  FastAPI  -->  Engine  -->  Diffusers ModularPipeline
     |                                           black-forest-labs/flux-3-image-klein
     +----- one-shot in-process fallback -------^
```

- **Engine** owns the pipeline, the GPU lock, and generate/edit.
- **API** is a thin OpenAI Images adapter over the engine.
- **CLI** prefers the running server; if the server is down it loads the engine in-process for that command.

`flux3 serve` loads the pipeline once and keeps it in VRAM. One GPU job at a time (`threading.Lock` on the engine, so CLI one-shot and the API share the same rule). Diffusers calls are synchronous; the API runs them with `asyncio.to_thread` while the engine holds the lock.

## Stack

- Python 3.11+ (Diffusers 0.42 requires 3.11)
- Hugging Face Diffusers `ModularPipeline`
- FastAPI + uvicorn
- Typer CLI
- PyTorch CUDA
- Packaging with `uv` / `pyproject.toml`

Default model: `black-forest-labs/flux-3-image-klein` (distilled, 16 steps, no CFG). API/CLI model id: `flux-3-klein`.

The Hugging Face repo is gated. The operator must accept the FLUX Kommunity License on the model page and set `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) before the first download. Weights live in the normal Hugging Face cache (`HF_HOME`); no extra download command in v1.

## Engine

Load once:

```python
pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
pipe.to("cuda")
```

- Prompt upsampler stays on (Diffusers default). Every generate and edit goes through it.
- Precision: FP8 when CUDA capability is Ada / Hopper / Blackwell (8.9+); otherwise BF16. VAE stays float32.
- Device: `cuda`. Fail at serve/start if CUDA is missing.
- `steps` default 16, allowed range 4–16 (distilled training range).
- `seed` optional; maps to `torch.Generator(device="cuda").manual_seed(seed)`.
- Size `WIDTHxHEIGHT` (example `1024x1024`) maps to `width` and `height`. Both must be multiples of 16 and at least 64.
- Generate default size: `1024x1024`.
- Edit default size: omitted so the pipeline uses the first reference image’s size.
- Edit images: any format PIL can open, converted to RGB, max 10.
- Return: PNG bytes plus the upsampler caption (`output=["images", "prompt"]`).

Generate path:

1. Validate prompt, size, seed, steps.
2. Acquire GPU lock.
3. `pipe(prompt=..., height=..., width=..., generator=..., num_inference_steps=..., output=["images", "prompt"])`.
4. Encode first image as PNG. Release lock.

Edit path:

1. Validate prompt and 1–10 RGB images.
2. Same lock + `pipe(..., image=images_or_list, ...)`.
3. PNG + caption. Release lock on success or failure.

## CLI

```
flux3 generate "PROMPT" [-o out.png] [--size 1024x1024] [--seed N] [--steps N] [--verbose]
flux3 edit "PROMPT" --image dog.png [--image mug.png ...] [-o out.png] [--size WxH] [--seed N] [--steps N] [--verbose]
flux3 serve [--port 3333]
```

- `-o` defaults to `out.png`.
- `--image` is repeatable, max 10, required on `edit`.
- `generate` / `edit` call the server when it is reachable; otherwise they load the engine in-process (slow cold start).
- Server URL: `FLUX3_BASE_URL` if set, else `http://<tailscale-ipv4>:<port>` (port from `--port` / `FLUX3_PORT`, default 3333).
- Reachable means `GET /health` returns 200. 503 (still loading) is not ready: poll every 2 seconds for up to 10 minutes, then fail. Connection refused → skip the server and use in-process one-shot.
- `serve` resolves Tailscale IPv4 with `tailscale ip -4` (first line). Bind that address only. If Tailscale is down or has no IPv4, exit 1 with a message to bring Tailscale up.
- No `--host`. No bind to `0.0.0.0` or `127.0.0.1`.
- On success, CLI writes the PNG and prints the output path. Verbose metadata (seed, revised prompt) goes to stderr when `--verbose`.

## HTTP API

No authentication. If a client sends `Authorization`, ignore it (OpenAI SDKs always send a Bearer token).

Listen: Tailscale IPv4, default port 3333.

### `POST /v1/images/generations`

JSON body:

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes | string, non-empty |
| `model` | no | must be `flux-3-klein` if present |
| `n` | no | must be 1 if present |
| `size` | no | `WIDTHxHEIGHT`, default `1024x1024` |
| `seed` | no | integer, extension field |
| `steps` | no | 4–16, default 16, extension field |
| `response_format` | no | only `b64_json` |

Unknown fields are ignored so stock OpenAI clients keep working.

### `POST /v1/images/edits`

`multipart/form-data` only (matches OpenAI image-edit clients):

| Field | Required | Notes |
|---|---|---|
| `prompt` | yes | string |
| `image` / `image[]` | yes | 1–10 files |
| `model`, `n`, `size`, `seed`, `steps`, `response_format` | no | same rules as generate |
| `mask` | — | if present, 400 (unsupported) |

`size` omitted: first reference image sets output size.

### Success body (both)

```json
{
  "created": 1730000000,
  "data": [
    {
      "b64_json": "<png base64>",
      "revised_prompt": "<upsampler caption>"
    }
  ],
  "size": "1024x1024",
  "output_format": "png"
}
```

`n` is always one image. No `url`. No usage/token object.

### Other routes

- `GET /health` — `200 {"status":"ok","model":"flux-3-klein"}` after the pipeline is loaded; `503 {"status":"loading"}` until then. Generate/edit return 503 with the error envelope while loading.
- `GET /v1/models` — list with one entry, `id: flux-3-klein`.

## Error handling

OpenAI-shaped envelope:

```json
{
  "error": {
    "message": "human readable",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

| Case | CLI | API |
|---|---|---|
| Missing/empty prompt, edit with no image, `n != 1`, >10 images, bad `size`, `steps` out of range, `response_format=url`, `mask` present, unknown `model` | exit 2, stderr | 400 `invalid_request_error` |
| Pipeline still loading | wait, then fail | 503 `server_error` |
| Weights missing, HF gated without token, CUDA missing | exit 1 | 503 `server_error` |
| OOM or pipeline exception | exit 1, lock released | 500 `server_error`, lock released |
| `serve` and no Tailscale IPv4 | exit 1 | — |

`param` is set when the bad field is known (`n`, `size`, `image`, `prompt`, `mask`, `model`, `steps`, `response_format`).

## Configuration

| Name | Default | Meaning |
|---|---|---|
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | unset | Hugging Face access for gated Klein weights |
| `HF_ENDPOINT` | `https://huggingface.co` | Hub base URL; `https://hf-mirror.com` downloads through a mirror |
| `HF_HOME` | HF default cache | where weights land |
| `FLUX3_PORT` | `3333` | serve port and CLI health check port |
| `FLUX3_BASE_URL` | `http://<tailscale-ip>:<port>` | CLI override for the API |
| `FLUX3_DEVICE` | `cuda` | must be CUDA in v1 |

## Testing

- Unit: `WIDTHxHEIGHT` parse (valid, not multiple of 16, too small); request validation (`n`, image count, mask, model).
- API with FastAPI TestClient and a fake engine that returns a 1×1 PNG: generate JSON, edit multipart, `/health` loading vs ready, `/v1/models`, 400 cases.
- CLI against the same fake engine: `generate` writes `-o`; `edit` requires `--image`.
- GPU tests marked `@pytest.mark.gpu`: one real generate and one real edit. Skipped without CUDA. CI does not download Hugging Face weights.

Engine is an injectable protocol so tests never import the real pipeline.

## Project layout

```
src/flux3/
  __init__.py
  cli.py          # Typer: generate, edit, serve
  api.py          # FastAPI app
  engine.py       # Diffusers wrapper + GPU lock
  schemas.py      # request/response models
  errors.py       # OpenAI error envelope
  tailscale.py    # `tailscale ip -4`
  sizes.py        # size string parse
tests/
  test_sizes.py
  test_api.py
  test_cli.py
  test_gpu.py     # gpu marker
pyproject.toml
README.md
```

## Decisions (locked)

- Local Klein, not BFL cloud
- Diffusers `ModularPipeline`, not BFL’s `flux3` package
- Python only (no Rust)
- OpenAI Images routes, not a custom REST
- Generate + edit; no boxes in v1
- Distilled Klein, 24 GB+ GPU, FP8 if available else BF16
- No auth; Tailscale IPv4 bind only
- `b64_json` only; `n=1`; prompt upsampler on

## Implicit choices (not voted, fixed here)

- FastAPI + Typer + uvicorn
- Ignore unknown JSON fields; ignore `Authorization`
- Edit is multipart only
- `mask` → 400
- CLI `-o` default `out.png`
- In-process CLI fallback when the server is down
- Health wait up to 10 minutes on CLI
- Bind Tailscale IPv4 only (not also `127.0.0.1`)
