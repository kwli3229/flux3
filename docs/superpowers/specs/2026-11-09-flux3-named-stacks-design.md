# flux3 named stacks

One live image stack at a time. Stack definitions live on disk. Serve starts on a stack. Switching recycles **llama-server** and **sd-server** inside the same Python/uvicorn process. Tailscale bind stays. Health is 503 while swapping.

GGUF engine contract stays (`2026-11-05-flux3-sdcpp-gguf-design.md`). This spec adds stack files, start `--stack`, `GET /v1/models` listing, and `POST /v1/stacks/load`.

## Goal

```bash
flux3 serve --stack flux-3-klein          # or FLUX3_STACK
curl -s $TS:3333/v1/models                # every stack id; loaded one has loaded: true
curl -s -X POST $TS:3333/v1/stacks/load \
  -H 'content-type: application/json' \
  -d '{"id":"flux-3-klein"}'              # GPU lock, stop children, start that stack
```

## Non-goals

- Hot-swap without stopping GPU children
- Two DiTs in VRAM
- Studio stack picker
- A second model family in this change (only Klein is defined; the loader is generic)
- Changing JobStore, JPEG, or studio columns
- `uv sync`

## Stack file

`stacks/flux-3-klein.toml` (repo root, shipped with the package data or read from repo root next to `src/`). Fields:

```toml
id = "flux-3-klein"

[weights]
pup_repo = "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
pup_file = "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
mmproj_file = "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
prompts_file = "system_prompts.json"
te_repo = "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
te_file = "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
dit_repo = "AtomicChat/FLUX-3-Image-Klein-GGUF"
dit_file = "FLUX-3-Image-Klein-AD-Q5_K.gguf"
vae_repo = "AtomicChat/FLUX-3-Image-Klein-GGUF"
vae_file = "vae/ae.safetensors"

[llama]
ngl = 99
ctx = 8192

[sd]
cfg_scale = 1.0
sampling_method = "euler"

[limits]
min_steps = 4
max_steps = 16
default_steps = 16
default_size = "1024x1024"
max_edit_images = 10

[pup]
max_tokens = 3584
presence_penalty = 1.5
i2i_scaffold = """Reference images follow in order (the first image, the second image, ...).
User request: {instruction}
Output the caption."""
```

VAE still prefers a local gated Klein `ae.safetensors` when present (`HF_KLEIN_ID` / `vae/ae.safetensors` in cache), else `vae_repo` / `vae_file`.

`src/flux3/stack.py`: `list_stacks() -> list[Stack]`, `load_stack(id) -> Stack`. Stdlib `tomllib`. Directory: `stacks/` at repo root (`Path(__file__).resolve().parents[2] / "stacks"`). Missing file or unknown `id` → `InvalidRequestError` (400) for HTTP/CLI load; start-time unknown id → `ServerError` 503 and serve load thread still `os._exit(1)` on failure.

App-level stays in `constants.py`: port, JPEG quality, job TTL, dim multiple, llama/sd git pins, `HF_KLEIN_ID`. Klein GGUF names, pup scaffold, step limits move into the toml. `MODEL_ID` default remains `flux-3-klein` only as the default stack id string.

## Start

- Env `FLUX3_STACK` (default `flux-3-klein`)
- `flux3 serve --stack NAME` (overrides env)
- `GGUFEngine.load()`: `load_stack` → `download_weights(stack)` → `start_children(stack, weights)`
- Engine keeps `stack_id` (the toml `id`)
- `GET /health` when ready: `{"status":"ok","model":"<stack_id>"}`. While loading or swapping: 503 `{"status":"loading"}`
- `GET /v1/models`: OpenAI list of every toml `id`, `object: "model"`, `owned_by: "flux3"`, plus `"loaded": true` on the current stack and `false` on others

Generate/edit `model` field, if present, must equal the **loaded** stack id (same 400 as today when it is not `flux-3-klein`).

`start.sh start` passes through `FLUX3_STACK` (already in the environment when `exec flux3 serve`).

## Switch

`POST /v1/stacks/load` JSON `{"id":"<stack>"}`. No auth.

| Case | Status | Body |
|---|---|---|
| missing/non-string id | 400 | invalid_request_error |
| unknown id | 404 | `stack not found` (`ServerError`) |
| already loaded | 200 | `{"id":"...","status":"ok"}` no-op (do not recycle children) |
| success | 200 | `{"id":"...","status":"ok"}` |
| children fail to come up | 503 | stay not-ready; log; do not keep dead children |

Sequence for a real switch:

1. Set engine not ready (health 503; generate/edit/caption 503)
2. Acquire the engine GPU lock (waits for in-flight generate/edit/caption)
3. Stop current llama-server and sd-server
4. `download_weights` + `start_children` for the new stack
5. Point pup/sd clients at the new URLs, set `stack_id`, ready=true, release lock

Queued JobStore jobs that were waiting run on the **new** stack. In-RAM job results stay. Do not kill uvicorn.

CLI:

- `flux3 stacks` — GET `/v1/models` from the running server, print ids (mark loaded)
- `flux3 stack NAME` — POST `/v1/stacks/load`. Serve down → exit 1, `start flux3 serve`

## Engine

`Engine` protocol gains:

- `stack_id: str` (attribute or property)
- `switch(stack_id: str) -> None` — the sequence above; FakeEngine sets `stack_id` and stays ready (no children)

`GGUFEngine.switch` is the real recycle. Tests use FakeEngine / mocked `download_weights` and `start_children`.

## Tests

FakeEngine and tmp toml, **no GPU**.

- Parse the shipped Klein toml; unknown id errors
- `GET /v1/models` lists ids; `loaded` true only on current
- `POST /v1/stacks/load` unknown 404; same id 200 no-op
- FakeEngine `switch` updates `stack_id`; health 503 while a test FakeEngine reports not ready
- `download_weights` / `start_children` receive stack fields (mocks)

## Files

- `stacks/flux-3-klein.toml`
- `src/flux3/stack.py`
- `src/flux3/weights.py`, `supervisor.py`, `engine.py`, `serve.py`, `cli.py`, `api.py`, `constants.py`, `schemas.py`
- `tests/test_stack.py`, `tests/test_api.py`, `tests/fake_engine.py`
- `README.md`, `start.sh`
