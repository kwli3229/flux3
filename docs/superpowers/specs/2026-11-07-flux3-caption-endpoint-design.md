# flux3 image-to-text caption endpoint

HTTP helper that returns a pup caption for one or more images. No studio UI, no CLI, no job poll.

## Goal

```http
POST /v1/images/captions
```

Multipart, same image fields as edits. Optional prompt. One response with the caption text. GPU lock is shared with generate/edit; sd-server is not used.

## Non-goals

- Studio pane
- CLI `flux3 caption`
- Job queue / 202 poll
- Exposing llama `/v1/chat/completions` on Tailscale
- Persist captions
- `size`, `seed`, `steps`, `lora`, `mask`

## Engine

Add `Engine.caption(prompt: str, images: list[Image.Image]) -> str`.

`GGUFEngine.caption`:

- 503 if not ready (same as generate/edit)
- Take the existing `self._lock` (same lock as generate/edit)
- `pup.upsample(prompt, images=images)` — always the i2i path because images are required
- Return the caption string
- Do not call `sd.generate`, do not resolve LoRAs

Empty `prompt` is allowed. The i2i scaffold still says “Output the caption.”

Fake engines used in tests implement `caption` (return a deterministic string; LoadingEngine 503; BoomEngine 500).

## HTTP

`POST /v1/images/captions` multipart/form-data.

| Field | Rule |
|---|---|
| `image` / `image[]` | Required. 1–10 readable image files. Same decode as edits (RGB). |
| `prompt` | Optional string. Missing or blank → `""`. |

Other fields are ignored.

**200**

```json
{ "text": "<pup caption>", "model": "flux-3-klein" }
```

`text` is the pup string. `model` is `MODEL_ID`.

The handler runs `engine.caption` on a worker thread (`asyncio.to_thread`) so `/health` and job polls keep serving while this request waits on the GPU lock.

## Errors

Same OpenAI error envelope as the rest of the API.

| Status | When |
|---|---|
| 503 | Model not ready (`is_ready` false) |
| 400 | No image; more than 10 images; `mask` present; unreadable image file |
| 500 | Pup failed or returned empty caption |

## Tests

FakeEngine, no GPU.

- 200 with one PNG, no prompt: `caption` called with `""` and one image; body `text` / `model`
- 200 with prompt + two images: prompt and image count forwarded
- 400 no image
- 400 eleventh image
- 400 mask
- 503 LoadingEngine
- 500 BoomEngine

## Files

- `src/flux3/engine.py` — Protocol + `GGUFEngine.caption`
- `tests/fake_engine.py` — `caption` on fakes
- `src/flux3/api.py` — route
- `tests/test_api.py`, `tests/test_engine.py`
- `README.md`, `start.sh` — curl example
