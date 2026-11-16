# flux3 HyperFlow H3 Flash video (4-step, two-pass, ~9 s)

A third live stack family on the same llama-server + sd-server process. Named stacks stay. This spec adds family `h3v`, ships Video Rebirth HyperFlow H3 Flash FL2VA Q4_K_M, and a thin video job API.

Image generate/edit stay PNG `img_gen`. Video is `POST /sdcpp/v1/vid_gen` (sd.cpp `examples/server/api.md`). One live stack at a time.

## Goal

```bash
flux3 stack hyperflow-h3-flash-fl2va
curl -s http://$TS:3333/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a fox trots through snow"}'
# 202 job; poll GET /v1/jobs/{id}; GET /v1/jobs/{id}/video → WebM
```

T2VA only. Two-pass latent hires. Locked 4 steps. Default ~9 s at 24 fps.

## Non-goals

- Studio Video tab or seed/size UI for video
- First/last frame (`init_image` / `end_image`)
- Ref2VA, reference video/audio
- Learned 3D latent upscaler checkpoint
- `flux3 video` CLI subcommand (HTTP + README curl is enough)
- Changing image JPEG sidecar behavior
- `uv sync`
- Stopping GPU serve except a user-asked stack load

## Family

`family` is `klein | sdxl | h3 | h3v`. Unknown family is a parse error.

`h3v` uses the same pup + TE + DiT + VAE keys as `h3`, plus required `audio_vae_repo` / `audio_vae_file`. Mixing `checkpoint_*` into `h3v` is a parse error. `always_loras` and `embeddings` are allowed (unused on the shipped stack).

`GET /v1/models` `family` includes `h3v`. `form` keys stay the same as today (`default_size` is the **draft** canvas). `max_edit_images` is 0 on the shipped video stack. `negative_prompt` and `strength` are `null`.

## Stack file

`stacks/hyperflow-h3-flash-fl2va.toml`:

```toml
id = "hyperflow-h3-flash-fl2va"
family = "h3v"

[weights]
pup_repo = "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
pup_file = "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
mmproj_file = "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
prompts_file = "system_prompts.json"
te_repo = "unsloth/MiniMax-H3-GGUF"
te_file = "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"
dit_repo = "VideoRebirthAI/hyperflow-h3-flash"
dit_file = "fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"
vae_repo = "Comfy-Org/MiniMax-H3"
vae_file = "vae/minimax_h3_video_vae_fp16.safetensors"
audio_vae_repo = "Comfy-Org/MiniMax-H3"
audio_vae_file = "vae/minimax_h3_audio_vae_fp32.safetensors"

[llama]
ngl = 99
ctx = 8192

[sd]
cfg_scale = 1.0
sampling_method = "euler"
offload_to_cpu = true
max_vram = 12
sigmas = "hyperflow-h3-flash-4"
hires_upscaler = "Latent (bicubic)"
hires_width = 1216
hires_height = 672

[limits]
min_steps = 4
max_steps = 4
default_steps = 4
default_size = "864x480"
max_edit_images = 0
min_frames = 5
max_frames = 362
default_frames = 226

[pup]
max_tokens = 3584
presence_penalty = 1.5
i2i_scaffold = """Reference images follow in order (the first image, the second image, ...).
User request: {instruction}
Output the caption."""
```

`StackSd` gains `hires_upscaler: str = ""`, `hires_width: int | None = None`, `hires_height: int | None = None` (required non-empty / positive for `h3v`).

`StackLimits` gains `min_frames: int | None = None`, `max_frames: int | None = None`, `default_frames: int | None = None` (all required ints for `h3v`; omitted/None on image families).

`WeightPaths` gains `audio_vae: str = ""`. `download_weights` for `h3v` fetches TE, DiT, video VAE, and audio VAE.

License: MiniMax-H3 Community License (same exclusion list as H3 Image). HyperFlow is a derivative of MiniMax-H3.

## Children

llama-server unchanged (captions). sd-server for `h3v`:

```
--diffusion-model <dit>
--llm <te>
--vae <video vae>
--audio-vae <audio vae>
--cfg-scale 1.0
--sampling-method euler
--sigmas hyperflow-h3-flash-4
--offload-to-cpu
--max-vram 12
--lora-model-dir <loras/>
--embd-dir <embeddings/>
```

`--vae-tiling` is on for `h3v` (decode of a ~9 s clip). No `--force-sdxl-vae-conv-scale`.

## Runtime

GPU lock order unchanged. Inner 503 still means missing/dead pup, sd, or children.

**Video generate.** Skip pup. User prompt is `vid_gen.prompt`. `revised_prompt` is that prompt. No images.

**Image generate/edit** while `family == "h3v"`: HTTP 400 `param=family` ("image generate is not supported on this stack" / "image edit is not supported on this stack"). Engine methods raise `InvalidRequestError` with that param so FakeEngine tests and the worker agree.

**Video generate** while family is not `h3v`: HTTP 400 `param=family`.

**Caption.** Still pup on llama-server for `h3v`.

### Frame grid

24 fps, MiniMax-H3 `17k + 5`, ceil, min 5:

```
aligned = 17 * ceil((n - 5) / 17) + 5
```

If `video_frames` is sent, it must be an integer in `[min_frames, max_frames]` **before** align (else 400 `param=video_frames`). Then align (ceil, so it only grows). If the aligned value exceeds `max_frames`, 400 `param=video_frames`.

Default `n = 226` → 9.42 s. `216` (in range) aligns to `226`. `4` is 400. Max `362` → 15.08 s.

### Size

Draft size from request `size` or `limits.default_size`. For `h3v`, width and height must be ≥ 64 and a **multiple of 32** (not the image `DIM_MULTIPLE` of 16). Hires target is stack-fixed 1216×672; not a request field.

### `vid_gen` body

Pinned sd.cpp native async contract (`POST /sdcpp/v1/vid_gen`, poll `GET /sdcpp/v1/jobs/{id}`):

```json
{
  "prompt": "<user prompt>",
  "width": 864,
  "height": 480,
  "video_frames": 226,
  "fps": 24,
  "output_format": "webm",
  "sample_params": {
    "sample_method": "euler",
    "sample_steps": 4,
    "custom_sigmas": [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0],
    "guidance": {"txt_cfg": 1.0}
  },
  "hires": {
    "enabled": true,
    "upscaler": "Latent (bicubic)",
    "target_width": 1216,
    "target_height": 672,
    "steps": 4,
    "custom_sigmas": [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0]
  }
}
```

`seed` omitted unless the request sent one. No `init_image`, `end_image`, `ref_images`, `lora`.

Completed sd-server job: `result.b64_json` is the WebM (optional `data:` prefix stripped like images), plus `fps` and `frame_count`. Poll timeout 1800 s.

## HTTP

`POST /v1/videos/generations` JSON:

| field | rule |
| --- | --- |
| `prompt` | required non-empty string |
| `size` | optional `WIDTHxHEIGHT`; omit → `864x480` |
| `seed` | optional int |
| `video_frames` | optional int; omit → 226; then align |
| `steps` | if sent, must be 4; otherwise ignore and use 4 |
| `mask` / `negative_prompt` / `strength` / `lora` / images | 400 |

202 + `Location: /v1/jobs/{id}`. Job `kind` is `"video"`. Same FIFO, 8 queued max, 429, cancel, TTL as image jobs.

Succeeded job `result` (no JPEG rewrite):

```json
{
  "created": 0,
  "data": [{"b64_json": "<webm b64>", "revised_prompt": "<prompt>"}],
  "size": "1216x672",
  "output_format": "webm",
  "mime_type": "video/webm",
  "fps": 24,
  "frame_count": 226
}
```

`size` / `fps` / `frame_count` come from the sd-server result when present; otherwise stack hires size, 24, and aligned frames.

`GET /v1/jobs/{id}/video` — WebM bytes, `Content-Type: video/webm`, attachment filename `{stem}.webm`. 409 if the job is not a succeeded video.

`GET /v1/jobs/{id}/jpeg` and `/png` — 409 `job has no image` for `kind == "video"`. Image jobs unchanged.

`GET /v1/jobs/{id}` uses the JPEG rewrite only when `kind != "video"`.

## Engine / jobs

`VideoResult`: `webm: bytes`, `revised_prompt: str`, `width: int`, `height: int`, `fps: int`, `frame_count: int`.

`Engine.video(prompt, *, width, height, seed, steps, frames) -> VideoResult`.

`JobStore` `kind == "video"` calls `engine.video` (no images). `kind == "generate"` / `"edit"` unchanged.

`SdClient.video(...)` posts `vid_gen` and returns `(webm_bytes, fps, frame_count)`.

FakeEngine records `video_calls` and returns a non-empty bytes fixture `_webm_bytes()` (need not be a decodable WebM). `/video` body equals that fixture.

## Errors

| case | status | param |
| --- | --- | --- |
| video POST on klein/sdxl/h3 | 400 | family |
| image generate/edit on h3v | 400 | family |
| empty prompt | 400 | prompt |
| size not `WxH` / not ×32 / too small | 400 | size |
| frames after align outside [5, 362] | 400 | video_frames |
| steps not 4 | 400 | steps |
| sd-server job failed | job `failed` | — |
| queue full | 429 | — |

## Tests

FakeEngine + tmp tomls, **no GPU**.

- Parse shipped `h3v` toml; klein/h3 with `audio_vae_*` is a mix error; `h3v` without audio VAE is a parse error
- Supervisor argv includes `--audio-vae`, `--sigmas hyperflow-h3-flash-4`, `--vae-tiling`
- `SdClient.video` posts `/sdcpp/v1/vid_gen` with draft size, 226 frames, fps 24, hires bicubic 1216×672, flash-4 sigmas on both passes
- Video POST 202 `kind=video`; poll result is webm (not jpeg); `/video` 200; `/jpeg` 409
- Image generate on FakeEngine loaded as `h3v` is 400 `family`; video POST on klein is 400 `family`
- `216` frames aligns to `226`; `4` frames 400 (below `min_frames` before align)
- Caption still calls pup on `h3v`

## README

One curl block under stacks: load HyperFlow, POST `/v1/videos/generations`, poll, save `/video`. Note 4-step two-pass, default 864×480 → 1216×672, 226 frames (~9.4 s), MiniMax-H3 community license.
