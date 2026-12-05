# flux3

CLI and OpenAI-compatible HTTP API for **FLUX 3 Image Klein** via llama.cpp (prompt upsampler) and stable-diffusion.cpp (image GGUF). Binds Tailscale IPv4 only.

## Requirements

- Python 3.11+
- NVIDIA GPU, 24 GB+ VRAM, CUDA toolkit 13.4 at `/opt/cuda`
- cmake, git, C++ compiler
- [Tailscale](https://tailscale.com/) up
- `scripts/build-engines.sh` once (writes `bin/llama-server` and `bin/sd-server`)

AtomicChat GGUFs are ungated. `HF_TOKEN` is only needed if you rely on a local gated Klein `ae.safetensors` and it is missing (fallback downloads AtomicChat `vae/ae.safetensors`). Klein generate/edit is euler, CFG 1, 4–16 steps (default 16). Optional `scheduler` and `sigmas` are omitted so sd.cpp uses the Flux/Klein discrete schedule. Per-stack `[sd]` also covers `vae_tiling` / `vae_tile_size` / `vae_tile_overlap`, `force_sdxl_vae_conv_scale`, `backend`, `diffusion_fa`, and `default_strength` (img2img; SDXL 0.3). `[pup] caption_format` is the omitted-request caption recipe (`default` or `yaml`). `[limits] preset_size` is the studio size-button list (`WIDTHxHEIGHT`); omitted falls back to `default_size`. Klein ships VAE tiles `512x512` / `0.5`. Both SDXL stacks, Qwen, and HyperFlow ship `256x256` / `0.5`. H3 Image ships tiling off. 10eros stage-2 tiles stay under `[comfy]`.

## Install

```bash
uv venv --python 3.12
uv sync --extra dev
source .venv/bin/activate
./scripts/build-engines.sh
```

## Serve (Tailscale only, port 3333, no auth)

```bash
./start.sh start      # foreground; Ctrl+C stops
./start.sh stop
./start.sh restart
./start.sh status
./start.sh health
./start.sh check
./start.sh api
```

Browser studio on the same port: `http://<tailscale-ip>:3333/` (header stack select; Edit tab default; generate/edit; live queue and recent results; JPEG preview with a PNG link). The selector chooses the next render's stack without interrupting current work. The form follows that selection; a separate header label shows the loaded stack. Restart serve after pulling so static files reload.

Toggle **Logs** in Studio's left rail to view the latest 500 HTTP access lines. It refreshes every 10 seconds while visible, preserves each line without wrapping, and scrolls horizontally for long lines. The view follows new entries when scrolled to the bottom. `GET /v1/logs` returns the same in-memory history; it starts empty after a server restart and omits its own polling requests. Terminal logging continues as usual.

Studio remembers each stack's prompt, steps, size, seed, LoRA, tab, and negative/strength in this browser (`localStorage`). Dropped edit images stay per stack in this tab only. Show pins a file into Refs/Caption across stacks; Edit Run still sends the drop well.
Edit: Mask on the first drop-well thumb opens a popup (brush / invert / colors / erase / clear). Painted pixels inpaint image 1. Empty canvas omits mask. Studio exports a separate PNG alpha mask: transparent pixels are editable, opaque pixels are protected, and partial alpha produces a soft mask. The API requires mask dimensions to match the first source image. RGB masks remain supported as a Flux3 extension (white edits, black preserves).

Image API compatibility: `/v1/images/generations` and `/v1/images/edits` return HTTP 200 with `created` and PNG `data[].b64_json` after the shared queue finishes rendering. Supported standard fields are `model` (installed stack ID), `prompt`, `n=1`, `size`, `response_format=b64_json`, and `user` (accepted but unused); edits accept `image`/`image[]` and a separate `mask`. Unsupported options such as `quality`, `style`, and streaming return 400 rather than being silently ignored. Flux3 steps, seed, LoRA, negative prompt, strength, and mask inversion remain extensions where supported by the selected stack. Requests time out after 30 minutes; the queued job is not cancelled by that timeout. Clients may need a longer HTTP timeout for slow renders.

**Migration:** clients that previously expected 202 from `/v1/images/*` must use `/v1/jobs/images/*`. Studio and CLI already use those routes. Video and Longtake endpoints are unchanged.

zsh completion:

```zsh
eval "$(./start.sh completion zsh)"
```

Render submissions accept `model` (a stack ID), validate against that stack, and retain their target and request settings in FIFO order. Omitting `model` uses the currently ready stack. The worker finishes each job before loading the next job's stack, reuses matching loaded stacks, and keeps the last stack resident when idle. Explicit-model jobs can be queued during loading (`GET /health` returns 503). Manual stack changes, captions, and Maya chat return 409 when the engine is busy; active direct operations hold queued renders until they finish. A failed stack load fails that job and the queue continues.

Chat admits up to **8 outstanding requests** against the loaded Maya backend, which schedules their inference. The ninth returns HTTP 429. Admitted requests keep Maya resident until their responses finish or disconnect. Once a render is queued, new chat requests return 409 so the render can proceed after existing chats finish. This does not enable eight simultaneous GPU decodes; existing backend scheduling and request timeouts still apply.

CLI `generate` / `edit` need this server; they do not load models in-process. `./start.sh start` sets `HF_HOME` (default `.hf-cache`), `HF_HUB_DISABLE_XET=1`, and unsets `HF_ENDPOINT` / `HF_HUB_OFFLINE`.

## Config

| Variable | Default | Meaning |
|---|---|---|
| `HF_HOME` | HF default | GGUF cache |
| `FLUX3_PORT` | `3333` | Tailscale bind / CLI health |
| `FLUX3_BASE_URL` | `http://<tailscale-ip>:3333` | CLI override |
| `FLUX3_LLAMA_SERVER` | `bin/llama-server` | llama-server binary |
| `FLUX3_SD_SERVER` | `bin/sd-server` | sd-server binary |
| `FLUX3_MODELS_DIR` | `models/` | Comfy-shaped tree (`loras`, `embeddings`, `latent_upscale_models`, later `diffusion_models` / `vae`) |
| `FLUX3_LORA_DIR` | `models/loras/` | Local Klein/Comfy-named LoRA adapters (`*.safetensors` / `*.ckpt`); also the downloaded DMD2 file |
| `FLUX3_EMBD_DIR` | `models/embeddings/` | Textual inversion files (`*.safetensors`); sd-server `--embd-dir` |
| `FLUX3_HIRES_DIR` | `models/latent_upscale_models/` | H3 learned latent upscaler; sd-server `--hires-upscalers-dir` |
| `FLUX3_STACK` | `flux-3-klein` | Stack id (`stacks/<id>.toml`); stacks have `family` (`klein`, `sdxl`, `h3`, `h3v-sdcpp`, `h3v-comfy`, or `qwen`); `flux3 serve --stack` overrides |
| `FLUX3_COMFY_ROOT` | `vendor/comfyui` | Headless ComfyUI clone (`scripts/setup-comfy.sh`) |

Drop adapters in `models/loras/` (or `FLUX3_LORA_DIR`). Restart serve once after this feature so sd-server has `--lora-model-dir`; new files after that load without another restart.

CyberRealistic XL v10.0 FP16 + DMD2 LoRA (`tianweiy/DMD2`, CC-BY-NC-4.0) is the shipped `sdxl` stack. Generate is txt2img; edit is img2img with one image and optional `strength` (default 0.3); captions still use llama-server. Prompt upsample (pup) is skipped on generate/edit. The DMD2 file is copied into `models/loras/` (same dir as request LoRAs). Default negative is `sdxl_cyberrealistic_simpleneg` (Cyberdelia [CyberRealistic Negative SDXL](https://civitai.com/models/1531979), copied into `models/embeddings/` as that token). CLI `--size` default stays `1024x1024`; the server applies the loaded stack's step/size/edit limits. One live stack at a time.

`janku-v5-illustrious` is janxd Janku v5.0 (Illustrious / NoobAI / RouWei, FAIPL-1.0-SD, NSFW). The [John6666 Diffusers repo](https://huggingface.co/John6666/janku-v5-nsfw-trained-noobai-rou-wei-illustrious-xl-v50-sdxl) is split; sd-server needs one `--model` file, so the stack downloads `Bairyk/JANKUV5NSFWTrainedNoobai_v50.safetensors` (Civitai v5.0 SHA256 `217daae8…`). Euler a, CFG 3, clip skip 2, 20–40 steps (default 30). No DMD2. Default negative is `lazyneg`; generate/edit prepend `lazypos` unless the prompt already has it (janxd [Lazy Embeddings](https://civitai.com/models/1302719), copied into `models/embeddings/`).

`qwen-image-21-turbo-uncensored` (family `qwen`) is AtomicChat [Qwen-Image-2.1-Turbo](https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-GGUF) `Q8_0` DiT plus [uncensored Qwen3-VL-8B](https://huggingface.co/AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF) `Q8_0` TE on **sd-server**. VAE is Comfy-Org `qwen_image_2.1_vae_bf16`. Generate/edit skip pup. Locked **8 steps**, CFG 1, `euler`, `--sigmas qwen-image-2.1-turbo`. Prefix cache on. `--offload-to-cpu --max-vram 16`. `[sd] vae_tiling` 256×256 / 0.5. Size ×32. Denoiser is Qwen Research License; encoder Apache-2.0. Needs sd.cpp with Qwen Image 2.1 (`32d516c`).

MiniMax-H3-Image (`minimax-h3-image-heretic-q4`, family `h3`) uses AtomicChat `AD-Q4_K` DiT, nif0's H3-specific Heretic Qwen3-VL-32B Q4_K_M encoder with its separate F16 vision projector, and Comfy-Org FP16 image VAE. Requires an H3-capable `sd-server` with separate `--llm_vision` loading. Generation/editing automatically expand prompts with the Klein helper; set `[pup] auto_expand = false` to bypass expansion. Steps are locked to 6; `--offload-to-cpu --max-vram 12` and diffusion flash attention are enabled. The helper and its projector use GPU offloading for prompt expansion; the reduced sd.cpp memory budget leaves room for the resident helper. The encoder and projector total about 16.13 GB on disk. Generation has succeeded locally; reference-image fidelity and automatic expansion quality remain unverified. MiniMax-H3-Image Community License excludes EU, UK, Korea, and the USA.

HyperFlow H3 Flash (`hyperflow-h3-flash-fl2va`, family `h3v-sdcpp`) is 4-step T2VA with two-pass **learned 3D latent upscaler** (LBH-123-AI, fp16, all CUDA) 640×352 → 1312×736 (~2× of half-736, ×32), default 192 frames (8.0 s at 24 fps). Image generate/edit return 400 while this stack is loaded. Captions still use llama-server pup. MiniMax-H3 Community License excludes EU, UK, Korea, and the USA. First load downloads the Flash FL2VA GGUF, Comfy-Org video/audio VAEs, and the latent upscaler.

`10eros-max-turbo-beta7` (family `h3v-comfy`) runs [LokkenJP TenEros Max learned HQ](https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned) (`beta7_fix1_activation_learned_HQ`, ~18.7 GB INT8) through **headless ComfyUI**, not sd-server. Same `POST /v1/videos/generations` as HyperFlow. Image generate/edit/captions return 400. Default size is the final canvas 1920×1088 (near 1080p); stage 1 is half of that rounded to ×32 (960×544). `size` is the final WxH; both stages snap to the nearest multiple of 32. 56 frames, 8 steps. Stage-2 latent refiner now defaults to **1 step** (`[comfy] refiner_steps`); it was 6 steps at 0.18 denoise. `GET /v1/models` exposes this setting in the stack form. Optional multipart `first_frame` and `last_frame` pin start/end on the Semantic Bridge node (omit both = T2V). `mode=reference` with 1–9 `ref_image` stills swaps cond to `MiniMaxH3ReferenceToVideo` (`<Picture i>`, no video refs yet). `[comfy] ref_image_size` is `match` (shrink to canvas area) or `max` (keep up to a 2048 short edge; 10eros default). Stage-2 spatial tiles are stack settings under `[comfy]`: `tile_cols` × `tile_rows` (default 2×1), `tile_overlap` and `tile_fade` in pixels (multiples of 32), `masked_area_noise` on the seam. `1×1` turns tiling off. Downloads [Semantic Bridge](https://huggingface.co/speach1sdef178/MiniMax-H3-Semantic-Bridge) (~11 MB text-cond adapter) into `models/semantic_bridge/` and the same LBH 3D latent upscaler as HyperFlow. `scripts/setup-comfy.sh` also clones MMH3 Ultimate Upscale and extracts the Semantic Bridge custom nodes. One live GPU stack: Comfy **or** llama+sd-server. MiniMax-H3 Community License. Workflow JSON is `stacks/10eros-max-turbo-beta7.json` (Civitai Semantic Bridge + Ultimate Upscale graph inlined for the Comfy API).

In Studio, **Video style** on `10eros-max-turbo-beta7` defaults to **Base only**. Choose **Seedreamstyle** or **HMNSFW Extreme Realism** to apply a model-only LoRA. Each starts at an adjustable strength of `0.75`, configured in `[[comfy.loras]]`. Install the corresponding `.safetensors` file in `models/loras/`. Seedreamstyle uses the `seedreamstyle.` prompt trigger. HMNSFW Extreme Realism has no documented trigger. [HMNSFW Extreme Realism model files](https://huggingface.co/Sentinel7/h3/tree/main/2834417/3446189)

For `POST /v1/videos/generations`, set the JSON or multipart `lora` field to `Seedreamstyle_H3_Resume_6K.safetensors:0.75` or `HMNSFW-Extreme-Realism.safetensors:0.75`. Omit `lora` for Base only. All three options use the full two-stage workflow.

## CLI

```bash
flux3 serve --stack flux-3-klein
flux3 stacks
flux3 stack flux-3-klein
flux3 stack cyberrealistic-xl-v10-dmd2
flux3 stack janku-v5-illustrious
flux3 stack minimax-h3-image-heretic-q4
flux3 stack hyperflow-h3-flash-fl2va
flux3 stack 10eros-max-turbo-beta7
flux3 generate "a red bicycle against a white wall" -o bike.png
flux3 generate "a red bicycle" --lora my_style --lora film:0.6 -o out.png
flux3 edit "put a red bandana on the dog" --image dog.png -o out.png
```

`--lora name` or `--lora name[:strength]` is repeatable (strength 0–2, default 1.0). If `flux3 serve` is healthy, the CLI uses it.

## 3D Prop prototype

Set `FLUX3_PROP_FORGE` in the `flux3 serve` environment to the root of an [img2threejs checkout](https://github.com/img2threejs/img2threejs). The default is `vendor/img2threejs`. The server needs the Qwen4 and Flux.3 Klein stacks installed.

```bash
flux3 prop lamp.png --prompt 'Preserve the curved stem and brass finish' -o props
flux3 prop --resume "$PROP_JOB_ID" -o props
```

Submit one multipart `image` and an optional `prompt` to `POST /v1/jobs/props`. Poll `GET /v1/jobs/{id}` for `status` and `stage`. A single queue job holds the shared advisory GPU lock through the Qwen4 analysis, Klein edit, Qwen4 spec, and Forge build. The original image takes precedence when the generated view disagrees with it.

The CLI prints the job ID and downloads successful artifacts to `props/<job-id>/` by default. Read individual checkpoints via `GET /v1/jobs/{id}/prop/{name}`. Artifacts include `reference.png`, `plan.json`, `support.png`, `spec.json`, and `model.ts` as each stage finishes. A successful result is an unreviewed Three.js blockout. Forge validation failures can include `forge-blocked.json`.

`POST /v1/jobs/{id}/prop/resume` returns a new job ID and reuses completed checkpoints from the earlier attempt. If Forge rejected the spec, Qwen4 gets the validation findings for one revision per resumed job. Checkpoints persist under `FLUX3_PROP_DIR`, which defaults to `~/.cache/flux3/props`, and can be resumed by ID after a server restart.

## API

POST `/v1/jobs/images/generations` and `/v1/jobs/images/edits` return **202** with a job id. Poll `GET /v1/jobs/{id}` until `status` is `succeeded`; `result.data[0].b64_json` is JPEG (`output_format: jpeg`). `GET /v1/jobs/{id}/jpeg` is the same JPEG as a file; `GET /v1/jobs/{id}/png` is the lossless master. `DELETE /v1/jobs/{id}` cancels a job that is still queued. Eight waiting jobs max; the next POST is 429 with `Retry-After: 30`. `GET /v1/models` lists stacks with `family` (`klein`, `sdxl`, `h3`, `h3v-sdcpp`, `h3v-comfy`, or `qwen`), `loaded`, and `form`.

```bash
TS=$(tailscale ip -4 | head -1)

curl http://$TS:3333/health
curl http://$TS:3333/v1/models
curl -X POST http://$TS:3333/v1/stacks/load \
  -H 'content-type: application/json' \
  -d '{"id":"flux-3-klein"}'

JOB=$(curl -s -D - http://$TS:3333/v1/jobs/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux-3-klein","prompt":"a red fox in snow","size":"1024x1024"}' \
  | awk 'BEGIN{IGNORECASE=1} /^location:/{print $2}' | tr -d '\r')
while body=$(curl -s "http://$TS:3333$JOB"); do
  status=$(printf '%s' "$body" | jq -r '.status')
  case "$status" in
    succeeded) break ;;
    failed|cancelled) printf '%s\n' "$body" | jq -r '.error.message // .status' >&2; exit 1 ;;
  esac
  sleep 1
done
printf '%s' "$body" | jq -r '.result.data[0].b64_json' | base64 -d > fox.jpg
curl -o fox.png "http://$TS:3333$JOB/png"

JOB=$(curl -s -D - http://$TS:3333/v1/jobs/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux-3-klein","prompt":"a red bicycle","lora":["my_style"]}' \
  | awk 'BEGIN{IGNORECASE=1} /^location:/{print $2}' | tr -d '\r')
while body=$(curl -s "http://$TS:3333$JOB"); do
  status=$(printf '%s' "$body" | jq -r '.status')
  case "$status" in
    succeeded) break ;;
    failed|cancelled) printf '%s\n' "$body" | jq -r '.error.message // .status' >&2; exit 1 ;;
  esac
  sleep 1
done
printf '%s' "$body" | jq -r '.result.data[0].b64_json' | base64 -d > styled.jpg

JOB=$(curl -s -D - http://$TS:3333/v1/jobs/images/edits \
  -F 'prompt=make it night' \
  -F 'image=@fox.png' \
  | awk 'BEGIN{IGNORECASE=1} /^location:/{print $2}' | tr -d '\r')
while body=$(curl -s "http://$TS:3333$JOB"); do
  status=$(printf '%s' "$body" | jq -r '.status')
  case "$status" in
    succeeded) break ;;
    failed|cancelled) printf '%s\n' "$body" | jq -r '.error.message // .status' >&2; exit 1 ;;
  esac
  sleep 1
done
printf '%s' "$body" | jq -r '.result.data[0].b64_json' | base64 -d > night.jpg
```

```bash
curl -X POST http://$TS:3333/v1/stacks/load \
  -H 'content-type: application/json' \
  -d '{"id":"hyperflow-h3-flash-fl2va"}'

JOB=$(curl -s -D - http://$TS:3333/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"a fox trots through snow"}' \
  | awk 'BEGIN{IGNORECASE=1} /^location:/{print $2}' | tr -d '\r')
while body=$(curl -s "http://$TS:3333$JOB"); do
  status=$(printf '%s' "$body" | jq -r '.status')
  case "$status" in
    succeeded) break ;;
    failed|cancelled) printf '%s\n' "$body" | jq -r '.error.message // .status' >&2; exit 1 ;;
  esac
  sleep 1
done
curl -o fox.mp4 "http://$TS:3333$JOB/video"
```

Caption an image (no job poll):

```bash
curl -s http://$TS:3333/v1/images/captions \
  -F 'image=@fox.png' \
  -F 'prompt=what is in this image' | jq -r .text

# structured YAML (intent / subject / cinematography / lighting / ...)
curl -s http://$TS:3333/v1/images/captions \
  -F 'image=@fox.png' \
  -F 'format=yaml' | jq -r .text
```

Prompt is optional. Up to 10 images (`image` or `image[]`). Captioning uses the loaded stack and returns 409 while the engine or render queue is busy. Omitted `format` uses the loaded stack `[pup] caption_format` (`default` on shipped stacks: Klein i2i prose). `format=yaml` is the eight-key, intent-first YAML recipe. Recipes live in `prompt-recipes/*.md`.

Studio's **Upsampler** uses Inkling 2 Mini to refine image prompts with the selected recipe and optional modifier. It checks the loaded stack and switches to Inkling 2 Mini only when needed. Recipe buttons list every recipe except `default`; the selected file's instructions are sent as the chat system prompt. Results appear in the **Prompts** column. `GET /v1/captions/formats/{name}` returns a recipe's instructions; existing caption API names remain compatible. Thumbnail **show** captions still use the existing `default` caption workflow.

OpenAI SDKs can list models and hit health with `base_url` `http://<tailscale-ip>:3333/v1` and any dummy API key (ignored). Standard `/v1/images/generations` and `/v1/images/edits` wait for completion and return PNG `data[].b64_json`. Studio and CLI use `/v1/jobs/images/generations` and `/v1/jobs/images/edits`, which return 202 for polling. Captions is 200, no poll.

## Tests

```bash
pytest
FLUX3_GPU_TESTS=1 pytest -m gpu
```
