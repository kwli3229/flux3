# flux3

CLI and OpenAI-compatible HTTP API for **FLUX 3 Image Klein** via llama.cpp (prompt upsampler) and stable-diffusion.cpp (image GGUF). Binds Tailscale IPv4 only.

## Requirements

- Python 3.11+
- NVIDIA GPU, 24 GB+ VRAM, CUDA toolkit 13.4 at `/opt/cuda`
- cmake, git, C++ compiler
- [Tailscale](https://tailscale.com/) up
- `scripts/build-engines.sh` once (writes `bin/llama-server` and `bin/sd-server`)

AtomicChat GGUFs are ungated. `HF_TOKEN` is only needed if you rely on a local gated Klein `ae.safetensors` and it is missing (fallback downloads AtomicChat `vae/ae.safetensors`).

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

Browser studio on the same port: `http://<tailscale-ip>:3333/` (header stack select; Edit tab default; generate/edit; live queue and recent results; JPEG preview with a PNG link). The form follows the loaded stack (`GET /v1/models` `form`: steps, size, edit-image cap, negative, strength). Restart serve after pulling so static files reload.

Studio remembers each stack's prompt, steps, size, seed, LoRA, tab, and negative/strength in this browser (`localStorage`). Dropped edit images stay per stack in this tab only. Show pins a file into Refs/Caption across stacks; Edit Run still sends the drop well.
Edit: Mask on the first drop-well thumb opens a popup (brush / invert / colors / erase / clear). Painted pixels inpaint image 1. Empty canvas omits mask.

zsh completion:

```zsh
eval "$(./start.sh completion zsh)"
```

`GET /health` is 503 until both children have loaded. Switching stacks recycles llama-server and sd-server inside the same process; health is 503 while swapping; queued jobs run on the new stack. CLI `generate` / `edit` need this server; they do not load models in-process. `./start.sh start` sets `HF_HOME` (default `.hf-cache`), `HF_HUB_DISABLE_XET=1`, and unsets `HF_ENDPOINT` / `HF_HUB_OFFLINE`.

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
| `FLUX3_STACK` | `flux-3-klein` | Stack id (`stacks/<id>.toml`); stacks have `family` (`klein`, `sdxl`, `h3`, `h3v`, or `comfy`); `flux3 serve --stack` overrides |
| `FLUX3_COMFY_ROOT` | `vendor/comfyui` | Headless ComfyUI clone (`scripts/setup-comfy.sh`) |

Drop adapters in `models/loras/` (or `FLUX3_LORA_DIR`). Restart serve once after this feature so sd-server has `--lora-model-dir`; new files after that load without another restart.

CyberRealistic XL v10.0 FP16 + DMD2 LoRA (`tianweiy/DMD2`, CC-BY-NC-4.0) is the shipped `sdxl` stack. Generate is txt2img; edit is img2img with one image and optional `strength` (default 0.3); captions still use llama-server. Prompt upsample (pup) is skipped on generate/edit. The DMD2 file is copied into `models/loras/` (same dir as request LoRAs). Default negative is `sdxl_cyberrealistic_simpleneg` (Cyberdelia [CyberRealistic Negative SDXL](https://civitai.com/models/1531979), copied into `models/embeddings/` as that token). CLI `--size` default stays `1024x1024`; the server applies the loaded stack's step/size/edit limits. One live stack at a time.

`janku-v5-illustrious` is janxd Janku v5.0 (Illustrious / NoobAI / RouWei, FAIPL-1.0-SD, NSFW). The [John6666 Diffusers repo](https://huggingface.co/John6666/janku-v5-nsfw-trained-noobai-rou-wei-illustrious-xl-v50-sdxl) is split; sd-server needs one `--model` file, so the stack downloads `Bairyk/JANKUV5NSFWTrainedNoobai_v50.safetensors` (Civitai v5.0 SHA256 `217daae8…`). Euler a, CFG 3, clip skip 2, 20–40 steps (default 30). No DMD2. Default negative is `lazyneg`; generate/edit prepend `lazypos` unless the prompt already has it (janxd [Lazy Embeddings](https://civitai.com/models/1302719), copied into `models/embeddings/`).

MiniMax-H3-Image (`minimax-h3-image-ad-q4`, family `h3`) uses AtomicChat `AD-Q4_K` DiT, Unsloth Qwen3-VL-32B Q4 TE, and Comfy-Org FP16 image VAE. Needs `sd-server` built from sd.cpp `32d516c` (MiniMax-H3-Image). Generate/edit skip pup; steps are locked to 6; `--offload-to-cpu --max-vram 12`. On 24 GB the 18 GB TE offloads; expect ~1–2 minutes at 1024×1024. MiniMax-H3-Image Community License excludes EU, UK, Korea, and the USA.

`minimax-h3-image-pdmd-2` is the same weights plus the [pDMD 2-NFE LoRA](https://huggingface.co/akhaliq/minimax-h3-image-pdmd-2step) (`minimax_h3_pdmd_2nfe_comfyui.safetensors`, strength 1.0, Apache-2.0). Steps 2–4 (default 2). No `--sigmas minimax-h3-image` so euler is not locked to the 6-step PDD grid. Switch in the header to A/B against the 6-step stack.

HyperFlow H3 Flash (`hyperflow-h3-flash-fl2va`, family `h3v`) is 4-step T2VA with two-pass **learned 3D latent upscaler** (LBH-123-AI, fp16, all CUDA) 640×352 → 1312×736 (~2× of half-736, ×32), default 192 frames (8.0 s at 24 fps). Image generate/edit return 400 while this stack is loaded. Captions still use llama-server pup. MiniMax-H3 Community License excludes EU, UK, Korea, and the USA. First load downloads the Flash FL2VA GGUF, Comfy-Org video/audio VAEs, and the latent upscaler.

`10eros-max-turbo-beta7` (family `comfy`) runs [LokkenJP TenEros Max learned HQ](https://huggingface.co/LokkenJP/TenEros_Max_optimized_learned) (`beta7_fix1_activation_learned_HQ`, ~18.7 GB INT8) through **headless ComfyUI**, not sd-server. Same `POST /v1/videos/generations` as HyperFlow. Image generate/edit/captions return 400. Default size is the final canvas 1920×1088 (near 1080p); stage 1 is half of that rounded to ×32 (960×544). `size` is the final WxH; both stages snap to the nearest multiple of 32. 56 frames, 8 steps. Optional multipart `first_frame` and `last_frame` pin start/end on the Semantic Bridge node (omit both = T2V). `mode=reference` with 1–9 `ref_image` stills swaps cond to `MiniMaxH3ReferenceToVideo` (`<Picture i>`, no video refs yet). `[comfy] ref_image_size` is `match` (shrink to canvas area) or `max` (keep up to a 2048 short edge; 10eros default). Stage-2 spatial tiles are stack settings under `[comfy]`: `tile_cols` × `tile_rows` (default 2×1), `tile_overlap` and `tile_fade` in pixels (multiples of 32), `masked_area_noise` on the seam. `1×1` turns tiling off. Downloads [Semantic Bridge](https://huggingface.co/speach1sdef178/MiniMax-H3-Semantic-Bridge) (~11 MB text-cond adapter) into `models/semantic_bridge/` and the same LBH 3D latent upscaler as HyperFlow. `scripts/setup-comfy.sh` also clones MMH3 Ultimate Upscale and extracts the Semantic Bridge custom nodes. One live GPU stack: Comfy **or** llama+sd-server. MiniMax-H3 Community License. Workflow JSON is `stacks/10eros-max-turbo-beta7.json` (Civitai Semantic Bridge + Ultimate Upscale graph inlined for the Comfy API).

## CLI

```bash
flux3 serve --stack flux-3-klein
flux3 stacks
flux3 stack flux-3-klein
flux3 stack cyberrealistic-xl-v10-dmd2
flux3 stack janku-v5-illustrious
flux3 stack minimax-h3-image-ad-q4
flux3 stack minimax-h3-image-pdmd-2
flux3 stack hyperflow-h3-flash-fl2va
flux3 stack 10eros-max-turbo-beta7
flux3 generate "a red bicycle against a white wall" -o bike.png
flux3 generate "a red bicycle" --lora my_style --lora film:0.6 -o out.png
flux3 edit "put a red bandana on the dog" --image dog.png -o out.png
```

`--lora name` or `--lora name[:strength]` is repeatable (strength 0–2, default 1.0). If `flux3 serve` is healthy, the CLI uses it.

## API

POST generate/edit return **202** with a job id. Poll `GET /v1/jobs/{id}` until `status` is `succeeded`; `result.data[0].b64_json` is JPEG (`output_format: jpeg`). `GET /v1/jobs/{id}/jpeg` is the same JPEG as a file; `GET /v1/jobs/{id}/png` is the lossless master. `DELETE /v1/jobs/{id}` cancels a job that is still queued. Eight waiting jobs max; the next POST is 429 with `Retry-After: 30`. `GET /v1/models` lists stacks with `family` (`klein`, `sdxl`, `h3`, or `h3v`), `loaded`, and `form`.

```bash
TS=$(tailscale ip -4 | head -1)

curl http://$TS:3333/health
curl http://$TS:3333/v1/models
curl -X POST http://$TS:3333/v1/stacks/load \
  -H 'content-type: application/json' \
  -d '{"id":"flux-3-klein"}'

JOB=$(curl -s -D - http://$TS:3333/v1/images/generations \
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

JOB=$(curl -s -D - http://$TS:3333/v1/images/generations \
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

JOB=$(curl -s -D - http://$TS:3333/v1/images/edits \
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

# structured YAML (subject / cinematography / lighting / ...)
curl -s http://$TS:3333/v1/images/captions \
  -F 'image=@fox.png' \
  -F 'format=yaml' | jq -r .text
```

Prompt is optional. Up to 10 images (`image` or `image[]`). Waits on the same GPU lock as generate/edit. Omitted `format` is `default` (Klein i2i prose). Recipes live in `captions/*.md`.

OpenAI SDKs can list models and hit health with `base_url` `http://<tailscale-ip>:3333/v1` and any dummy API key (ignored). Generate/edit POSTs return 202 and need a job poller; `images.generate` does not return the PNG directly. Captions is 200, no poll.

## Tests

```bash
pytest
FLUX3_GPU_TESTS=1 pytest -m gpu
```
