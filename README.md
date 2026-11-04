# flux3

CLI and OpenAI-compatible HTTP API for **FLUX 3 Image Klein** running locally through Hugging Face Diffusers.

## Requirements

- Python 3.11+
- NVIDIA GPU, 24 GB+ VRAM
- [Tailscale](https://tailscale.com/) up on this machine
- Hugging Face account: accept the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein) and set `HF_TOKEN`

## Install

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cu128
```

## Serve (Tailscale only, port 3333, no auth)

```bash
export HF_TOKEN=hf_...
flux3 serve
```

Binds the first address from `tailscale ip -4`. Peers on your tailnet can call the API. Nothing listens on `0.0.0.0`.

## CLI

```bash
flux3 generate "a red bicycle against a white wall" -o bike.png
flux3 edit "put a red bandana on the dog" --image dog.png -o out.png
```

If `flux3 serve` is healthy, the CLI uses it. If nothing is listening, it loads the model in-process (slow).

## API

```bash
TS=$(tailscale ip -4 | head -1)

curl http://$TS:3333/health

curl http://$TS:3333/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux-3-klein","prompt":"a red fox in snow","size":"1024x1024"}' \
  | jq -r '.data[0].b64_json' | base64 -d > fox.png

curl http://$TS:3333/v1/images/edits \
  -F 'prompt=make it night' \
  -F 'image=@fox.png' \
  | jq -r '.data[0].b64_json' | base64 -d > night.png
```

OpenAI SDKs work if `base_url` is `http://<tailscale-ip>:3333/v1` and any API key string is sent (it is ignored).

## Config

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | unset | Hugging Face token for gated weights |
| `FLUX3_PORT` | `3333` | serve / CLI health port |
| `FLUX3_BASE_URL` | `http://<tailscale-ip>:3333` | CLI override |
| `FLUX3_DEVICE` | `cuda` | must be CUDA |

## Tests

```bash
pytest
FLUX3_GPU_TESTS=1 pytest -m gpu
```
