# flux3 SDXL family (CyberRealistic XL v10 + DMD2)

A second live stack family on the same llama-server + sd-server process. Named stacks stay (`2026-11-09-flux3-named-stacks-design.md`). This spec adds `family` on each stack, keeps the live `Stack` on the engine, and ships CyberRealistic XL v10.0 FP16 with the DMD2 LoRA.

Klein behavior is unchanged except request limits and `SdClient` sampling now come from the loaded stack instead of `constants.py` / hardcoded euler.

## Goal

```bash
flux3 serve --stack flux-3-klein
flux3 stack cyberrealistic-xl-v10-dmd2
curl -s $TS:3333/v1/models          # both ids; loaded one has loaded: true
# generate / edit / captions on the SDXL stack
```

Switch still recycles children under the GPU lock. Health is 503 while swapping. Tailscale bind stays. One live family at a time.

## Non-goals

- Studio stack picker
- CLI / studio size-button defaults following the loaded stack (CLI `--size` stays `1024x1024`)
- Two DiTs (or UNet + DiT) in VRAM
- Hot-swap without stopping GPU children
- Hires.fix, ADetailer, inpainting mask
- Changing JobStore, JPEG, or studio columns
- `uv sync`
- A third family (SD3.5, Z-Image, …)

## Catalog

Still `stacks/*.toml` at repo root, stdlib `tomllib`, `list_stacks` / `load_stack` as today.

Required top-level `family = "klein" | "sdxl"`. Mixing family keys is a parse `InvalidRequestError`. Unknown `family` is a parse error.

`GGUFEngine` keeps `self._stack: Stack` after `load` / `switch`, plus `stack_id`. Generate, edit, caption, request limits, child argv, and `SdClient` sampling all read that object. FakeEngine holds a `Stack` too.

`GET /v1/models` still re-reads the tomls. Each item gains `"family"`; `loaded` is still `stack.id == engine.stack_id`.

Klein VAE cache shortcut (`HF_KLEIN_ID` / `ae.safetensors`) runs only when `family = "klein"`.

## Klein file

`stacks/flux-3-klein.toml` gains `family = "klein"`. Existing `[weights]` trio (pup/TE/DiT/VAE), `[llama]`, `[sd]`, `[limits]`, `[pup]` stay. No `[always_loras]`, no checkpoint key.

## SDXL file

`stacks/cyberrealistic-xl-v10-dmd2.toml`:

```toml
id = "cyberrealistic-xl-v10-dmd2"
family = "sdxl"

[weights]
checkpoint_repo = "cyberdelia/CyberRealisticXL"
checkpoint_file = "CyberRealisticXLPlay_V10.0_FP16.safetensors"
pup_repo = "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
pup_file = "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
mmproj_file = "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
prompts_file = "system_prompts.json"

[llama]
ngl = 99
ctx = 8192

[sd]
cfg_scale = 1.5
sampling_method = "lcm"
clip_skip = 2
negative_prompt = "worst quality, low quality, blurry, deformed, extra fingers, watermark, logo"

[limits]
min_steps = 8
max_steps = 12
default_steps = 8
default_size = "1024x1024"
max_edit_images = 1

[pup]
max_tokens = 3584
presence_penalty = 1.5
i2i_scaffold = """Reference images follow in order (the first image, the second image, ...).
User request: {instruction}
Output the caption."""

[[always_loras]]
repo = "tianweiy/DMD2"
file = "dmd2_sdxl_4step_lora_fp16.safetensors"
strength = 0.7
```

Checkpoint SHA-256 `fd5e870b5bbce4bddeb64f4bb8e49c57f84ab793c0262a503f0123be435e667d` (Civitai v10.0 FP16). DMD2 LoRA is CC-BY-NC-4.0.

No `dit_*` / `te_*` / `vae_*`. VAE is baked into the checkpoint. Caption VL reuses the Klein pup GGUF so `/v1/images/captions` still has llama-server.

## Children

Klein: llama-server as today; sd-server `--diffusion-model` / `--llm` / `--vae` plus `--cfg-scale` / `--sampling-method` from `stack.sd`.

SDXL: llama-server still starts (caption only) from `[llama]` + pup weights. sd-server:

```
--model <checkpoint>
--force-sdxl-vae-conv-scale
--cfg-scale <stack.sd.cfg_scale>
--sampling-method <stack.sd.sampling_method>
--lora-model-dir <loras/>
```

No `--diffusion-model`, `--llm`, or `--vae`.

`download_weights` for SDXL fetches the checkpoint, pup files, and each `always_loras` file into `loras/` (same dir Klein already uses).

## Runtime

GPU lock order unchanged. Inner 503 still means missing/dead pup, sd, or children (SDXL still runs llama).

**Klein.** Pup upsamples, then `POST /sdcpp/v1/img_gen`. Edit sends `ref_images`. Request LoRAs stay prompt tags (`<lora:name:strength>`). `SdClient` `sample_params` come from `stack.sd` (`euler`, `txt_cfg` 1.0) instead of hardcoded values.

**SDXL generate.** Skip pup. User prompt is `img_gen.prompt`. `revised_prompt` is that prompt. No `ref_images`.

**SDXL edit.** Skip pup. First image is `init_image` (PNG b64). `strength` default 0.75 (0–1). Extra images are 400 (`max_edit_images = 1`). Not Klein `ref_images`.

**Caption.** `PupClient.upsample` on llama-server for both families. `POST /v1/images/captions` unchanged.

**SDXL `img_gen` body** (pinned sd.cpp `58bb3c1b` `examples/server/api.md`):

- `prompt`, `negative_prompt` (request or toml default)
- `clip_skip` from `stack.sd`
- `width` / `height` / `seed` / `output_format=png`
- `sample_params.sample_method` = `lcm`
- `sample_params.sample_steps` = request steps
- `sample_params.guidance.txt_cfg` = `stack.sd.cfg_scale`
- `lora`: `[{path: <filename>, multiplier: <strength>}, …]` — `[always_loras]` first, then request LoRAs. sd-server does not parse `<lora:>` tags.
- edit: `init_image`, `strength`

## HTTP / CLI

`parse_image_request` uses `engine.stack.limits` (steps, default size, max edit images). `model` must equal `engine.stack_id`.

New optional fields, **SDXL only**:

- `negative_prompt` string; omit → toml default
- `strength` float 0–1, edit only; omit → 0.75

`negative_prompt` or `strength` on Klein → 400. `strength` on generate → 400. SDXL edit with 0 images → 400.

Unknown stack load: 404 `stack not found`. Broken target toml: 400 parse error. Failed switch: process stays up, health 503, `POST /v1/stacks/load` recovers.

CLI: `flux3 stack cyberrealistic-xl-v10-dmd2`. `flux3 generate` / `edit` POST to the server; the server applies stack limits. CLI default `--size` stays `1024x1024`.

## Tests

FakeEngine + tmp tomls, **no GPU**.

- Parse Klein (with `family`) and the shipped SDXL toml; mix-keys parse error
- Generate on SDXL does not call pup; `revised_prompt` is the user prompt
- SDXL edit sends `init_image` + `strength`, not `ref_images`
- Caption still calls pup on SDXL
- `SdClient` body has structured DMD2 LoRA + LCM / CFG from stack
- Klein generate still upsamples and uses `ref_images`; prompt-tag LoRAs unchanged
- Request step limits follow the loaded stack (Klein 4–16, SDXL 8–12)
- `negative_prompt` / `strength` on Klein is 400

## Files

- `stacks/flux-3-klein.toml` (`family = "klein"`)
- `stacks/cyberrealistic-xl-v10-dmd2.toml`
- `src/flux3/stack.py`, `weights.py`, `supervisor.py`, `engine.py`, `sd_client.py`, `schemas.py`, `api.py`, `cli.py`
- tests for the above
- `README.md`

`constants.py` keeps port, JPEG, job pins, llama/sd git pins, `MODEL_ID` default `flux-3-klein`, `HF_KLEIN_ID` / `VAE_NAME` for the Klein VAE shortcut. Step/size/edit caps are no longer the generate/edit source of truth.
