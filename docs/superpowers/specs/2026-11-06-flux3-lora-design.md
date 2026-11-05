# flux3 LoRA (Klein family)

Per-request LoRA adapters on the **existing** Klein distilled stack. Not a new architecture. Files stay local. Tags are applied **after** the pup so they are not rewritten.

## Goal

```bash
# drop files
ls loras/my_style.safetensors

flux3 generate "a red bicycle" --lora my_style --lora film:0.6 -o out.png
```

JSON:

```json
{"model":"flux-3-klein","prompt":"a red bicycle","lora":["my_style","film:0.6"]}
```

## Non-goals

- Hugging Face download of LoRAs
- Always-on merged LoRA
- Prompt-tag-only UX (`<lora:…>` in the user prompt is stripped, not a public interface)
- New DiT / TE / VAE stacks
- Live GPU unit tests of a real adapter
- SIGKILL / daemonize changes

## Directory

- Default: `$ROOT/loras` (`ROOT` = `flux3.paths.repo_root()`).
- Override: `FLUX3_LORA_DIR`.
- `start_children` always `mkdir -p` that dir and passes `--lora-model-dir <dir>` to sd-server.
- Allowed files: `<name>.safetensors` or `<name>.ckpt`.
- Gitignore `loras/*.safetensors` and `loras/*.ckpt`; keep `loras/.gitkeep`.

New files can be used without restarting serve once `--lora-model-dir` is set (sd.cpp loads at apply time). First serve after this change must restart so the flag is present.

## Request shape

Zero or more adapters. Each is `{name, strength}`:

- `name`: filename stem, regex `^[A-Za-z0-9._-]+$` (no `/`, no `..`).
- `strength`: float, default `1.0`, inclusive range **0–2**.
- At most **8** adapters.

CLI: repeatable `--lora name` or `--lora name:0.8`.

API generate JSON field `lora`:

- omit / `null` / `""` / `[]` → none
- string `"name"` or `"name:0.8"`
- list of those strings

API edits: form field `lora`, repeatable, or one comma-separated string.

## Engine path

1. Parse `lora` (CLI/API/schemas).
2. Resolve each name to a file in the lora dir; missing → `InvalidRequestError` 400 `unknown lora`.
3. Strip `<lora:…>` substrings from the **user** prompt (case-sensitive tag form `<lora:stem:float>` or `<lora:stem>`).
4. `caption = pup.upsample(clean_prompt, images=…)`.
5. `sd_prompt = caption + "".join(f"<lora:{name}:{strength}>" for …)` (no extra space required; concatenate).
6. `sd.generate(prompt=sd_prompt, …)`.
7. `EngineResult.revised_prompt` is **caption only** (no tags).

`generate` and `edit` share this path (`_run`).

## Supervisor

`sd_cmd` gains `--lora-model-dir`, `str(lora_dir)` after the existing flags. Empty dir is valid.

## `start.sh check`

Print a sixth line `ok lora-dir` or `MISSING lora-dir`. It does **not** change the exit code (the original five items still decide 0 vs 1). Serve `mkdir -p` the dir.

## Errors

| Situation | Status | Message (param `lora`) |
|---|---|---|
| invalid name | 400 | `invalid lora name` |
| unknown file | 400 | `unknown lora` |
| bad strength | 400 | `invalid lora strength` |
| more than 8 | 400 | `at most 8 loras are allowed` |

## Tests

No live GPU, no real adapter apply.

- parse `"film:0.6"` → name film, strength 0.6; `"film"` → 1.0
- path `../x` / `foo/bar` → 400
- missing file in temp dir → 400
- strength `-0.1` and `2.1` → 400
- engine: pup called with stripped prompt; sd `prompt` ends with `<lora:film:0.6>`
- engine: no lora → sd prompt equals caption
- CLI: `--lora` appears in HTTP JSON body as list
- supervisor argv includes `--lora-model-dir`

## README

Document `loras/`, `--lora`, JSON `lora`, and that the LoRA must be a Klein/Comfy-named adapter sd.cpp can apply.
