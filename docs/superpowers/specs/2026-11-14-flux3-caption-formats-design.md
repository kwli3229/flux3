# flux3 named caption formats

`POST /v1/images/captions` can request a named recipe. Generate and edit upsample stay the hub `t2i` / `i2i` prose prompts.

## Goal

Another app sends `format=yaml` and gets a YAML document with subject, cinematography, lighting, and related keys. Omitted or empty `format` is `default` — today’s one-block Klein `i2i` caption.

## Non-goals

- Changing generate/edit pup (`t2i` / `i2i` from `system_prompts.json`)
- Flattening YAML into a DiT prompt
- `GET` list of formats
- Parsing YAML in Flux3 (response `text` is still a string)
- JSON / bbox recipes in this slice (`t2i_bbox` / `i2i_bbox` stay unused)
- `format` on generate JSON or edits (ignored if sent)
- Studio UI picker
- `uv sync`

## Catalog

Git-tracked Markdown files:

```
captions/default.md
captions/yaml.md
```

The stem is the `format` name: `[A-Za-z0-9][A-Za-z0-9_-]*`. No `/`, `..`, or dots in the name. File body is the llama **system** prompt (plain text; `.md` is for editing).

`default.md` is a copy of AtomicChat pup `i2i` (the current captions system). Captions no longer read hub `i2i` for the default path.

Adding a recipe is adding a file. No stack toml change.

## API

`POST /v1/images/captions` multipart, extra field:

- `format`: optional string. Omitted or empty → `default`.
- Unknown name or missing file → 400 `param=format`.

User content is unchanged: images plus

```
Reference images follow in order (the first image, the second image, ...).
User request: {prompt}
Output the caption.
```

Response still `200 {"text":"...","model":"<stack-id>"}`. For `yaml`, `text` is the YAML document with no Markdown fences.

Caption `mask` stays 400. Max 10 images. Not a job.

## `yaml` keys (this order)

```yaml
subject: |
  ...
cinematography: |
  ...
lighting: |
  ...
setting: |
  ...
style: |
  ...
text_in_image: |
  ...
unchanged: |
  ...
```

System prompt rules: YAML only; those keys in order; English prose under each key; ground in visible pixels; extra images as “the first image”, “the second image”; no invented names/brands; `text_in_image` is quoted wording or `none`.

## Generate / edit

`PupClient.upsample` without going through captions still uses hub `t2i` / `i2i`. A `format` field on those routes is ignored.

## Tests

- Default captions still call pup with the default system (file `captions/default.md`).
- `format=yaml` uses `captions/yaml.md` as system.
- `format=nope` → 400 `param=format`.
- Generate/edit upsample still hub `t2i`/`i2i`.
- `yaml.md` contains the seven keys.
