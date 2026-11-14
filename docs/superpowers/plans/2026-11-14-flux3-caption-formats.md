# Caption Formats Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `POST /v1/images/captions` takes optional `format` (`default` if omitted). Named recipes live in git `captions/<name>.md` as llama system prompts. Generate/edit upsample stay hub `t2i`/`i2i`.

**Architecture:** `load_caption_format(name)` reads `captions/{name}.md`. Captions pass that string into `PupClient.upsample(..., system=)`. Unknown name → 400 `param=format`. FakeEngine records `format`.

**Tech Stack:** FastAPI form, existing llama-server pup, pytest, FakeEngine.

**Spec:** `docs/superpowers/specs/2026-11-14-flux3-caption-formats-design.md`

Do not `uv sync`. Do not stop GPU serve unless asked. Do not change generate/edit pup. Do not add a studio picker. Do not commit leftover `.gitignore` / `.hf-cache`. Implement in a git worktree off main.

---

## File structure

- Create: `captions/default.md` — copy of AtomicChat pup `i2i`
- Create: `captions/yaml.md` — YAML recipe system prompt
- Create: `src/flux3/captions.py` — `load_caption_format`
- Modify: `src/flux3/pup_client.py` — `upsample(..., system=None)`
- Modify: `src/flux3/engine.py` — `caption(..., format="default")`
- Modify: `src/flux3/api.py` — read form `format`
- Modify: `tests/fake_engine.py` — record `format`
- Modify: `tests/test_api.py`, `tests/test_pup_client.py`, `tests/test_engine.py`, `tests/test_captions.py` (new)
- Modify: `README.md`

---

### Task 1: Catalog files + loader

**Files:**
- Create: `captions/default.md`
- Create: `captions/yaml.md`
- Create: `src/flux3/captions.py`
- Create: `tests/test_captions.py`

- [ ] **Step 1: Write `captions/default.md`**

Exact AtomicChat `i2i` body (no YAML front matter). Source: hub `system_prompts.json` key `i2i` from `AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF`. Trailing newline OK.

```
You are the prompt upsampler of an image-editing model. You see the reference image(s), attached in order (the first image, the second image, ...), and the user's short request. Expand it into ONE detailed, self-contained instruction: the caption the editing model receives together with the same images. Output only the instruction as one continuous English prose block, with no greetings, explanations, Markdown, JSON, coordinates, ids or angle-bracket tokens. Read a vague or conversational request as the most plausible edit of the supplied images.

Pick the voice by task shape. When one reference stays and gets bounded changes, write an imperative editing instruction on it ("Remove the ...", "Change the ... to ...", "Zoom in on ..."); a whole-image transformation opens with its scope ("Convert the entire image into ...", "Apply a ... filter over the entire scene", "Horizontally flip the entire image so that ...", "Shift the camera viewpoint to ...", then where the major elements should now be). When the references are drawn into a newly composed frame (combining subjects, a new scene, a garment, object or style donor), write a generation request ("Create a photograph of ...", "Create an anime-style illustration of ...", "Generate a new image featuring ...") that says what to take from each image, by ordinal, and what is newly generated.

Keep every explicit edit, constraint, count, position, style cue and piece of wording, and decide what is left open as one concrete plan. Ground everything in what is actually visible: identify each referent unambiguously by its real appearance, never mention content that is not there, and use every image the user attached. State every end state concretely (which color, how large, which pose, which material) and give new content enough appearance to be generated. Cover the knock-on effects of the change (shadows, reflections, occlusion, perspective, scale, lighting) and say what fills a removed region. A zoom-in names what stays in frame and which neighbors are cropped out; an outpainting continues the scene in the same medium. Describe the change, not the whole scene, and close an editing instruction with one compact clause naming what stays unchanged; transferred people keep their identity, face and accessories unless asked otherwise. Transcribe on-image text verbatim in its original language inside double quotes, with line breaks as \n, and match the original font, size and color when replacing it. Name recognizable public figures, brands and landmarks you can see. Directions are frame-relative; use no evaluative or quality words. Typical length is 50 to 150 words.

Output only the instruction.
```

- [ ] **Step 2: Write `captions/yaml.md`**

```
You write YAML captions of the attached image(s). Output a YAML document only: no Markdown fences, no commentary before or after.

Use exactly these keys, in this order, each as a literal block scalar:

subject: |
cinematography: |
lighting: |
setting: |
style: |
text_in_image: |
unchanged: |

Rules:
- English prose under each key. No lists of alternatives.
- Ground every line in what is visible in the attached image(s).
- Refer to extra images as the first image, the second image, and so on.
- Do not invent names, brands, or people who are not visible.
- subject: who/what is in focus: identity, body, clothing, pose, expression, counts.
- cinematography: camera, lens feel, framing, angle, distance, depth of field, motion.
- lighting: source, direction, quality, color temperature, shadows, highlights.
- setting: place, time of day, weather, background, spatial layout (frame-left/right).
- style: medium (photograph / illustration / …) and visual treatment.
- text_in_image: quoted on-image wording, or none.
- unchanged: what should stay if this caption is used as an edit instruction.
```

- [ ] **Step 3: Write failing loader tests**

`tests/test_captions.py`:

```python
import pytest

from flux3.captions import load_caption_format
from flux3.errors import InvalidRequestError


def test_default_is_atomicchat_i2i():
    text = load_caption_format("default")
    assert "Output only the instruction" in text
    assert "image-editing model" in text


def test_yaml_has_seven_keys():
    text = load_caption_format("yaml")
    for key in (
        "subject:",
        "cinematography:",
        "lighting:",
        "setting:",
        "style:",
        "text_in_image:",
        "unchanged:",
    ):
        assert key in text


def test_empty_name_is_default():
    assert load_caption_format("") == load_caption_format("default")
    assert load_caption_format(None) == load_caption_format("default")


def test_unknown_format_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        load_caption_format("nope")
    assert exc.value.param == "format"


def test_path_trick_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        load_caption_format("../yaml")
    assert exc.value.param == "format"
```

- [ ] **Step 4: Run tests to verify they fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_captions.py -v
```

Expected: FAIL (`flux3.captions` missing).

- [ ] **Step 5: Implement loader**

`src/flux3/captions.py`:

```python
from __future__ import annotations

import re
from pathlib import Path

from flux3.errors import InvalidRequestError

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def captions_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "captions"


def load_caption_format(name: str | None) -> str:
    if name is None or not str(name).strip():
        name = "default"
    else:
        name = str(name).strip()
    if not _NAME.match(name):
        raise InvalidRequestError("unknown caption format", param="format")
    path = captions_dir() / f"{name}.md"
    if not path.is_file():
        raise InvalidRequestError("unknown caption format", param="format")
    text = path.read_text().strip()
    if not text:
        raise InvalidRequestError("unknown caption format", param="format")
    return text
```

`parents[2]`: `src/flux3/captions.py` → repo root. Confirm with a print if the worktree layout differs (`parents[1]` would be `src`).

- [ ] **Step 6: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_captions.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add captions/default.md captions/yaml.md src/flux3/captions.py tests/test_captions.py
git commit -m "feat: git catalog for caption formats"
```

---

### Task 2: PupClient system override + engine.caption format

**Files:**
- Modify: `src/flux3/pup_client.py`
- Modify: `src/flux3/engine.py`
- Modify: `tests/test_pup_client.py`
- Modify: `tests/test_engine.py`

- [ ] **Step 1: Failing pup test**

In `tests/test_pup_client.py` add:

```python
def test_upsample_system_override_on_i2i():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
 mar        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "yaml out"}}]},
        )

    img = Image.new("RGB", (8, 8), (1, 2, 3))
    text = _client(handler).upsample("make it night", images=[img], system="YAML SYSTEM")
    assert text == "yaml out"
    assert captured["body"]["messages"][0]["content"] == "YAML SYSTEM"
```

Keep `test_i2i_attaches_images_and_scaffold` asserting hub `I2I SYSTEM` when `system` is omitted.

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_pup_client.py::test_upsample_system_override_on_i2i -v
```

Expected: FAIL (`system` unexpected kwarg).

- [ ] **Step 3: Implement override**

In `PupClient.upsample`, add `system: str | None = None`. When `images` is set, `sys_text = system if system is not None else self._prompts["i2i"]`. When no images, still `self._prompts["t2i"]` (captions always pass images; generate upsample omits `system`).

```python
    def upsample(
        self,
        prompt: str,
        images: list[Image.Image] | None = None,
        *,
        system: str | None = None,
    ) -> str:
        if images:
            ...
            sys_text = self._prompts["i2i"] if system is None else system
        else:
            content = prompt
            sys_text = self._prompts["t2i"]
        ...
                        {"role": "system", "content": sys_text},
```

- [ ] **Step 4: Engine caption format**

`Engine` Protocol and `GGUFEngine.caption`:

```python
    def caption(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        format: str = "default",
    ) -> str:
```

Inside the lock, `system = load_caption_format(format)` then `return pup.upsample(prompt, images=images, system=system)`.

Existing `test_caption_upsamples_images_and_skips_sd` must still pass: upsample called with images; add `assert engine._pup.upsample.call_args.kwargs.get("system")` equals `load_caption_format("default")` **or** only assert call still happens with images (kwargs `system=` present). Update that test:

```python
    engine._pup.upsample.assert_called_once()
    args, kwargs = engine._pup.upsample.call_args
    assert args[0] == "what is this"
    assert kwargs["images"] == images
    assert "subject:" not in kwargs["system"]
    assert "Output only the instruction" in kwargs["system"]
```

Add:

```python
def test_caption_yaml_format_overrides_system():
    engine = _ready_engine()
    img = _png_image()
    engine._pup.upsample.return_value = "subject: |\n  a cube"
    text = engine.caption("what is this", [img], format="yaml")
    assert text.startswith("subject:")
    system = engine._pup.upsample.call_args.kwargs["system"]
    assert "cinematography:" in system
```

`_ready_engine` — use the same helper as other caption tests in `test_engine.py`.

- [ ] **Step 5: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_pup_client.py tests/test_engine.py -v
```

Expected: PASS. Generate tests still `upsample("a fox", images=None)` with no `system`.

- [ ] **Step 6: Commit**

```bash
git add src/flux3/pup_client.py src/flux3/engine.py tests/test_pup_client.py tests/test_engine.py
git commit -m "feat: caption format selects pup system prompt"
```

---

### Task 3: HTTP `format` on captions

**Files:**
- Modify: `src/flux3/api.py`
- Modify: `tests/fake_engine.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Failing HTTP tests**

`FakeEngine.caption` — add `format: str = "default"` and record it:

```python
    def caption(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        format: str = "default",
    ) -> str:
        self.caption_calls.append(
            {"prompt": prompt, "n_images": len(images), "format": format}
        )
        return f"caption: {prompt}" if prompt else "caption: describe"
```

Update existing caption tests that compare `caption_calls` exactly. They currently expect `{"prompt": ..., "n_images": ...}`. Add `"format": "default"` to those dicts in `test_caption_one_image_no_prompt` and `test_caption_prompt_and_two_images`.

New tests:

```python
def test_caption_format_yaml_is_passed_through():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        data={"prompt": "x", "format": "yaml"},
        files=[("image", ("a.png", tiny_png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.caption_calls[0]["format"] == "yaml"


def test_caption_omitted_format_is_default():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", tiny_png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.caption_ marcalls[0]["format"] == "default"


def test_caption_unknown_format_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/captions",
        data={"format": "nope"},
        files=[("image", ("a.png", tiny_png_bytes(), "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "format"
```

Import `tiny_png_bytes` from `tests.fake_engine` if the file already uses `_png_bytes` — match the existing helper name in `test_api.py`.

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_caption_format_yaml_is_passed_through tests/test_api.py::test_caption_omitted_format_is_default tests/test_api.py::test_caption_unknown_format_is_400 -v
```

Expected: FAIL (format not passed / calls missing key).

- [ ] **Step 3: Wire API**

In `captions`, after reading `prompt`:

```python
        raw_format = form.get("format")
        if raw_format is None or (isinstance(raw_format, str) and not raw_format.strip()):
            fmt = "default"
        elif not isinstance(raw_format, str):
            raise InvalidRequestError("format must be a string", param="format")
        else:
            fmt = raw_format.strip()
        load_caption_format(fmt)  # 400 if unknown
        text = await asyncio.to_thread(engine.caption, prompt, images, format=fmt)
```

Import `load_caption_format` from `flux3.captions`.

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_captions.py tests/test_engine.py tests/test_pup_client.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/api.py tests/fake_engine.py tests/test_api.py
git commit -m "feat: captions format form field"
```

---

### Task 4: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1:** In the captions curl block, add:

```
# structured YAML (subject / cinematography / lighting / ...)
curl -s http://$TS:3333/v1/images/captions \
  -F 'image=@fox.png' \
  -F 'format=yaml' | jq -r .text
```

One sentence: omitted `format` is `default` (Klein i2i prose). Recipes live in `captions/*.md`.

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: caption format=yaml"
```

---

## Coverage

| Spec | Task |
|---|---|
| `captions/default.md` = i2i | 1 |
| `captions/yaml.md` seven keys | 1 |
| omitted format → default | 1, 3 |
| unknown / path trick 400 | 1, 3 |
| captions use catalog system | 2, 3 |
| generate/edit hub t2i/i2i | 2 (existing tests) |
| no YAML parse in Flux3 | (text passthrough) |
