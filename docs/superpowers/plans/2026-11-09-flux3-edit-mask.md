# Edit Mask Popup Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** First drop-well thumb opens a Mask popup; painted pixels inpaint image 1 via `POST /v1/images/edits` `mask` + `inpainting_mask_invert`.

**Architecture:** Studio canvas (this tab, per stack, tied to `drops[0]`) flattens to a white/black PNG. API accepts one mask file on edits only. `Engine.edit` / `JobStore` pass `mask` and invert. `SdClient` sends sd.cpp `init_image` of image 1 + `mask` + invert whenever a mask is set (all families). Empty canvas omits `mask` (today’s full edit). CLI `--mask` is out of this slice.

**Tech Stack:** FastAPI form, PIL, vanilla `app.js` canvas 2d, pytest, FakeEngine. No new JS libraries.

**Spec:** `docs/superpowers/specs/2026-11-09-flux3-edit-mask-design.md`

Do not `uv sync`. Do not stop the live GPU serve unless the user asks. Do not change JPEG, studio columns, caption HTTP cap, or CLI. Do not commit leftover `.gitignore` / `.hf-cache`. Implement in a git worktree off main.

---

## File structure

- Modify: `src/flux3/sd_client.py` — `mask` / `inpainting_mask_invert` / `init_image` when mask set
- Modify: `src/flux3/engine.py` — `Engine.edit` + `_run` pass mask
- Modify: `src/flux3/jobs.py` — `Job.mask`, `inpainting_mask_invert`
- Modify: `src/flux3/api.py` — edits accept mask; generate 400
- Modify: `src/flux3/schemas.py` — `_as_bool` for invert (optional; can parse in api.py)
- Modify: `src/flux3/static/index.html` — `#mask-dialog` popup
- Modify: `src/flux3/static/style.css` — dialog + thumb Mask button
- Modify: `src/flux3/static/app.js` — painter, badge, submit
- Modify: `tests/fake_engine.py`, `tests/test_api.py`, `tests/test_sd_client.py`, `tests/test_engine.py`
- Modify: `README.md` — one sentence on Mask popup

---

### Task 1: API accepts edit mask

**Files:**
- Modify: `src/flux3/api.py`
- Modify: `src/flux3/jobs.py`
- Modify: `src/flux3/engine.py` (Protocol + `GGUFEngine.edit` / `_run` kwargs only; SdClient in Task 2)
- Modify: `tests/fake_engine.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

Replace `test_edit_rejects_mask` in `tests/test_api.py` with:

```python
def test_edit_accepts_mask_and_invert():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x", "inpainting_mask_invert": "true"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 202
    _wait_job(client, response.json()["id"])
    call = engine.edit_calls[0]
    assert call["mask"] is not None
    assert call["inpainting_mask_invert"] is True


def test_edit_mask_without_image_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=[("mask", ("m.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_edit_rejects_two_masks():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m1.png", _png_bytes(), "image/png")),
            ("mask", ("m2.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_generate_rejects_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x", "mask": "nope"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"
```

Keep `test_caption_rejects_mask` as-is.

In `tests/fake_engine.py` `edit`, add kwargs `mask: Image.Image | None = None`, `inpainting_mask_invert: bool = False` and record them on `edit_calls`.

- [ ] **Step 2: Run tests to verify they fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_edit_accepts_mask_and_invert tests/test_api.py::test_edit_mask_without_image_is_400 tests/test_api.py::test_edit_rejects_two_masks tests/test_api.py::test_generate_rejects_mask tests/test_api.py::test_caption_rejects_mask -v
```

Expected: FAIL (`test_edit_rejects_mask` gone / mask still 400 on edits).

- [ ] **Step 3: Implement API + job + engine kwargs**

In `src/flux3/api.py` `generations`, before `parse_image_request`:

```python
        if payload.get("mask") is not None:
            raise InvalidRequestError("mask is not supported", param="mask")
```

In `edits`, **delete** the hard 400. After reading `files`, parse mask:

```python
        mask_items = [item for item in form.getlist("mask") if hasattr(item, "read")]
        mask_image = None
        if mask_items:
            if not files:
                raise InvalidRequestError("mask requires an image", param="mask")
            if len(mask_items) != 1:
                raise InvalidRequestError("at most one mask is allowed", param="mask")
            raw = await mask_items[0].read()
            try:
                mask_image = Image.open(BytesIO(raw)).convert("RGB")
            except (OSError, Image.UnidentifiedImageError) as exc:
                raise InvalidRequestError(
                    "mask must be a readable image file",
                    param="mask",
                ) from exc
        invert = False
        if form.get("inpainting_mask_invert") is not None:
            invert = _as_bool(form.get("inpainting_mask_invert"), param="inpainting_mask_invert")
```

Add `_as_bool` next to `_as_float` in `src/flux3/schemas.py` (or locally in `api.py`):

```python
def _as_bool(value: object, *, param: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        raise InvalidRequestError(f"{param} must be a boolean", param=param)
    if not isinstance(value, str):
        raise InvalidRequestError(f"{param} must be a boolean", param=param)
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise InvalidRequestError(f"{param} must be a boolean", param=param)
```

Pass `mask=mask_image`, `inpainting_mask_invert=invert` into `store.enqueue`.

`Job` + `enqueue` + `_execute` → `engine.edit(..., mask=job.mask, inpainting_mask_invert=job.inpainting_mask_invert)`. Clear `job.mask = None` with `job.images`.

`Engine` Protocol and `GGUFEngine.edit` / `_run`: add `mask: Image.Image | None = None`, `inpainting_mask_invert: bool = False` and forward to `sd.generate` (SdClient still ignores them until Task 2 — add the kwargs on `SdClient.generate` now with default `None`/`False` so the call compiles).

Other `FakeEngine` subclasses that override `edit` must accept `**kwargs` or the new params (LoadingEngine already uses `*args, **kwargs`).

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_engine.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/api.py src/flux3/jobs.py src/flux3/engine.py src/flux3/schemas.py tests/fake_engine.py tests/test_api.py
git commit -m "feat: accept mask on POST /v1/images/edits"
```

---

### Task 2: SdClient sends init_image + mask

**Files:**
- Modify: `src/flux3/sd_client.py`
- Modify: `src/flux3/engine.py` (`_run` actually passes mask into `sd.generate`)
- Modify: `tests/test_sd_client.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_sd_client.py`:

```python
def test_mask_sends_init_image_for_klein_and_keeps_ref_images():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("flux-3-klein"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    extra = Image.new("RGB", (32, 32), (1, 2, 3))
    mask = Image.new("RGB", (64, 48), (255, 255, 255))
    client.generate(
        prompt="edit caption",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img, extra],
        mask=mask,
        inpainting_mask_invert=True,
    )
    body = posts[0]
    assert body["init_image"]
    assert body["mask"]
    assert body["inpainting_mask_invert"] is True
    assert body["strength"] == 0.75
    assert len(body["ref_images"]) == 2


def test_sdxl_mask_keeps_init_image_and_omits_ref_images():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("cyberrealistic-xl-v10-dmd2"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    mask = Image.new("RGB", (64, 48), (255, 255, 255))
    client.generate(
        prompt="edit",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
        mask=mask,
        inpainting_mask_invert=False,
        strength=0.4,
    )
    body = posts[0]
    assert body["init_image"]
    assert body["mask"]
    assert body["inpainting_mask_invert"] is False
    assert body["strength"] == 0.4
    assert "ref_images" not in body or body["ref_images"] in (None, [])
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_sd_client.py::test_mask_sends_init_image_for_klein_and_keeps_ref_images tests/test_sd_client.py::test_sdxl_mask_keeps_init_image_and_omits_ref_images -v
```

Expected: FAIL (`SdClient.generate` has no `mask` kwarg or body lacks `mask`).

- [ ] **Step 3: Implement**

`SdClient.generate` kwargs: `mask: Image.Image | None = None`, `inpainting_mask_invert: bool = False`.

After the existing family branch, if `mask is not None`:

```python
        if mask is not None:
            if not images:
                raise ServerError("mask requires an image", status_code=500)
            body["init_image"] = _png_b64(images[0])
            body["mask"] = _png_b64(mask)
            body["inpainting_mask_invert"] = inpainting_mask_invert
            if "strength" not in body:
                body["strength"] = 0.75 if strength is None else strength
```

Klein without mask: still `ref_images` only (no `init_image`). Klein with mask: both `init_image` and `ref_images`. XL: `init_image` as today; add `mask` when set.

`GGUFEngine._run` must pass `mask=` and `inpainting_mask_invert=` into **both** `sd.generate` calls (Klein and XL). Klein `_run` today omits `strength`; when mask is set, pass `strength` through too (SdClient defaults 0.75).

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_sd_client.py tests/test_engine.py tests/test_api.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/sd_client.py src/flux3/engine.py tests/test_sd_client.py
git commit -m "feat: send sd.cpp mask with init_image of image 1"
```

---

### Task 3: Mask popup HTML/CSS

**Files:**
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing HTML/CSS tests**

In `test_root_serves_html_ui` add:

```python
    assert 'id="mask-dialog"' in body
    assert 'id="mask-canvas"' in body
    assert 'id="mask-invert"' in body
    assert 'id="mask-size"' in body
    assert 'data-mask-tool="brush"' in body
    assert 'data-mask-tool="erase"' in body
    assert 'data-mask-color="#000000"' in body
    assert 'data-mask-color="#ffffff"' in body
    assert 'data-mask-color="#808080"' in body
    assert 'data-mask-color="#cc3333"' in body
```

In `test_studio_css_background` add:

```python
    assert "#mask-dialog" in css
    assert ".thumbs .mask" in css
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v
```

Expected: FAIL (no `#mask-dialog`).

- [ ] **Step 3: Add markup and CSS**

Before `</body>` in `index.html` (sibling of `main`, not inside the form):

```html
  <dialog id="mask-dialog">
    <form method="dialog" id="mask-form">
      <header>
        <span>Mask · image 1</span>
        <button type="submit" value="cancel" aria-label="close">✕</button>
      </header>
      <div class="mask-tools">
        <div class="mask-tools-left">
          <button type="button" id="mask-brush" data-mask-tool="brush" aria-label="brush" aria-pressed="true">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 19l2-2 9-9 2 2-9 9-2 2H5v-2z"/></svg>
          </button>
          <label class="mask-size-wrap">
            <input id="mask-size" type="range" min="2" max="64" value="16">
          </label>
          <button type="button" id="mask-invert" aria-label="invert" aria-pressed="false">
            <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 3v18"/></svg>
          </button>
        </div>
        <div class="mask-tools-mid">
          <button type="button" data-mask-color="#000000" aria-label="black"></button>
          <button type="button" data-mask-color="#ffffff" aria-label="white"></button>
          <button type="button" data-mask-color="#808080" aria-label="grey"></button>
          <button type="button" data-mask-color="#cc3333" aria-label="red"></button>
        </div>
        <div class="mask-tools-right">
          <button type="button" id="mask-erase" data-mask-tool="erase" aria-label="erase" aria-pressed="false">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 16l6 4 10-10-4-4L6 12z"/></svg>
          </button>
          <button type="button" id="mask-clear" aria-label="clear">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>
          </button>
        </div>
      </div>
      <div id="mask-stage">
        <img id="mask-base" alt="image 1">
        <canvas id="mask-canvas"></canvas>
      </div>
      <div class="mask-actions">
        <button type="submit" value="cancel">Cancel</button>
        <button type="submit" value="done">Done</button>
      </div>
    </form>
  </dialog>
```

CSS (match studio dark chrome): `#mask-dialog` full-viewport overlay, `#mask-stage` `position: relative`, `#mask-base` and `#mask-canvas` stacked same size, color swatches as filled squares. `.thumbs .mask` like `.thumbs .show` (full width under the thumb). `.thumbs .mask.has-paint` accent color.

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/index.html src/flux3/static/style.css tests/test_api.py
git commit -m "feat: studio mask popup chrome"
```

---

### Task 4: Painter JS + submit mask

**Files:**
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing JS source tests**

```python
def test_studio_mask_popup_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "mask-dialog" in js
    assert "openMaskDialog" in js
    assert "maskPngBlob" in js
    assert "inpainting_mask_invert" in js
    assert "data-mask-color" in js
    assert "mask-size" in js
    assert "maskInvert" in js
```

- [ ] **Step 2: Run to verify fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_mask_popup_js -v
```

Expected: FAIL.

- [ ] **Step 3: Implement painter**

State (memory, per stack, same lifetime as `drops`):

```javascript
let maskByStack = {}; // stackId -> { canvas: HTMLCanvasElement or ImageData, invert: bool }
let maskDraft = null; // ImageData copy while dialog open
let maskTool = "brush";
let maskColor = "#ffffff";
let maskInvert = false;
```

`snapshotStack`: also `maskByStack[id] = current mask for refFiles[0]` (already keyed by stack; on snapshot just keep `maskByStack[id]` as-is since we write it on Done). When replacing `drops[id] = refFiles.slice()`, if `refFiles[0]` changed, delete `maskByStack[id]`.

Simplest: keep `let maskPaint = null` (ImageData) + `maskInvert` for the **current** stack. On `snapshotStack`, store `{ data, invert }` in `maskByStack[id]`. On `restoreDrops`, load `maskByStack[id]` or `null`. If `refFiles` loses index 0 (× on first thumb, or empty), `maskPaint = null` and delete `maskByStack[appliedStackId]`.

`renderThumbs`: on `index === 0`, add button `.mask` text `mask`. If `maskPaint` has any non-zero pixel, `classList.add("has-paint")`. Click → `openMaskDialog(file)`.

`openMaskDialog(file)`:
- `URL.createObjectURL` into `#mask-base`
- size `#mask-canvas` to `img.naturalWidth` × `naturalHeight` (image 1 native size)
- restore `maskPaint` onto canvas (or clear)
- `maskDraft = ctx.getImageData(...)`
- `mask-dialog.showModal()`

Paint: pointer events on canvas; brush = `destination-over`/`source-over` with `maskColor` and `lineWidth = mask-size`; erase = `destination-out`. Wheel on canvas changes `#mask-size`. Invert button toggles `aria-pressed` and `maskInvert` (does not flip pixels on canvas). Clear: `clearRect`. Color buttons set `maskColor`. Brush/erase set `maskTool`.

Done (`submit` value `done`): save `maskPaint = ctx.getImageData`; `mask-dialog.close()`. Cancel: restore `maskDraft`.

`maskPngBlob()`: if no `maskPaint` or every pixel alpha 0, return `null`. Else offscreen canvas: painted (alpha>0) → RGB 255, else 0. `canvas.toBlob('image/png')`.

Edit submit, after building FormData:

```javascript
      const blob = await maskPngBlob();
      if (blob) {
        data.append("mask", blob, "mask.png");
        data.append("inpainting_mask_invert", maskInvert ? "true" : "false");
      }
```

Generate still omits mask.

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_sd_client.py tests/test_engine.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/app.js tests/test_api.py
git commit -m "feat: paint mask on image 1 in studio popup"
```

---

### Task 5: README + browser check

**Files:**
- Modify: `README.md`

- [ ] **Step 1:** After the studio form-bag sentence, add:

```
Edit: Mask on the first drop-well thumb opens a popup (brush / invert / colors / erase / clear). Painted pixels inpaint image 1. Empty canvas omits mask.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: studio mask popup"
```

- [ ] **Step 3: Browser-check** (hard-refresh; restart serve only if asked)

1. XL Edit, omit size, drop one image → Mask enabled.
2. Paint, Done, badge on thumb, Run → not a full-frame regen of unpainted area.
3. Re-open, invert, Run.
4. Clear, Done, Run → same as no mask.
5. Klein: Mask still on first thumb; extra refs allowed.

---

## Coverage

| Spec | Task |
|---|---|
| Popup from first thumb | 3, 4 |
| Toolbar order + colors + pen size | 3, 4 |
| Invert default off | 4 |
| Empty canvas omits mask | 4 |
| PNG white=painted native size | 4 |
| edits `mask` + invert | 1 |
| generate/caption 400 | 1 |
| SdClient init_image + mask all families | 2 |
| Klein extras still ref_images | 2 |
| Canvas lifetime = drop well / stack | 4 |
| CLI `--mask` | non-goal |
