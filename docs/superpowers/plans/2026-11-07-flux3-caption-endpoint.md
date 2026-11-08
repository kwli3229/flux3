# Caption Endpoint Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `POST /v1/images/captions` that returns a pup caption for 1–10 images without running sd-server.

**Architecture:** `Engine.caption(prompt, images) -> str`. `GGUFEngine` takes the existing GPU lock and calls `pup.upsample` only (always i2i because images are required). FastAPI multipart matches edits; the handler awaits `asyncio.to_thread(engine.caption, ...)` so health/job poll stay live. No job queue.

**Tech Stack:** Python 3.12, FastAPI, pytest TestClient, FakeEngine.

**Spec:** `docs/superpowers/specs/2026-11-07-flux3-caption-endpoint-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the repo root.

---

## File structure

- Modify: `src/flux3/engine.py` — Protocol + `GGUFEngine.caption`
- Modify: `tests/fake_engine.py` — `caption` on fakes
- Modify: `tests/test_engine.py` — GGUFEngine.caption tests
- Modify: `src/flux3/api.py` — route
- Modify: `tests/test_api.py` — HTTP tests
- Modify: `README.md`, `start.sh`, `tests/test_start_sh.py`

---

### Task 1: Engine.caption

**Files:**
- Modify: `src/flux3/engine.py`
- Modify: `tests/fake_engine.py`
- Modify: `tests/test_engine.py`

- [ ] **Step 1: Write the failing tests**

In `tests/fake_engine.py`, add `caption_calls` on `FakeEngine.__init__` next to `edit_calls`:

```python
        self.caption_calls: list[dict] = []
```

Add this method on `FakeEngine` after `edit`:

```python
    def caption(self, prompt: str, images: list[Image.Image]) -> str:
        self.caption_calls.append({"prompt": prompt, "n_images": len(images)})
        return f"caption: {prompt}" if prompt else "caption: describe"
```

On `LoadingEngine`, add:

```python
    def caption(self, *args, **kwargs) -> str:
        raise ServerError("model is still loading", status_code=503)
```

On `BoomEngine`, add:

```python
    def caption(self, *args, **kwargs) -> str:
        raise ServerError("pipeline crashed", status_code=500)
```

On `BlockingEngine`, add:

```python
    def caption(self, *args, **kwargs) -> str:
        self.entered.set()
        if not self.release.wait(timeout=5):
            raise ServerError("BlockingEngine timed out", status_code=500)
        return super().caption(*args, **kwargs)
```

In `tests/test_engine.py`, add:

```python
def test_caption_upsamples_images_and_skips_sd():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "a blue square"
    engine._sd = MagicMock()
    images = [_png_image()]
    text = engine.caption("what is this", images)
    assert text == "a blue square"
    engine._pup.upsample.assert_called_once_with("what is this", images=images)
    engine._sd.generate.assert_not_called()
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_caption_allows_empty_prompt():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "described"
    engine._sd = MagicMock()
    images = [_png_image()]
    text = engine.caption("", images)
    assert text == "described"
    engine._pup.upsample.assert_called_once_with("", images=images)
    engine._sd.generate.assert_not_called()


def test_caption_503_when_not_ready():
    engine = GGUFEngine()
    with pytest.raises(ServerError) as exc:
        engine.caption("x", [_png_image()])
    assert exc.value.status_code == 503
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py::test_caption_upsamples_images_and_skips_sd tests/test_engine.py::test_caption_allows_empty_prompt tests/test_engine.py::test_caption_503_when_not_ready -v`

Expected: FAIL — `GGUFEngine` has no `caption`.

- [ ] **Step 3: Write minimal implementation**

In `src/flux3/engine.py` `Engine` Protocol, after `edit`, add:

```python
    def caption(self, prompt: str, images: list[Image.Image]) -> str: ...
```

On `GGUFEngine`, after `edit` and before `_run`, add:

```python
    def caption(self, prompt: str, images: list[Image.Image]) -> str:
        if not self.is_ready():
            raise ServerError("model is still loading", status_code=503)
        with self._lock:
            if not self.is_ready():
                raise ServerError("model is still loading", status_code=503)
            pup = self._pup
            if pup is None:
                raise ServerError("model is still loading", status_code=503)
            try:
                return pup.upsample(prompt, images=images)
            except Flux3Error:
                raise
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc
```

Do not call `sd.generate`. Do not `resolve_loras` / `strip_lora_tags`. Pass `prompt` through as-is (empty string allowed).

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py tests/test_api.py -v`

Expected: PASS (`test_api` still uses generate/edit only)

- [ ] **Step 5: Commit**

```bash
git add src/flux3/engine.py tests/fake_engine.py tests/test_engine.py
git commit -m "feat: Engine.caption runs pup without sd-server"
```

---

### Task 2: POST /v1/images/captions

**Files:**
- Modify: `src/flux3/api.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py`, add after `test_edit_requires_image` (keep `_png_bytes` as it is):

```python
def test_caption_one_image_no_prompt():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert response.json() == {"text": "caption: describe", "model": MODEL_ID}
    assert engine.caption_calls == [{"prompt": "", "n_images": 1}]


def test_caption_prompt_and_two_images():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        data={"prompt": "what text is on the sign"},
        files=[
            ("image[]", ("a.png", _png_bytes(), "image/png")),
            ("image[]", ("b.png", _png_bytes((80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 200
    assert response.json()["text"] == "caption: what text is on the sign"
    assert engine.caption_calls[0] == {"prompt": "what text is on the sign", "n_images": 2}


def test_caption_requires_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/images/captions", data={"prompt": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_caption_rejects_more_than_ten_images():
    client = TestClient(create_app(FakeEngine()))
    files = [("image", (f"{i}.png", _png_bytes(), "image/png")) for i in range(11)]
    response = client.post("/v1/images/captions", files=files)
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_caption_rejects_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/captions",
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_caption_503_when_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_caption_500_when_engine_booms():
    client = TestClient(create_app(BoomEngine()))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 500
    assert response.json()["error"]["type"] == "server_error"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_caption_one_image_no_prompt tests/test_api.py::test_caption_prompt_and_two_images tests/test_api.py::test_caption_requires_image tests/test_api.py::test_caption_rejects_more_than_ten_images tests/test_api.py::test_caption_rejects_mask tests/test_api.py::test_caption_503_when_loading tests/test_api.py::test_caption_500_when_engine_booms -v`

Expected: FAIL — 404 on `/v1/images/captions`.

- [ ] **Step 3: Write minimal implementation**

In `src/flux3/api.py`, add `import asyncio` at the top with the other imports.

Register this route next to `edits` (after the edits function is fine):

```python
    @app.post("/v1/images/captions")
    async def captions(request: Request) -> JSONResponse:
        _require_ready(engine)
        form = await request.form()
        if form.get("mask") is not None:
            raise InvalidRequestError("mask is not supported", param="mask")
        files = [
            item
            for key in ("image", "image[]")
            for item in form.getlist(key)
            if hasattr(item, "read")
        ]
        if not files:
            raise InvalidRequestError("at least one image is required", param="image")
        if len(files) > MAX_EDIT_IMAGES:
            raise InvalidRequestError(
                f"at most {MAX_EDIT_IMAGES} images are allowed",
                param="image",
            )
        images: list[Image.Image] = []
        for item in files:
            raw = await item.read()
            try:
                images.append(Image.open(BytesIO(raw)).convert("RGB"))
            except (OSError, Image.UnidentifiedImageError) as exc:
                raise InvalidRequestError(
                    "image must be a readable image file",
                    param="image",
                ) from exc
        prompt = form.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            prompt = ""
        text = await asyncio.to_thread(engine.caption, prompt, images)
        return JSONResponse({"text": text, "model": MODEL_ID})
```

Do not enqueue a job. Do not parse size/seed/steps/lora.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/api.py tests/test_api.py
git commit -m "feat: POST /v1/images/captions"
```

---

### Task 3: Docs

**Files:**
- Modify: `README.md`
- Modify: `start.sh`
- Modify: `tests/test_start_sh.py`

- [ ] **Step 1: Write the failing test**

In `tests/test_start_sh.py` `test_api_manual_contains_routes`, add:

```python
    assert "/v1/images/captions" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_api_manual_contains_routes -v`

Expected: FAIL — `/v1/images/captions` missing from `start.sh api` output.

- [ ] **Step 3: Write docs**

In `start.sh`, in the `api)` help block, after the edits line add:

```bash
POST /v1/images/captions     → 200 {text, model} (multipart image, optional prompt)
```

After the edits curl example (the night.jpg block), add:

```bash
  curl -s http://${ts}:${PORT}/v1/images/captions \\
    -F 'image=@fox.png' \\
    -F 'prompt=what is in this image' | jq -r .text
```

In `README.md` API section, after the edits paragraph, add:

Caption an image (no job poll):

```bash
curl -s http://$TS:3333/v1/images/captions \
  -F 'image=@fox.png' \
  -F 'prompt=what is in this image' | jq -r .text
```

Prompt is optional. Up to 10 images (`image` or `image[]`). Waits on the same GPU lock as generate/edit.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py tests/test_api.py tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add README.md start.sh tests/test_start_sh.py
git commit -m "docs: POST /v1/images/captions curl example"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `Engine.caption` / GGUFEngine pup only, GPU lock, empty prompt i2i | 1 |
| Fake LoadingEngine 503, BoomEngine 500 | 1 |
| `POST /v1/images/captions` multipart, 200 `{text, model}` | 2 |
| `asyncio.to_thread` | 2 |
| 400 no image / >10 / mask | 2 |
| 503 / 500 envelopes | 2 |
| README + start.sh curl | 3 |
| Studio / CLI / job queue | no task |
