# Recent Column Rows Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Recent gallery rows match Caption: 56px thumb | selectable prompt (revised under it); smaller type; thumb click opens Live; mouseup selection appends to Prompt.

**Architecture:** `GET /v1/jobs` list items gain `revised_prompt` (string on succeeded, `null` otherwise) while `result` stays `null`. Studio restyles `#gallery` as a vertical 56px | text list and rebuilds each row in `renderLists` (jpeg thumb or empty slot, readonly textareas, mouseup, thumb-only `openJob`).

**Tech Stack:** FastAPI JobStore, vanilla HTML/CSS/JS, pytest string contracts, FakeEngine / BoomEngine.

**Spec:** `docs/superpowers/specs/2026-11-08-flux3-recent-column-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the **worktree / repo root** (not a parent directory). Do not commit leftover `.gitignore` or `.hf-cache`.

---

## File structure

- Modify: `src/flux3/jobs.py` — `to_list_item` adds `revised_prompt`
- Modify: `src/flux3/static/style.css` — gallery rows like Caption, smaller textarea
- Modify: `src/flux3/static/app.js` — gallery row DOM (thumb/slot, prompt, revised, mouseup, thumb click)
- Modify: `tests/test_jobs.py` — list-item `revised_prompt`
- Modify: `tests/test_api.py` — HTTP list JSON + CSS/JS contracts

Caption, Queue, Live, rail, and HTML ids stay. No new routes.

---

### Task 1: List items include `revised_prompt`

**Files:**
- Modify: `tests/test_jobs.py`
- Modify: `tests/test_api.py`
- Modify: `src/flux3/jobs.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_jobs.py`, add after `test_list_jobs_newest_first_no_result_bytes`:

```python
def test_list_item_revised_prompt_succeeded_only():
    store = JobStore()
    job = store.enqueue(
        kind="generate",
        prompt="fox",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    item = store.to_list_item(job)
    assert item["prompt"] == "fox"
    assert item["revised_prompt"] is None
    assert item["result"] is None

    job.status = "succeeded"
    job.result = image_payload(
        EngineResult(png=tiny_png_bytes(), revised_prompt="upsampled fox", width=64, height=64),
        created=job.created,
    )
    item = store.to_list_item(job)
    assert item["revised_prompt"] == "upsampled fox"
    assert item["result"] is None
    assert "b64_json" not in str(item)

    job.status = "succeeded"
    job.result = {"data": [{"b64_json": "QUFB"}]}
    item = store.to_list_item(job)
    assert item["revised_prompt"] is None

    job.status = "failed"
    job.error = {"message": "boom"}
    item = store.to_list_item(job)
    assert item["revised_prompt"] is None
    assert item["result"] is None
```

In `tests/test_api.py` `test_list_jobs_metadata_newest_first`, after `assert prompts[1] == "old"` add:

```python
    assert body["data"][0]["revised_prompt"] == "upsampled: new"
    assert body["data"][1]["revised_prompt"] == "upsampled: old"
```

In `test_list_jobs_includes_queued`, after `assert body["data"][0]["result"] is None` add:

```python
        assert all(item["revised_prompt"] is None for item in body["data"])
```

Add:

```python
def test_list_jobs_failed_revised_prompt_null():
    client = TestClient(create_app(BoomEngine()))
    posted = client.post("/v1/images/generations", json={"prompt": "x"})
    assert posted.status_code == 202
    done = _wait_job(client, posted.json()["id"])
    assert done["status"] == "failed"
    listed = client.get("/v1/jobs").json()["data"]
    assert listed[0]["id"] == posted.json()["id"]
    assert listed[0]["prompt"] == "x"
    assert listed[0]["revised_prompt"] is None
    assert listed[0]["result"] is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py::test_list_item_revised_prompt_succeeded_only tests/test_api.py::test_list_jobs_metadata_newest_first tests/test_api.py::test_list_jobs_includes_queued tests/test_api.py::test_list_jobs_failed_revised_prompt_null -v`

Expected: FAIL — `revised_prompt` KeyError or missing.

- [ ] **Step 3: Implement `to_list_item`**

In `src/flux3/jobs.py`, replace `to_list_item` with:

```python
    def to_list_item(self, job: Job) -> dict:
        body = self.to_dict(job)
        body["result"] = None
        body["prompt"] = job.prompt
        revised = None
        if job.status == "succeeded" and isinstance(job.result, dict):
            data = job.result.get("data")
            if isinstance(data, list) and data:
                value = data[0].get("revised_prompt") if isinstance(data[0], dict) else None
                if isinstance(value, str):
                    revised = value
        body["revised_prompt"] = revised
        return body
```

Do not add `revised_prompt` to `to_dict` (detail GET stays unchanged).

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py tests/test_api.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_jobs.py tests/test_api.py src/flux3/jobs.py
git commit -m "feat: expose revised_prompt on job list items"
```

---

### Task 2: Gallery thumb | smaller selectable text

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/style.css`
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_studio_css_background`, add:

```python
    assert "7.5rem" not in css
    assert ".gallery .slot" in css
    assert ".gallery textarea" in css
    gallery_ta = css.split(".gallery textarea")[1].split("}")[0]
    assert "0.75rem" in gallery_ta
```

Keep existing Caption asserts (`56px 1fr`, `.caption-list`).

Add:

```python
def test_studio_recent_gallery_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "slice(0, 48)" not in js
    assert "/v1/jobs/" in js
    assert "/jpeg" in js
    assert "revised_prompt" in js
    assert "mouseup" in js
    assert "selectionStart" in js
    assert "selectionEnd" in js
    assert "className = \"slot\"" in js
    assert "openJob" in js
    assert "addEventListener(\"click\"" in js or "addEventListener('click'" in js
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_css_background tests/test_api.py::test_studio_recent_gallery_js -v`

Expected: FAIL — `7.5rem` still present / `slice(0, 48)` still present / `.gallery textarea` missing.

- [ ] **Step 3: CSS**

In `src/flux3/static/style.css`, replace the block from `.queue li, .gallery li` through `.gallery li.current` (leave `.queue button` in place) with:

```css
.queue li {
  background: #15171c; border: 1px solid #2a2d33; padding: 0.45rem 0.55rem;
  margin-bottom: 0.35rem; font-size: 0.8rem;
}
.gallery li {
  display: grid;
  grid-template-columns: 56px 1fr;
  gap: 0.4rem;
  margin-bottom: 0.5rem;
  background: #15171c;
  border: 1px solid #2a2d33;
  padding: 0.45rem 0.55rem;
  cursor: default;
}
.gallery li.current { border-color: #c4b5a0; }
.gallery img, .gallery .slot {
  width: 56px; height: 56px; object-fit: cover; display: block; background: #15171c;
}
.gallery img { cursor: pointer; }
.gallery .texts { display: flex; flex-direction: column; gap: 0.25rem; min-width: 0; }
.gallery textarea {
  width: 100%; min-height: 2.4rem; box-sizing: border-box;
  background: #0c0d10; color: #e8e6e1; border: 1px solid #2a2d33;
  font: inherit; font-size: 0.75rem; padding: 0.25rem; resize: vertical;
}
```

Delete `.gallery { display: flex; flex-wrap: wrap; gap: 0.4rem; }` and `.gallery li.ok`. Do not change `.caption-list` rules (`font: inherit` stays on Caption textareas).

- [ ] **Step 4: JS**

In `src/flux3/static/app.js`, replace the gallery loop inside `renderLists` (from `const done = ...` through `galleryEl.appendChild(li);` / closing `}`) with:

```javascript
  const done = jobs.filter((j) => j.status === "succeeded" || j.status === "failed" || j.status === "cancelled");
  galleryEl.innerHTML = "";
  for (const job of done) {
    const li = document.createElement("li");
    if (job.id === currentJobId) li.classList.add("current");
    if (job.status === "succeeded") {
      const img = document.createElement("img");
      img.alt = "recent";
      img.src = "/v1/jobs/" + job.id + "/jpeg";
      img.addEventListener("click", () => openJob(job.id));
      li.appendChild(img);
    } else {
      const slot = document.createElement("div");
      slot.className = "slot";
      li.appendChild(slot);
    }
    const texts = document.createElement("div");
    texts.className = "texts";
    const promptText = job.prompt || "";
    const promptArea = document.createElement("textarea");
    promptArea.readOnly = true;
    promptArea.value = job.status === "succeeded" ? promptText : promptText + " · " + job.status;
    promptArea.addEventListener("mouseup", () => {
      const start = promptArea.selectionStart;
      const end = promptArea.selectionEnd;
      if (start === end) return;
      const span = promptArea.value.slice(start, end);
      const promptEl = document.getElementById("prompt");
      promptEl.value = promptEl.value ? promptEl.value + "\n" + span : span;
    });
    texts.appendChild(promptArea);
    if (job.status === "succeeded" && job.revised_prompt) {
      const revisedArea = document.createElement("textarea");
      revisedArea.readOnly = true;
      revisedArea.value = job.revised_prompt;
      revisedArea.addEventListener("mouseup", () => {
        const start = revisedArea.selectionStart;
        const end = revisedArea.selectionEnd;
        if (start === end) return;
        const span = revisedArea.value.slice(start, end);
        const promptEl = document.getElementById("prompt");
        promptEl.value = promptEl.value ? promptEl.value + "\n" + span : span;
      });
      texts.appendChild(revisedArea);
    }
    li.appendChild(texts);
    galleryEl.appendChild(li);
  }
```

Do not attach click on `li`. Do not call `openJob` from textarea handlers. Remove `slice(0, 48)` and the `ok` class. Leave Caption `renderCaptionList` as it is.

- [ ] **Step 5: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_jobs.py tests/test_engine.py -v`

Expected: PASS

Then: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/ -q`

Expected: PASS (same count as main plus the new tests: `test_list_item_revised_prompt_succeeded_only`, `test_list_jobs_failed_revised_prompt_null`, `test_studio_recent_gallery_js`).

- [ ] **Step 6: Commit**

```bash
git add tests/test_api.py src/flux3/static/style.css src/flux3/static/app.js
git commit -m "feat: recent gallery thumb and selectable prompt"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `GET /v1/jobs` `revised_prompt` on succeeded, `null` otherwise; `result` null; no b64 | 1 |
| Detail GET unchanged | 1 (`to_dict` untouched) |
| Gallery 56px \| text, not 7.5rem wrap chips | 2 |
| Smaller text (~0.75rem) than Caption | 2 |
| Succeeded jpeg thumb; click opens Live | 2 |
| Failed/cancelled empty slot; no thumb click | 2 |
| Full original prompt; revised under when succeeded and non-empty | 2 |
| Failed/cancelled prompt + status suffix | 2 |
| mouseup selection appends to Prompt; empty no-op | 2 |
| Current job highlight; thumb click does not append; text does not open Live | 2 |
| No new routes; Caption/Queue/Live/rail unchanged | 1–2 |
