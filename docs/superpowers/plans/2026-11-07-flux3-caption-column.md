# Caption Column Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the overlay caption card with `#col-caption`: thumb | selectable text; mouseup appends the selection to Prompt.

**Architecture:** Fifth rail button + hidden `#col-caption` / `#caption-list`. `COL_IDS` includes `"caption"`; `DEFAULT_COLS` does not. Successful **show** caches text, `renderCaptionList()`, and `visibleCols.push("caption")` only if hidden. No `#caption-card`.

**Tech Stack:** Vanilla HTML/CSS/JS, pytest string contracts, FakeEngine.

**Spec:** `docs/superpowers/specs/2026-11-07-flux3-caption-column-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the repo root.

---

## File structure

- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

---

### Task 1: Column markup and CSS

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`

- [ ] **Step 1: Write the failing tests**

In `test_root_serves_html_ui`, **replace** the caption-card asserts (the block from `id="caption-card"` through the `cols = body[...caption-card...]` lines) with:

```python
    assert 'id="caption-card"' not in body
    assert 'id="col-caption"' in body
    assert 'id="caption-list"' in body
    assert 'title="Caption"' in body
    rail = body[body.find('id="rail"') : body.find('id="studio-cols"')]
    assert rail.find('title="Live"') < rail.find('title="Edit"') < rail.find('title="Queue"') < rail.find('title="Recent"') < rail.find('title="Caption"')
    assert rail.count('aria-pressed="true"') == 4
    cols = body[body.find('id="studio-cols"') : body.find("</main>")]
    assert cols.find('id="col-edit"') < cols.find('id="col-queue"') < cols.find('id="col-recent"') < cols.find('id="col-live"') < cols.find('id="col-caption"')
```

Keep the earlier rail id asserts (`id="rail"`, `col-live`, titles Live/Edit/Queue/Recent). Do not duplicate the `rail =` / `cols =` assignments if you replaced that whole tail.

In `test_studio_css_background`, replace `assert "#caption-card" in css` with:

```python
    assert "#caption-card" not in css
    assert ".caption-list" in css
    assert "56px 1fr" in css
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: FAIL — `#col-caption` missing.

- [ ] **Step 3: Write markup and CSS**

After the Recent rail button in `index.html`, add:

```html
      <button type="button" data-col="caption" title="Caption" aria-label="Caption" aria-pressed="false">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M21 15a2 2 0 0 1-2 2H8l-5 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
      </button>
```

After `#col-live` `</section>`, add:

```html
      <section id="col-caption" hidden>
        <h2>Caption</h2>
        <ul id="caption-list" class="caption-list"></ul>
      </section>
```

Delete the `<aside id="caption-card">` block.

In `style.css`, **delete** `#caption-card` and `#caption-text` rules. After `.thumbs .show`, add:

```css
.caption-list { list-style: none; margin: 0; padding: 0; }
.caption-list li {
  display: grid;
  grid-template-columns: 56px 1fr;
  gap: 0.4rem;
  margin-bottom: 0.5rem;
}
.caption-list img {
  width: 56px; height: 56px; object-fit: cover; display: block; background: #15171c;
}
.caption-list textarea {
  width: 100%; min-height: 56px; box-sizing: border-box;
  background: #0c0d10; color: #e8e6e1; border: 1px solid #2a2d33;
  font: inherit; padding: 0.3rem; resize: vertical;
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/index.html src/flux3/static/style.css
git commit -m "feat: caption column markup, drop overlay card"
```

---

### Task 2: Show fills the column, select appends

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Write the failing tests**

Replace `test_studio_caption_helper_js` with:

```python
def test_studio_caption_helper_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "/v1/images/captions" in js
    assert 'textContent = "show"' in js or "textContent = 'show'" in js
    assert "captionCache" in js
    assert "WeakMap" in js
    assert "selectionStart" in js
    assert "selectionEnd" in js
    assert "mouseup" in js
    assert 'visibleCols.push("caption")' in js
    assert "caption-card" not in js
    assert "model is still loading" in js
    assert "refFiles.includes" in js
    assert "captionCache.delete" in js
    assert "caption" in js
    assert '["edit","queue","recent","live"]' in js
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_caption_helper_js -v`

Expected: FAIL — `mouseup` / `visibleCols.push("caption")` missing.

- [ ] **Step 3: Write JS**

In `src/flux3/static/app.js`:

1. Change `COL_IDS` to `["edit", "queue", "recent", "live", "caption"]`. Leave `DEFAULT_COLS` as `["edit", "queue", "recent", "live"]`.

2. Replace the captionCard/captionText/captionFile consts with:

```javascript
const captionList = document.getElementById("caption-list");
const captionCache = new WeakMap();
const captionBusy = new WeakSet();
```

3. In `setTab`, remove the `captionCard.hidden = true` block.

4. Replace `renderThumbs` × handler so it deletes cache, splices, then `renderThumbs(); renderCaptionList();` (not captionCard).

5. Delete `hideCaptionCard`, `appendCaption`, and the `captionCard` click/contextmenu listeners.

6. Add:

```javascript
function revealCaptionCol() {
  if (visibleCols.indexOf("caption") >= 0) return;
  visibleCols.push("caption");
  applyCols();
}

function renderCaptionList() {
  captionList.innerHTML = "";
  refFiles.forEach((file) => {
    const text = captionCache.get(file);
    if (text === undefined) return;
    const li = document.createElement("li");
    const img = document.createElement("img");
    img.alt = "caption ref";
    img.src = URL.createObjectURL(file);
    const area = document.createElement("textarea");
    area.readOnly = true;
    area.value = text;
    area.addEventListener("mouseup", () => {
      const start = area.selectionStart;
      const end = area.selectionEnd;
      if (start === end) return;
      const span = area.value.slice(start, end);
      const promptEl = document.getElementById("prompt");
      promptEl.value = promptEl.value ? promptEl.value + "\n" + span : span;
    });
    li.appendChild(img);
    li.appendChild(area);
    captionList.appendChild(li);
  });
}
```

7. Replace `showCaption` success/cache-hit so it does **not** touch a card. Cache hit:

```javascript
  if (cached !== undefined) {
    renderCaptionList();
    revealCaptionCol();
    return;
  }
```

After 200 and `refFiles.includes(file)`:

```javascript
    captionCache.set(file, text);
    renderCaptionList();
    revealCaptionCol();
```

Errors still `showError` and must **not** call `revealCaptionCol`. Keep `finally { captionBusy.delete(file); renderThumbs(); }`.

Do not auto-caption on drop. Do not append-all on empty selection.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/app.js
git commit -m "feat: show fills caption column; select appends"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `#col-caption`, `#caption-list`, rail Caption after Recent, no card | 1 |
| Row CSS thumb 56px + text | 1 |
| `COL_IDS` has caption; default four without it | 2 |
| show POST captions; cache; dock last if hidden | 2 |
| mouseup selection appends to Prompt; empty does nothing | 2 |
| × drops cache/row; errors do not dock | 2 |
| Overlay card / chrome-click / contextmenu | removed |
