# Refs Column Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a sixth studio column **Refs** that always stays visible and shows a captioned source file (image + caption) when you click its Caption thumb. Live stays jobs.

**Architecture:** HTML rail button + `#col-refs` figure. JS pins `"refs"` in `visibleCols` (toggle is a no-op). Caption thumb `click` calls `showRef(file)` (object-URL + figcaption). × on that Edit thumb calls `clearRef`. No Python, no new routes.

**Tech Stack:** vanilla HTML/CSS/JS, pytest string contracts.

**Spec:** `docs/superpowers/specs/2026-11-08-flux3-refs-column-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the **worktree / repo root**. Do not commit leftover `.gitignore` or `.hf-cache`.

---

## File structure

- Modify: `src/flux3/static/index.html` — Refs rail button after Caption; `#col-refs` figure
- Modify: `src/flux3/static/style.css` — Refs image `max-width: 100%`; Caption thumb pointer
- Modify: `src/flux3/static/app.js` — `COL_IDS` / `DEFAULT_COLS`, pin refs, `showRef` / `clearRef`
- Modify: `tests/test_api.py` — HTML/CSS/JS contracts

---

### Task 1: Refs markup and CSS

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_root_serves_html_ui`, after `assert 'title="Caption"' in body` add:

```python
    assert 'id="col-refs"' in body
    assert 'id="ref-view"' in body
    assert 'id="ref-img"' in body
    assert 'id="ref-caption"' in body
    assert 'title="Refs"' in body
```

Change the rail-order and aria-pressed asserts to:

```python
    assert rail.find('title="Live"') < rail.find('title="Edit"') < rail.find('title="Queue"') < rail.find('title="Recent"') < rail.find('title="Caption"') < rail.find('title="Refs"')
    assert rail.count('aria-pressed="true"') == 5
    cols = body[body.find('id="studio-cols"') : body.find("</main>")]
    assert cols.find('id="col-edit"') < cols.find('id="col-queue"') < cols.find('id="col-recent"') < cols.find('id="col-live"') < cols.find('id="col-caption"') < cols.find('id="col-refs"')
```

In `test_studio_css_background` add:

```python
    assert "#col-refs img" in css
    refs_img = css.split("#col-refs img")[1].split("}")[0]
    assert "max-width: 100%" in refs_img
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: FAIL — `#col-refs` / `title="Refs"` missing.

- [ ] **Step 3: HTML**

In `src/flux3/static/index.html`, after the Caption rail button, add:

```html
      <button type="button" data-col="refs" title="Refs" aria-label="Refs" class="on" aria-pressed="true">
        <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="5" y="7" width="14" height="12" rx="2"/><rect x="3" y="4" width="14" height="12" rx="2"/></svg>
      </button>
```

After `</section>` of `#col-caption`, add:

```html
      <section id="col-refs">
        <h2>Refs</h2>
        <figure id="ref-view" hidden>
          <img id="ref-img" alt="ref">
          <figcaption id="ref-caption"></figcaption>
        </figure>
      </section>
```

Do not add `hidden` on `#col-refs`. Caption section stays `hidden`.

- [ ] **Step 4: CSS**

In `src/flux3/static/style.css`, immediately after `#col-live img { max-width: 100%; height: auto; display: block; }` add:

```css
#col-refs #ref-view { margin: 0; }
#col-refs img { max-width: 100%; height: auto; display: block; }
#col-refs figcaption { color: #e8e6e1; font-size: 0.85rem; margin-top: 0.5rem; white-space: pre-wrap; }
```

In `.caption-list img`, add `cursor: pointer` to the existing rule (keep width/height/object-fit).

- [ ] **Step 5: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add tests/test_api.py src/flux3/static/index.html src/flux3/static/style.css
git commit -m "feat: refs column markup and always-on rail icon"
```

---

### Task 2: Pin Refs, Caption thumb fills it

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_studio_caption_helper_js`, replace

```python
    assert '["edit","queue","recent","live"]' in js
```

with:

```python
    assert '["edit","queue","recent","live","refs"]' in js
```

In `test_studio_column_rail_js`, replace the same DEFAULT_COLS assert with:

```python
    assert '["edit","queue","recent","live","refs"]' in js
    assert '["edit","queue","recent","live","caption","refs"]' in js
```

Add:

```python
def test_studio_refs_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "showRef" in js
    assert "clearRef" in js
    assert 'id === "refs"' in js or "id === 'refs'" in js
    assert 'indexOf("refs")' in js
    assert "refUrl" in js
    assert "refFile" in js
    assert "ref-view" in js
    assert "ref-img" in js
    assert "ref-caption" in js
    assert "createObjectURL" in js
    assert "revokeObjectURL" in js
    assert "showRef(file)" in js
    assert "clearRef()" in js
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_refs_js tests/test_api.py::test_studio_column_rail_js tests/test_api.py::test_studio_caption_helper_js -v`

Expected: FAIL — `showRef` / DEFAULT_COLS with `refs` missing.

- [ ] **Step 3: Column ids and pin Refs**

In `src/flux3/static/app.js`, replace `COL_IDS` / `DEFAULT_COLS` with:

```javascript
const COL_IDS = ["edit","queue","recent","live","caption","refs"];
const DEFAULT_COLS = ["edit","queue","recent","live","refs"];
```

In `loadCols`, after the `raw.forEach` loop and before `return out.length ? out : DEFAULT_COLS.slice();`:

```javascript
    if (out.indexOf("refs") < 0) out.push("refs");
```

At the start of `applyCols`:

```javascript
  if (visibleCols.indexOf("refs") < 0) visibleCols.push("refs");
```

Replace the rail click handler body (inside the listener, after `const id = ...`) with:

```javascript
  if (id === "refs") return;
  const idx = visibleCols.indexOf(id);
  if (idx >= 0) {
    if (visibleCols.length === 1) return;
    visibleCols.splice(idx, 1);
  } else {
    visibleCols.push(id);
  }
  applyCols();
```

- [ ] **Step 4: showRef / clearRef**

After `const captionExpanded = new WeakSet();` add:

```javascript
const refView = document.getElementById("ref-view");
const refImg = document.getElementById("ref-img");
const refCaption = document.getElementById("ref-caption");
let refUrl = null;
let refFile = null;

function clearRef() {
  if (refUrl) {
    URL.revokeObjectURL(refUrl);
    refUrl = null;
  }
  refFile = null;
  refView.hidden = true;
  refImg.removeAttribute("src");
  refCaption.textContent = "";
}

function showRef(file) {
  const text = captionCache.get(file);
  if (text === undefined) return;
  if (refUrl) URL.revokeObjectURL(refUrl);
  refFile = file;
  refUrl = URL.createObjectURL(file);
  refImg.src = refUrl;
  refCaption.textContent = text;
  refView.hidden = false;
}
```

In `renderCaptionList`, after creating `img` (and setting `alt`/`src`), add:

```javascript
    img.addEventListener("click", () => showRef(file));
```

In the Edit thumb × handler, after `captionCache.delete(file);` add:

```javascript
      if (refFile === file) clearRef();
```

Do not call `openJob` or `showImage` from Caption thumbs. Leave Live, poll, chevron, and select-append as they are.

- [ ] **Step 5: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_refs_js tests/test_api.py::test_studio_column_rail_js tests/test_api.py::test_studio_caption_helper_js tests/test_api.py::test_root_serves_html_ui -v`

Expected: PASS

Then: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/ -q`

Expected: PASS (baseline 157 + `test_studio_refs_js`).

- [ ] **Step 6: Commit**

```bash
git add tests/test_api.py src/flux3/static/app.js
git commit -m "feat: caption thumb fills pinned refs column"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| Rail icon after Caption, stacked frames, always on | 1 |
| `#col-refs` figure hidden until click | 1 |
| Refs image `max-width: 100%` | 1 |
| `COL_IDS` includes refs; `DEFAULT_COLS` has refs, not caption | 2 |
| loadCols / applyCols append refs if missing | 2 |
| Toggle refs is a no-op | 2 |
| Caption thumb click: revoke, object-URL, figcaption, unhide | 2 |
| Select-append and chevron unchanged | 2 |
| × clears Refs when that File is showing | 2 |
| Live stays jobs; no Python/routes/downloads | 1–2 |
