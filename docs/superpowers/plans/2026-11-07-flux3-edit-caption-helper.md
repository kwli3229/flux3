# Edit Caption Helper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Edit-tab thumbs get an optional **show** control that opens a caption card; left-click chrome appends selection (or all) to Prompt; right-click dismisses.

**Architecture:** One hidden card in `index.html`. `app.js` POSTs that one file to existing `POST /v1/images/captions`, caches text on the `File` in a `WeakMap`, and wires click/contextmenu on the card. No new HTTP routes. Generate tab already hides `#edit-files`.

**Tech Stack:** Vanilla JS, static HTML/CSS, pytest string contracts on static files (FakeEngine, no GPU).

**Spec:** `docs/superpowers/specs/2026-11-07-flux3-edit-caption-helper-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the repo root.

---

## File structure

- Modify: `src/flux3/static/index.html` — `#caption-card` + `#caption-text`
- Modify: `src/flux3/static/style.css` — card + `.thumbs .show`
- Modify: `src/flux3/static/app.js` — show, cache, append, dismiss
- Modify: `tests/test_api.py` — HTML/CSS/JS contracts

---

### Task 1: Card markup and CSS

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_root_serves_html_ui`, after the download-png asserts, add:

```python
    assert 'id="caption-card"' in body
    assert 'id="caption-text"' in body
    assert 'hidden' in body[body.find('id="caption-card"') : body.find('id="caption-card"') + 80]
    assert "Append" not in body[body.find("caption-card") : body.find("caption-card") + 400]
    assert "Close" not in body[body.find("caption-card") : body.find("caption-card") + 400]
```

In `test_studio_css_background`, add:

```python
    assert "#caption-card" in css
    assert ".thumbs .show" in css
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: FAIL — `caption-card` missing from HTML.

- [ ] **Step 3: Write minimal markup**

In `src/flux3/static/index.html`, before `<script src="/static/app.js"></script>`, add:

```html
  <aside id="caption-card" hidden>
    <textarea id="caption-text" readonly rows="8"></textarea>
  </aside>
```

In `src/flux3/static/style.css`, after `.thumbs button { ... }`, add:

```css
.thumbs .show {
  top: auto; bottom: 0; right: 0; left: auto;
}
#caption-card {
  position: fixed; z-index: 20; left: 50%; top: 20%; transform: translateX(-50%);
  background: #15171c; border: 1px solid #2a2d33; padding: 0.75rem;
  max-width: 28rem; width: calc(100% - 2rem);
}
#caption-text {
  display: block; width: 100%; min-height: 8rem; box-sizing: border-box;
  background: #0c0d10; color: #e8e6e1; border: 1px solid #2a2d33;
  font: inherit; padding: 0.4rem;
}
```

No Append or Close elements.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/index.html src/flux3/static/style.css
git commit -m "feat: caption helper card markup"
```

---

### Task 2: Show, cache, append, dismiss

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Write the failing tests**

After `test_ui_js_polls_jobs` in `tests/test_api.py`, add:

```python
def test_studio_caption_helper_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "/v1/images/captions" in js
    assert 'textContent = "show"' in js or "textContent = 'show'" in js
    assert "captionCache" in js
    assert "WeakMap" in js
    assert "selectionStart" in js
    assert "selectionEnd" in js
    assert "contextmenu" in js
    assert "preventDefault" in js
    assert "caption-text" in js
    assert "model is still loading" in js
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_caption_helper_js -v`

Expected: FAIL — `/v1/images/captions` missing from `app.js`.

- [ ] **Step 3: Write minimal JS**

In `src/flux3/static/app.js`, after the existing `thumbs` const, add:

```javascript
const captionCard = document.getElementById("caption-card");
const captionText = document.getElementById("caption-text");
const captionCache = new WeakMap();
const captionBusy = new WeakSet();
let captionFile = null;
```

Replace `renderThumbs` with:

```javascript
function renderThumbs() {
  thumbs.innerHTML = "";
  refFiles.forEach((file, index) => {
    const li = document.createElement("li");
    const img = document.createElement("img");
    img.alt = "ref " + (index + 1);
    img.src = URL.createObjectURL(file);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "×";
    btn.addEventListener("click", (event) => {
      event.stopPropagation();
      if (captionFile === file) {
        captionCard.hidden = true;
        captionFile = null;
      }
      refFiles.splice(index, 1);
      renderThumbs();
    });
    const show = document.createElement("button");
    show.type = "button";
    show.className = "show";
    show.textContent = "show";
    show.disabled = captionBusy.has(file);
    show.addEventListener("click", (event) => {
      event.stopPropagation();
      showCaption(file, show);
    });
    li.appendChild(img);
    li.appendChild(btn);
    li.appendChild(show);
    thumbs.appendChild(li);
  });
}
```

After `renderThumbs`, add:

```javascript
function hideCaptionCard() {
  captionCard.hidden = true;
}

function appendCaption() {
  const value = captionText.value || "";
  const start = captionText.selectionStart;
  const end = captionText.selectionEnd;
  const span = start !== end ? value.slice(start, end) : value;
  if (!span) return;
  const promptEl = document.getElementById("prompt");
  promptEl.value = promptEl.value ? promptEl.value + "\n" + span : span;
}

async function showCaption(file, button) {
  hideError();
  const cached = captionCache.get(file);
  if (cached !== undefined) {
    captionFile = file;
    captionText.value = cached;
    captionCard.hidden = false;
    return;
  }
  if (captionBusy.has(file)) return;
  captionBusy.add(file);
  button.disabled = true;
  try {
    const data = new FormData();
    data.append("image", file);
    const res = await fetch("/v1/images/captions", { method: "POST", body: data });
    if (res.status === 503) {
      showError("model is still loading");
      return;
    }
    const json = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = json && json.error && json.error.message ? json.error.message : res.statusText;
      showError(msg);
      return;
    }
    const text = json && json.text ? json.text : "";
    captionCache.set(file, text);
    captionFile = file;
    captionText.value = text;
    captionCard.hidden = false;
  } catch (err) {
    showError(String(err && err.message ? err.message : err));
  } finally {
    captionBusy.delete(file);
    button.disabled = false;
  }
}

captionCard.addEventListener("click", (event) => {
  if (event.target === captionText) return;
  appendCaption();
});
captionCard.addEventListener("contextmenu", (event) => {
  event.preventDefault();
  hideCaptionCard();
});
```

Do not add an Append or Close button. Do not POST `prompt` on the captions call. Do not auto-run edit.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/app.js
git commit -m "feat: edit thumbs show caption card"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| Card + textarea, no Append/Close | 1 |
| Studio chrome CSS, `.thumbs .show` | 1 |
| Show control on each thumb | 2 |
| POST `/v1/images/captions` one file, no prompt | 2 |
| Cache on File, skip pup on second Show | 2 |
| 503 / other errors via `showError`, card stays closed | 2 |
| Left-click chrome appends selection or all; newline if Prompt nonempty | 2 |
| Click in textarea does not append | 2 |
| Right-click `contextmenu` dismisses, no append | 2 |
| × drops that file’s card if open | 2 |
| Generate hides `#edit-files` | already true |
| New HTTP routes | no task |
