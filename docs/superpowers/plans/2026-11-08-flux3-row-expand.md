# Row Expand / Shrink Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each Recent and Caption row has a chevron that expands text to fit or shrinks it to one truncated line; default collapsed; revised hidden until expand.

**Architecture:** CSS grid becomes `56px 1fr auto`. Collapsed textareas are one-line ellipsis. `.expanded` unwraps and JS sets `height` from `scrollHeight`. RAM `Set` of job ids and `WeakSet` of caption `File`s survive list rebuilds. No Python, no new routes.

**Tech Stack:** vanilla CSS/JS, pytest string contracts.

**Spec:** `docs/superpowers/specs/2026-11-08-flux3-row-expand-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the **worktree / repo root**. Do not commit leftover `.gitignore` or `.hf-cache`.

---

## File structure

- Modify: `src/flux3/static/style.css` — 56px | text | chevron; collapsed one-line; `.expanded`
- Modify: `src/flux3/static/app.js` — `galleryExpanded` Set, `captionExpanded` WeakSet, chevron, fit height, revised only when expanded
- Modify: `tests/test_api.py` — CSS/JS string contracts

Select-append, thumb-click Live, `_jobsSnap`, rail, Queue, HTML ids stay.

---

### Task 1: Collapsed CSS and chevron column

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/style.css`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_studio_css_background`, add:

```python
    assert "56px 1fr auto" in css
    assert "text-overflow: ellipsis" in css
    assert "white-space: nowrap" in css
    assert "li.expanded" in css
    assert ".expand" in css
```

Keep existing asserts (`56px 1fr`, `.caption-list`, `7.5rem` absent, gallery `0.75rem`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_css_background -v`

Expected: FAIL — `56px 1fr auto` / `ellipsis` / `li.expanded` missing.

- [ ] **Step 3: CSS**

In `src/flux3/static/style.css`, replace the `.caption-list` through `.gallery textarea` block with:

```css
.caption-list { list-style: none; margin: 0; padding: 0; }
.caption-list li {
  display: grid;
  grid-template-columns: 56px 1fr auto;
  gap: 0.4rem;
  margin-bottom: 0.5rem;
  align-items: start;
}
.caption-list img {
  width: 56px; height: 56px; object-fit: cover; display: block; background: #15171c;
}
.caption-list textarea {
  width: 100%; box-sizing: border-box;
  background: #0c0d10; color: #e8e6e1; border: 1px solid #2a2d33;
  font: inherit; padding: 0.3rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  resize: none; height: 1.6rem; min-height: 1.6rem;
}
.gallery li {
  display: grid;
  grid-template-columns: 56px 1fr auto;
  gap: 0.4rem;
  margin-bottom: 0.5rem;
  background: #15171c;
  border: 1px solid #2a2d33;
  padding: 0.45rem 0.55rem;
  cursor: default;
  align-items: start;
}
.gallery li.current { border-color: #c4b5a0; }
.gallery img, .gallery .slot {
  width: 56px; height: 56px; object-fit: cover; display: block; background: #15171c;
}
.gallery img { cursor: pointer; }
.gallery .texts { display: flex; flex-direction: column; gap: 0.25rem; min-width: 0; }
.gallery textarea {
  width: 100%; box-sizing: border-box;
  background: #0c0d10; color: #e8e6e1; border: 1px solid #2a2d33;
  font: inherit; font-size: 0.75rem; padding: 0.25rem;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  resize: none; height: 1.6rem; min-height: 1.6rem;
}
.gallery .expand, .caption-list .expand {
  background: none; border: 0; color: #c4b5a0; cursor: pointer;
  font-size: 0.9rem; line-height: 1; padding: 0.15rem 0.2rem;
}
.gallery li.expanded textarea, .caption-list li.expanded textarea {
  white-space: pre-wrap; overflow: auto; text-overflow: clip;
  height: auto;
}
```

Leave `.queue li` immediately above this block and `.queue button` immediately after. Do not change rail, thumbs, or Live.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_css_background -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/style.css
git commit -m "feat: collapse recent and caption rows to one line"
```

---

### Task 2: Chevron, RAM sets, fit height

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Write the failing tests**

Add in `tests/test_api.py`:

```python
def test_studio_row_expand_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "galleryExpanded" in js
    assert "captionExpanded" in js
    assert "new Set()" in js
    assert "captionExpanded = new WeakSet()" in js
    assert "stopPropagation" in js
    assert "scrollHeight" in js
    assert "aria-expanded" in js
    assert 'aria-label"' in js or "aria-label'" in js
    assert "classList.add(\"expanded\")" in js or "classList.add('expanded')" in js
    assert "caption-card" not in js
    assert "slice(0, 48)" not in js
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_row_expand_js -v`

Expected: FAIL — `galleryExpanded` missing.

- [ ] **Step 3: JS helpers and state**

In `src/flux3/static/app.js`, immediately after `const captionBusy = new WeakSet();` add:

```javascript
const galleryExpanded = new Set();
const captionExpanded = new WeakSet();
```

After `revealCaptionCol`, add:

```javascript
function appendPromptSelection(area) {
  const start = area.selectionStart;
  const end = area.selectionEnd;
  if (start === end) return;
  const span = area.value.slice(start, end);
  const promptEl = document.getElementById("prompt");
  promptEl.value = promptEl.value ? promptEl.value + "\n" + span : span;
}

function selectableArea(text) {
  const area = document.createElement("textarea");
  area.readOnly = true;
  area.value = text;
  area.addEventListener("mouseup", () => appendPromptSelection(area));
  return area;
}

function fitTextarea(area) {
  area.style.height = "auto";
  area.style.height = area.scrollHeight + "px";
}

function expandButton(expanded, onToggle) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "expand";
  btn.setAttribute("aria-expanded", expanded ? "true" : "false");
  btn.setAttribute("aria-label", expanded ? "shrink" : "expand");
  btn.textContent = expanded ? "▴" : "▾";
  btn.addEventListener("click", (event) => {
    event.stopPropagation();
    onToggle();
  });
  return btn;
}
```

- [ ] **Step 4: Caption list uses chevron**

Replace `renderCaptionList` with:

```javascript
function renderCaptionList() {
  captionList.innerHTML = "";
  refFiles.forEach((file) => {
    const text = captionCache.get(file);
    if (text === undefined) return;
    const expanded = captionExpanded.has(file);
    const li = document.createElement("li");
    if (expanded) li.classList.add("expanded");
    const img = document.createElement("img");
    img.alt = "caption ref";
    img.src = URL.createObjectURL(file);
    const area = selectableArea(text);
    li.appendChild(img);
    li.appendChild(area);
    li.appendChild(expandButton(expanded, () => {
      if (captionExpanded.has(file)) captionExpanded.delete(file);
      else captionExpanded.add(file);
      renderCaptionList();
    }));
    captionList.appendChild(li);
    if (expanded) fitTextarea(area);
  });
}
```

- [ ] **Step 5: Gallery list uses chevron; revised only when expanded**

Replace the gallery loop inside `renderLists` (from `galleryEl.innerHTML = "";` through the `for` loop) with:

```javascript
  galleryEl.innerHTML = "";
  for (const job of done) {
    const li = document.createElement("li");
    const expanded = galleryExpanded.has(job.id);
    if (job.id === currentJobId) li.classList.add("current");
    if (expanded) li.classList.add("expanded");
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
    const promptArea = selectableArea(
      job.status === "succeeded" ? promptText : promptText + " · " + job.status
    );
    texts.appendChild(promptArea);
    if (expanded && job.status === "succeeded" && job.revised_prompt) {
      texts.appendChild(selectableArea(job.revised_prompt));
    }
    li.appendChild(texts);
    li.appendChild(expandButton(expanded, () => {
      if (galleryExpanded.has(job.id)) galleryExpanded.delete(job.id);
      else galleryExpanded.add(job.id);
      renderLists(window._jobsCache || []);
    }));
    galleryEl.appendChild(li);
    if (expanded) {
      texts.querySelectorAll("textarea").forEach(fitTextarea);
    }
  }
```

Do not attach click on `li`. Do not call `openJob` from the chevron. Leave `pollJobs` / `_jobsSnap` as they are. Leave thumb `openJob` as it is.

- [ ] **Step 6: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_row_expand_js tests/test_api.py::test_studio_caption_helper_js tests/test_api.py::test_studio_recent_gallery_js tests/test_api.py::test_studio_css_background -v`

Expected: PASS

Then: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/ -q`

Expected: PASS (156 baseline + `test_studio_row_expand_js`).

- [ ] **Step 7: Commit**

```bash
git add tests/test_api.py src/flux3/static/app.js
git commit -m "feat: per-row expand chevron for recent and caption"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| Grid 56px \| text \| chevron | 1 |
| Collapsed one-line nowrap ellipsis, no resize | 1 |
| `.expanded` unwraps | 1 |
| `▾` / `▴`, `aria-expanded`, `aria-label` expand/shrink | 2 |
| `type=button`, `stopPropagation` | 2 |
| Default collapsed; mix rows | 2 (`Set` empty at start) |
| Revised hidden until expand | 2 |
| `scrollHeight` fit | 2 |
| Recent `Set` of job ids; Caption `WeakSet` of Files | 2 |
| Rebuild restores `.expanded` | 2 |
| `_jobsSnap` unchanged | 2 |
| No Python / routes / localStorage / expand-all | 1–2 |
| Select-append and thumb-click Live stay | 2 (`selectableArea`, img click) |
