# Studio Columns Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Studio becomes a 36px icon rail plus four equal-width panes; toggle off hides a pane; toggle on docks it last.

**Architecture:** HTML splits `#rail` + `#studio-cols` with `#col-edit` `#col-queue` `#col-recent` `#col-live`. JS keeps `visibleCols` in `localStorage` (`flux3.studio.columns`), reorders DOM, and sets `hidden` on off panes. CSS is `36px 1fr` then inner `1fr` tracks. No new HTTP.

**Tech Stack:** Vanilla HTML/CSS/JS, pytest string contracts, FakeEngine.

**Spec:** `docs/superpowers/specs/2026-11-07-flux3-studio-columns-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the repo root.

---

## File structure

- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

---

### Task 1: Markup and CSS

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_root_serves_html_ui`, add after the caption-card asserts:

```python
    assert 'id="rail"' in body
    assert 'id="studio-cols"' in body
    assert 'id="col-live"' in body
    assert 'id="col-edit"' in body
    assert 'id="col-queue"' in body
    assert 'id="col-recent"' in body
    assert 'title="Live"' in body
    assert 'title="Edit"' in body
    assert 'title="Queue"' in body
    assert 'title="Recent"' in body
    rail = body[body.find('id="rail"') : body.find('id="studio-cols"')]
    assert rail.find('title="Live"') < rail.find('title="Edit"') < rail.find('title="Queue"') < rail.find('title="Recent"')
    cols = body[body.find('id="studio-cols"') : body.find('id="caption-card"')]
    assert cols.find('id="col-edit"') < cols.find('id="col-queue"') < cols.find('id="col-recent"') < cols.find('id="col-live"')
```

In `test_studio_css_background`, add:

```python
    assert "grid-template-columns: 36px 1fr" in css
    assert ".studio-cols" in css
    assert "1fr" in css.split(".studio-cols")[1].split("}")[0]
    assert "@media (max-width: 799px)" not in css
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: FAIL — `#rail` missing.

- [ ] **Step 3: Write markup and CSS**

Replace `<main class="studio">` … `</main>` in `src/flux3/static/index.html` with:

```html
  <main class="studio">
    <nav id="rail" class="rail" aria-label="columns">
      <button type="button" data-col="live" title="Live" aria-label="Live" class="on">
        <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.5"/><path d="M21 16l-5-5-8 8"/></svg>
      </button>
      <button type="button" data-col="edit" title="Edit" aria-label="Edit" class="on">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4 12.5-12.5z"/></svg>
      </button>
      <button type="button" data-col="queue" title="Queue" aria-label="Queue" class="on">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/></svg>
      </button>
      <button type="button" data-col="recent" title="Recent" aria-label="Recent" class="on">
        <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>
      </button>
    </nav>
    <div id="studio-cols" class="studio-cols">
      <section id="col-edit">
        <nav>
          <button type="button" id="tab-edit" class="tab active" data-tab="edit">Edit</button>
          <button type="button" id="tab-generate" class="tab" data-tab="generate">Generate</button>
        </nav>
        <form id="form">
          <label>Prompt
            <textarea id="prompt" name="prompt" rows="4" required></textarea>
          </label>
          <div id="edit-files">
            <div id="drop" class="drop" tabindex="0">
              Drop 1–10 images or click
              <input id="images" type="file" accept="image/*" multiple hidden>
            </div>
            <div id="thumbs" class="thumbs"></div>
          </div>
          <label>Size
            <select id="size-preset">
              <option value="1024x1024">1024x1024</option>
              <option value="2048x2048">2048x2048</option>
              <option value="custom">custom</option>
              <option value="" id="size-omit" selected>omit (edit: first image)</option>
            </select>
            <input id="size-custom" type="text" placeholder="WxH" class="hidden">
          </label>
          <label>Steps
            <input id="steps" type="number" min="4" max="16" value="16">
          </label>
          <label>Seed
            <input id="seed" type="number" placeholder="omit">
          </label>
          <label>LoRA
            <input id="lora" type="text" placeholder="name or name:0.8, comma-separated">
          </label>
          <button type="submit" id="submit">Run</button>
        </form>
        <p id="status" class="status" hidden></p>
        <p id="error" class="error" hidden></p>
      </section>
      <section id="col-queue">
        <h2>Queue</h2>
        <ul id="queue" class="queue"></ul>
      </section>
      <section id="col-recent">
        <h2>Recent</h2>
        <ul id="gallery" class="gallery"></ul>
      </section>
      <section id="col-live">
        <figure id="result" hidden>
          <img id="result-img" alt="result">
          <figcaption id="revised"></figcaption>
          <a id="download-jpeg">download jpg</a>
          <a id="download-png">png</a>
        </figure>
      </section>
    </div>
  </main>
```

Keep header, caption-card, and script as they are.

In `src/flux3/static/style.css`, **replace** the existing `.studio` block and the `@media (max-width: 799px)` rule with:

```css
.studio {
  display: grid;
  grid-template-columns: 36px 1fr;
  gap: 0.75rem;
  align-items: start;
  min-width: 56rem;
}
.rail {
  display: flex;
  flex-direction: column;
  gap: 4px;
  background: #111318;
  border: 1px solid #2a2d33;
  border-radius: 4px;
  padding: 4px;
}
.rail button {
  display: flex; align-items: center; justify-content: center;
  width: 100%; height: 32px; border: 0; border-radius: 3px;
  background: transparent; color: #9aa0a8; cursor: pointer; padding: 0;
}
.rail button.on { background: #1e2128; color: #c4b5a0; }
.rail svg {
  width: 16px; height: 16px; stroke: currentColor; fill: none;
  stroke-width: 1.7; stroke-linecap: round; stroke-linejoin: round;
}
.studio-cols {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr 1fr;
  gap: 0.75rem;
  min-width: 0;
}
.studio-cols > section {
  min-width: 0;
  background: #15171c;
  border: 1px solid #2a2d33;
  padding: 0.6rem;
  overflow: auto;
  max-height: calc(100vh - 6rem);
}
#col-live #result { margin: 0; }
#col-live img { max-width: 100%; height: auto; display: block; }
```

Do not leave the old two-column `minmax(260px, 38%) 1fr` studio rule.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/index.html src/flux3/static/style.css
git commit -m "feat: studio rail and four column markup"
```

---

### Task 2: Toggle, dock last, persist

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Write the failing test**

After `test_studio_caption_helper_js` in `tests/test_api.py`, add:

```python
def test_studio_column_rail_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "flux3.studio.columns" in js
    assert '["edit","queue","recent","live"]' in js
    assert "visibleCols" in js
    assert "splice" in js
    assert "push" in js
    assert "length === 1" in js or "length == 1" in js
    assert 'gridTemplateColumns' in js
    assert '"1fr"' in js
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_column_rail_js -v`

Expected: FAIL — `flux3.studio.columns` missing from `app.js`.

- [ ] **Step 3: Write JS**

In `src/flux3/static/app.js`, after `const galleryEl = document.getElementById("gallery");`, add:

```javascript
const rail = document.getElementById("rail");
const studioCols = document.getElementById("studio-cols");
const COL_IDS = ["edit", "queue", "recent", "live"];
const DEFAULT_COLS = ["edit", "queue", "recent", "live"];
const COLS_KEY = "flux3.studio.columns";

function loadCols() {
  try {
    const raw = JSON.parse(localStorage.getItem(COLS_KEY) || "null");
    if (!Array.isArray(raw) || raw.length === 0) return DEFAULT_COLS.slice();
    const seen = {};
    const out = [];
    raw.forEach((id) => {
      if (COL_IDS.indexOf(id) >= 0 && !seen[id]) {
        seen[id] = true;
        out.push(id);
      }
    });
    return out.length ? out : DEFAULT_COLS.slice();
  } catch (err) {
    return DEFAULT_COLS.slice();
  }
}

let visibleCols = loadCols();

function applyCols() {
  localStorage.setItem(COLS_KEY, JSON.stringify(visibleCols));
  COL_IDS.forEach((id) => {
    const el = document.getElementById("col-" + id);
    el.hidden = visibleCols.indexOf(id) < 0;
  });
  visibleCols.forEach((id) => {
    studioCols.appendChild(document.getElementById("col-" + id));
  });
  studioCols.style.gridTemplateColumns = visibleCols.map(() => "1fr").join(" ");
  Array.from(rail.querySelectorAll("[data-col]")).forEach((btn) => {
    btn.classList.toggle("on", visibleCols.indexOf(btn.getAttribute("data-col")) >= 0);
  });
}

rail.addEventListener("click", (event) => {
  const btn = event.target.closest("[data-col]");
  if (!btn) return;
  const id = btn.getAttribute("data-col");
  const idx = visibleCols.indexOf(id);
  if (idx >= 0) {
    if (visibleCols.length === 1) return;
    visibleCols.splice(idx, 1);
  } else {
    visibleCols.push(id);
  }
  applyCols();
});

applyCols();
```

Do not change caption helper, jobs polling, or form submit.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/static/app.js
git commit -m "feat: rail toggles studio columns, docks last"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `#rail` icons Live, Edit, Queue, Recent (picture, pencil, list, clock) | 1 |
| `#col-*` default DOM order Edit Queue Recent Live | 1 |
| `.studio` 36px + 1fr; `.studio-cols` 1fr; no 799px stack | 1 |
| `localStorage` `flux3.studio.columns` | 2 |
| Toggle off removes; on appends last; last pane no-op | 2 |
| Equal `1fr` tracks for visible panes | 2 |
| Caption helper / jobs API | unchanged |
