# Studio Stack Switcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Studio header `<select>` switches the live GPU stack; the Edit form binds to that stack’s `form` object from `GET /v1/models`.

**Architecture:** `stack_form(stack)` publishes limits plus `negative_prompt` / `strength` (`null` on Klein). Studio fetches models, POSTs `/v1/stacks/load`, polls `/health`, and applies the chosen row’s `form`. Generate still omits `model`. One live stack.

**Tech Stack:** FastAPI, vanilla `src/flux3/static/{index.html,style.css,app.js}`, pytest, FakeEngine. No JS test harness beyond existing source-string asserts.

**Spec:** `docs/superpowers/specs/2026-11-09-flux3-studio-stack-switcher-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Do not change JPEG, studio columns, or caption `MAX_EDIT_IMAGES`. CLI `--size` default stays `1024x1024`. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the worktree / repo root. Do not commit leftover `.gitignore` or `.hf-cache`. Implement in a git worktree off main, not on main.

---

## File structure

- Modify: `src/flux3/stack.py` — `stack_form(stack) -> dict`
- Modify: `src/flux3/api.py` — each `GET /v1/models` row includes `"form"`
- Modify: `src/flux3/static/index.html` — header `<select id="stack">`; drop hint span; Negative and Strength wraps
- Modify: `src/flux3/static/style.css` — header-right cluster; `#stack`
- Modify: `src/flux3/static/app.js` — fetch models, switch, applyForm, health without model id, request fields
- Modify: `README.md` — studio header switcher
- Test: `tests/test_stack.py`, `tests/test_api.py`

---

### Task 1: `stack_form` and `GET /v1/models`

**Files:**
- Modify: `src/flux3/stack.py`
- Modify: `src/flux3/api.py`
- Modify: `tests/test_stack.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_stack.py` (extend the existing import of `stack_form`):

```python
from flux3.stack import _load_stack_file, list_stacks, load_stack, stack_form, stacks_dir
```

Add:

```python
def test_stack_form_klein_nulls_unsupported_fields():
    form = stack_form(load_stack("flux-3-klein"))
    assert form == {
        "min_steps": 4,
        "max_steps": 16,
        "default_steps": 16,
        "default_size": "1024x1024",
        "max_edit_images": 10,
        "negative_prompt": None,
        "strength": None,
    }


def test_stack_form_sdxl_uses_stack_limits_and_negative():
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    form = stack_form(stack)
    assert form == {
        "min_steps": 8,
        "max_steps": 12,
        "default_steps": 8,
        "default_size": "1024x1024",
        "max_edit_images": 1,
        "negative_prompt": stack.sd.negative_prompt,
        "strength": 0.75,
    }
    assert "worst quality" in form["negative_prompt"]
```

In `tests/test_api.py`, extend `test_models_lists_every_stack_with_loaded_flag` so every row has `form` with the seven keys. Add:

```python
def test_models_form_follows_each_stack():
    body = TestClient(create_app(FakeEngine())).get("/v1/models").json()
    klein = next(row for row in body["data"] if row["id"] == "flux-3-klein")
    xl = next(row for row in body["data"] if row["id"] == "cyberrealistic-xl-v10-dmd2")
    assert klein["form"] == {
        "min_steps": 4,
        "max_steps": 16,
        "default_steps": 16,
        "default_size": "1024x1024",
        "max_edit_images": 10,
        "negative_prompt": None,
        "strength": None,
    }
    assert xl["form"]["min_steps"] == 8
    assert xl["form"]["max_steps"] == 12
    assert xl["form"]["default_steps"] == 8
    assert xl["form"]["default_size"] == "1024x1024"
    assert xl["form"]["max_edit_images"] == 1
    assert xl["form"]["strength"] == 0.75
    assert "worst quality" in xl["form"]["negative_prompt"]
```

In `test_models_lists_every_stack_with_loaded_flag`, inside the `for row in body["data"]` loop, add:

```python
        form = row["form"]
        assert set(form) == {
            "min_steps",
            "max_steps",
            "default_steps",
            "default_size",
            "max_edit_images",
            "negative_prompt",
            "strength",
        }
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py::test_stack_form_klein_nulls_unsupported_fields tests/test_stack.py::test_stack_form_sdxl_uses_stack_limits_and_negative tests/test_api.py::test_models_form_follows_each_stack tests/test_api.py::test_models_lists_every_stack_with_loaded_flag -v
```

Expected: FAIL (`stack_form` is not exported; models rows have no `form`).

- [ ] **Step 3: Implement `stack_form` and publish it on models**

In `src/flux3/stack.py`, after the `Stack` dataclass:

```python
def stack_form(stack: Stack) -> dict:
    supported = stack.family != "klein"
    return {
        "min_steps": stack.limits.min_steps,
        "max_steps": stack.limits.max_steps,
        "default_steps": stack.limits.default_steps,
        "default_size": stack.limits.default_size,
        "max_edit_images": stack.limits.max_edit_images,
        "negative_prompt": stack.sd.negative_prompt if supported else None,
        "strength": 0.75 if supported else None,
    }
```

In `src/flux3/api.py`, change the stack import to:

```python
from flux3.stack import list_stacks, load_stack, stack_form
```

And add `"form": stack_form(stack),` to each models row next to `"family": stack.family`.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py tests/test_api.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/stack.py src/flux3/api.py tests/test_stack.py tests/test_api.py
git commit -m "feat: publish stack form on GET /v1/models"
```

---

### Task 2: Header select and form fields in HTML/CSS

**Files:**
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing HTML/CSS tests**

In `test_root_serves_html_ui` (`tests/test_api.py`), after the existing asserts, add:

```python
    assert 'id="stack"' in body
    assert "<select" in body
    header = body[body.find("<header>") : body.find("</header>")]
    assert header.find('id="stack"') < header.find('id="health"')
    assert 'id="negative-wrap"' in body
    assert 'id="negative"' in body
    assert 'id="strength-wrap"' in body
    assert 'id="strength"' in body
    assert 'id="drop-hint"' in body
```

In `test_studio_css_background`, add:

```python
    assert ".header-right" in css
    assert "#stack" in css
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v
```

Expected: FAIL (no `#stack` / `.header-right`).

- [ ] **Step 3: Add the markup and CSS**

Replace the header in `src/flux3/static/index.html` with:

```html
  <header>
    <h1>flux3</h1>
    <div class="header-right">
      <select id="stack" aria-label="stack"></select>
      <span id="health" class="health down">down</span>
    </div>
  </header>
```

Replace the drop well inner HTML with:

```html
            <div id="drop" class="drop" tabindex="0">
              <span id="drop-hint">Drop 1–10 images or click</span>
              <input id="images" type="file" accept="image/*" multiple hidden>
            </div>
```

Insert Negative and Strength before the Run button (after the LoRA label):

```html
          <label id="negative-wrap" hidden>Negative
            <textarea id="negative" name="negative" rows="3"></textarea>
          </label>
          <label id="strength-wrap" hidden>Strength
            <input id="strength" type="number" min="0" max="1" step="0.01" value="0.75">
          </label>
```

In `src/flux3/static/style.css`, change `header` `align-items: baseline` to `align-items: center`, and add after the `header` rule:

```css
.header-right {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  min-width: 0;
}
#stack {
  font-size: 0.75rem;
  max-width: 22rem;
}
```

(`input, textarea, select` already styles the control.)

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_studio_css_background -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/index.html src/flux3/static/style.css tests/test_api.py
git commit -m "feat: studio header stack select and stack form fields"
```

---

### Task 3: Bind studio JS to `form` and switch

**Files:**
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing JS source tests**

Add to `tests/test_api.py`:

```python
def test_studio_stack_switcher_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert 'getElementById("stack")' in js
    assert "/v1/models" in js
    assert "/v1/stacks/load" in js
    assert "applyForm" in js
    assert "switchInFlight" in js
    assert "negative_prompt" in js
    assert "max_edit_images" in js
    assert "default_size" in js
    assert "drop-hint" in js
    assert 'healthEl.textContent = "ok"' in js
    assert '" · " + json.model' not in js
    assert 'healthEl.textContent = "ok" + model' not in js
    assert 'model: "flux-3-klein"' not in js
    assert "setHealthPoll" in js
    assert "json.model" in js
```

Keep `test_ui_js_polls_jobs` asserting the generate body still omits a pinned Klein `model`.

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_stack_switcher_js -v
```

Expected: FAIL (no `applyForm` / `/v1/stacks/load` in `app.js`).

- [ ] **Step 3: Implement the JS**

In `src/flux3/static/app.js`:

After `const healthEl = document.getElementById("health");` add:

```javascript
const stackEl = document.getElementById("stack");
const dropHint = document.getElementById("drop-hint");
const negativeWrap = document.getElementById("negative-wrap");
const negativeEl = document.getElementById("negative");
const strengthWrap = document.getElementById("strength-wrap");
const strengthEl = document.getElementById("strength");
```

After `let refFiles = [];` add:

```javascript
let stackForm = {
  min_steps: 4,
  max_steps: 16,
  default_steps: 16,
  default_size: "1024x1024",
  max_edit_images: 10,
  negative_prompt: null,
  strength: null,
};
let appliedStackId = "";
let switchInFlight = false;
let healthOk = false;
let healthTimer = null;
```

Replace `setTab` so generate omit snaps to `stackForm.default_size` and strength visibility follows the stack:

```javascript
function setTab(next) {
  mode = next;
  tabGenerate.classList.toggle("active", mode === "generate");
  tabEdit.classList.toggle("active", mode === "edit");
  editFiles.classList.toggle("hidden", mode !== "edit");
  const omitBtn = sizePresets.querySelector('[data-size=""]');
  omitBtn.disabled = mode !== "edit";
  if (mode === "generate" && sizeChoice === "") {
    setSizeChoice(stackForm.default_size);
  }
  strengthWrap.hidden = stackForm.strength === null || mode !== "edit";
}
```

Replace `pollHealth` and the `pollHealth(); setInterval(pollHealth, 5000);` calls with:

```javascript
function setRunEnabled() {
  submit.disabled = !healthOk || switchInFlight;
}

function setHealthPoll(ms) {
  if (healthTimer) clearInterval(healthTimer);
  healthTimer = setInterval(pollHealth, ms);
}

async function pollHealth() {
  try {
    const res = await fetch("/health");
    const json = await res.json().catch(() => null);
    if (res.status === 200) {
      healthEl.textContent = "ok";
      healthEl.className = "health ok";
      healthOk = true;
      const model = json && json.model;
      if (model && model !== stackEl.value && !switchInFlight) {
        await applyLoadedStack();
      }
    } else {
      healthEl.textContent = "loading";
      healthEl.className = "health loading";
      healthOk = false;
    }
  } catch {
    healthEl.textContent = "down";
    healthEl.className = "health down";
    healthOk = false;
  }
  setRunEnabled();
}
```

After `addFiles` (the `refFiles.length >= 10` check must use the stack cap), replace that function with:

```javascript
function addFiles(list) {
  const incoming = Array.from(list || []);
  const cap = stackForm.max_edit_images;
  for (const file of incoming) {
    if (!isImageFile(file)) continue;
    if (refFiles.length >= cap) break;
    refFiles.push(file);
  }
  renderThumbs();
}
```

Add these functions immediately after `addFiles` (that function is after `renderCaptionList`, `renderThumbs`, and `clearRef`):

```javascript
function applyForm(form) {
  stackForm = form;
  const stepsEl = document.getElementById("steps");
  stepsEl.min = String(form.min_steps);
  stepsEl.max = String(form.max_steps);
  stepsEl.value = String(form.default_steps);
  const preset = sizePresets.querySelector('[data-size="' + form.default_size + '"]');
  if (preset) {
    setSizeChoice(form.default_size);
  } else {
    setSizeChoice("custom");
    sizeCustom.value = form.default_size;
  }
  const cap = form.max_edit_images;
  dropHint.textContent = cap === 1 ? "Drop 1 image or click" : "Drop 1–" + cap + " images or click";
  while (refFiles.length > cap) {
    const file = refFiles.pop();
    captionCache.delete(file);
    if (refFile === file) clearRef();
  }
  renderThumbs();
  renderCaptionList();
  if (form.negative_prompt === null) {
    negativeWrap.hidden = true;
    negativeEl.value = "";
  } else {
    negativeWrap.hidden = false;
    negativeEl.value = form.negative_prompt;
  }
  if (form.strength === null) {
    strengthWrap.hidden = true;
  } else {
    strengthEl.value = String(form.strength);
    strengthWrap.hidden = mode !== "edit";
  }
}

async function fetchModels() {
  const res = await fetch("/v1/models");
  const json = await res.json().catch(() => null);
  if (!res.ok || !json || !Array.isArray(json.data)) return null;
  return json.data;
}

function fillStacks(rows) {
  stackEl.innerHTML = "";
  rows.forEach((row) => {
    const opt = document.createElement("option");
    opt.value = row.id;
    opt.textContent = row.id;
    stackEl.appendChild(opt);
  });
  const loaded = rows.find((row) => row.loaded);
  if (loaded) stackEl.value = loaded.id;
  return loaded || rows[0];
}

async function applyLoadedStack() {
  const rows = await fetchModels();
  if (!rows || !rows.length) return;
  const row = fillStacks(rows);
  if (!row || !row.form) return;
  applyForm(row.form);
  appliedStackId = row.id;
}

stackEl.addEventListener("change", async () => {
  const id = stackEl.value;
  if (!id || id === appliedStackId) return;
  switchInFlight = true;
  stackEl.disabled = true;
  setRunEnabled();
  setHealthPoll(1000);
  try {
    const res = await fetch("/v1/stacks/load", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: id }),
    });
    const json = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = json && json.error && json.error.message ? json.error.message : res.statusText;
      showError(msg);
      stackEl.value = appliedStackId;
      return;
    }
    hideError();
    const rows = await fetchModels();
    if (rows && rows.length) {
      const row = fillStacks(rows);
      if (row && row.form) {
        applyForm(row.form);
        appliedStackId = row.id;
      }
    }
  } catch (err) {
    showError(String(err && err.message ? err.message : err));
    stackEl.value = appliedStackId;
  } finally {
    switchInFlight = false;
    stackEl.disabled = false;
    setHealthPoll(5000);
    await pollHealth();
  }
});
```

At the old `pollHealth(); setInterval(pollHealth, 5000);` site, call:

```javascript
pollHealth();
setHealthPoll(5000);
applyLoadedStack();
```

`showError` / `hideError` / `applyLoadedStack` are function declarations (hoisted). Keep `setRunEnabled`, `setHealthPoll`, and `pollHealth` in place of the current health poll. Keep `applyForm` through the `change` listener after `addFiles`.

In the submit handler, replace the hardcoded `refFiles.length > 10` check with:

```javascript
    if (refFiles.length > stackForm.max_edit_images) {
      showError("at most " + stackForm.max_edit_images + " images");
      return;
    }
```

Add negative/strength to the generate JSON body:

```javascript
      if (!negativeWrap.hidden) body.negative_prompt = negativeEl.value;
```

And to the edit `FormData`:

```javascript
      if (!negativeWrap.hidden) data.append("negative_prompt", negativeEl.value);
      if (!strengthWrap.hidden) data.append("strength", strengthEl.value);
```

In the submit `finally` block, replace `submit.disabled = false;` with `setRunEnabled();`.

- [ ] **Step 4: Run tests to verify they pass**

Run:

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_stack.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/app.js tests/test_api.py
git commit -m "feat: studio switch live stack and bind form"
```

---

### Task 4: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Update the studio sentence**

The line that currently says `Browser studio on the same port: ...` — extend it so it mentions the header stack select.

Replace:

```
Browser studio on the same port: `http://<tailscale-ip>:3333/` (Edit tab default; generate/edit; live queue and recent results; JPEG preview with a PNG link). Restart serve after pulling so static files reload.
```

with:

```
Browser studio on the same port: `http://<tailscale-ip>:3333/` (header stack select; Edit tab default; generate/edit; live queue and recent results; JPEG preview with a PNG link). The form follows the loaded stack (`GET /v1/models` `form`: steps, size, edit-image cap, negative, strength). Restart serve after pulling so static files reload.
```

Also extend the API sentence `GET /v1/models` lists stacks with `family` (`klein` or `sdxl`) and `loaded`. to: lists stacks with `family`, `loaded`, and `form`.

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: studio header stack switcher"
```

---

After Task 3/4, browser-check against the live serve (do not restart unless asked): XL already loaded → form shows 8 steps, 1-image drop, Negative, Strength on Edit; switch to Klein → those fields hide, steps 16, size 1024x1024; switch back; Run generate; 503 still shows “model is still loading.”
