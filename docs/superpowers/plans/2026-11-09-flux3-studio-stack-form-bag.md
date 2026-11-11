# Studio per-stack form bag + Show library

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Each stack keeps its own Edit/Generate field bag (localStorage) and drop-well files (this tab). Show pins a file into a cross-stack Refs/Caption library. Edit Run still sends only the drop well.

**Architecture:** One HTML form. Snapshot the DOM into `forms[old]` and the drop well into `drops[old]` before a switch; `applyForm` still binds schema (min/max, hide, drop hint); overlay `forms[new]` then restore `drops[new]`. `library[]` is memory-only and not keyed by stack. Generate still omits `model`.

**Tech Stack:** vanilla `src/flux3/static/app.js`, existing `GET /v1/models` `form`, `localStorage` (same pattern as `flux3.studio.columns.v2`), pytest source-string asserts. No JS harness. No IndexedDB.

**Spec (write during Task 1):** `docs/superpowers/specs/2026-11-09-flux3-studio-stack-form-bag-design.md`

Do not `uv sync`. Do not stop the live GPU serve unless a restart is required for static reload (user must ask). Do not change JPEG, studio columns, caption HTTP `MAX_EDIT_IMAGES`, or JobStore. Do not commit leftover `.gitignore` / `.hf-cache`. Implement in a git worktree off main.

---

## Design (approved)

### Stores (keyed unless noted)

- `forms[stackId]` — serializable: `prompt`, `steps`, `sizeChoice`, `sizeCustom`, `seed`, `lora`, `mode` (`edit`|`generate`), `negative_prompt` (only if that stack’s `form.negative_prompt !== null`), `strength` (only if `form.strength !== null`). Persist `localStorage` key `flux3.studio.forms.v1` as `{ v: 1, stacks: { "<id>": { ... } } }`.
- `drops[stackId]` — `File[]` for that stack’s drop well (edit payload). Memory only. Reload → `[]`.
- `library[]` — `File`s the user pressed **Show** on. Memory only, **not** keyed by stack. Caption lists this. Refs shows the last Show (or a Caption-thumb click). Edit Run does **not** read it.

### Switch (header select, or `/health` `model` ≠ select with no in-flight POST)

1. If `appliedStackId` is set, snapshot current DOM + `refFiles` into `forms[old]` / `drops[old]`; `saveForms()`.
2. GPU load as today (`POST /v1/stacks/load` on select change). Snapshot **before** the POST so a failed load keeps the old bag and drop well.
3. `applyForm(row.form)` — schema only: steps min/max, drop hint, hide/show Negative and Strength. Do **not** write stack defaults over a saved bag yet. Do **not** trim `library`.
4. Overlay `forms[new]` if present: visible fields only; clamp steps to `[min_steps, max_steps]`; size matching preset or custom; `setTab(saved mode)` (Generate still cannot omit size). Ignore bag negative/strength when `form` says `null`.
5. If no bag: leave the defaults `applyForm` just wrote (including XL prefilled negative).
6. Restore `drops[new]` into `refFiles` (or `[]`), trim to `max_edit_images`, `renderThumbs`. Caption still lists `library`.
7. Do not `clearRef()` on switch if `refFile` is still in `library`.

Same id while ready: no snapshot, no overlay.

### Show / Caption / Refs

- `showCaption`: after a successful caption (or cache hit), pin `file` into `library` if not already there; `renderCaptionList()` from `library`; `revealCaptionCol()`; keep `showRef` as today (viewer).
- Removing a drop-well thumb does **not** remove the library pin.
- Caption selectable text still appends to the **active** stack’s prompt.
- Reload: restore `forms` from localStorage; `drops` and `library` empty; Refs hidden until the next Show.

### Non-goals

- Per-job `model` on generate/edit
- Two live stacks / two DiTs
- IndexedDB / persisting Files
- Extra thumbs strip in Refs
- Schema-rendered controls / per-family HTML
- Changing JobStore, JPEG, studio columns, caption HTTP cap (10)

---

## File structure

- Create: `docs/superpowers/specs/2026-11-09-flux3-studio-stack-form-bag-design.md`
- Modify: `src/flux3/static/app.js` — snapshot, overlay, library, Caption from library
- Modify: `tests/test_api.py` — source-string asserts
- Modify: `README.md` — one sentence: studio remembers per-stack form in this browser; Show pins into Refs/Caption across stacks

---

### Task 1: Spec + failing JS source tests

**Files:**
- Create: `docs/superpowers/specs/2026-11-09-flux3-studio-stack-form-bag-design.md`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the spec**

Copy the **Design (approved)** section above into `docs/superpowers/specs/2026-11-09-flux3-studio-stack-form-bag-design.md`. Title: `# flux3 studio per-stack form bag`. Note that it extends `2026-11-09-flux3-studio-stack-switcher-design.md`: `applyForm` still binds schema; overlay restores a bag instead of always snapping to defaults. Show library is new.

- [ ] **Step 2: Write the failing tests**

In `tests/test_api.py`, add:

```python
def test_studio_per_stack_form_bag_js():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "flux3.studio.forms.v1" in js
    assert "function snapshotStack" in js
    assert "function overlayForm" in js
    assert "function pinLibrary" in js
    assert "library" in js
    assert "drops[" in js or "drops =" in js
```

Keep `test_studio_stack_switcher_js` as-is (`applyForm`, `/v1/stacks/load`, generate omits model).

- [ ] **Step 3: Run tests to verify they fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_per_stack_form_bag_js -v
```

Expected: FAIL (no `snapshotStack` / `flux3.studio.forms.v1` in `app.js`).

- [ ] **Step 4: Commit spec + failing test**

```bash
git add docs/superpowers/specs/2026-11-09-flux3-studio-stack-form-bag-design.md tests/test_api.py
git commit -m "test: studio per-stack form bag source asserts"
```

(If the spec-only commit is cleaner, two commits are fine: spec first, then the failing test.)

---

### Task 2: Snapshot, overlay, localStorage, per-stack drops

**Files:**
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Add stores and helpers after `stackForm` / `appliedStackId`**

```javascript
const FORMS_KEY = "flux3.studio.forms.v1";
let forms = loadForms();
let drops = {};
let library = [];

function loadForms() {
  try {
    const raw = JSON.parse(localStorage.getItem(FORMS_KEY) || "null");
    if (!raw || raw.v !== 1 || !raw.stacks || typeof raw.stacks !== "object") return {};
    return raw.stacks;
  } catch {
    return {};
  }
}

function saveForms() {
  try {
    localStorage.setItem(FORMS_KEY, JSON.stringify({ v: 1, stacks: forms }));
  } catch {
    /* quota */
  }
}

function snapshotStack(id) {
  if (!id) return;
  const bag = {
    prompt: document.getElementById("prompt").value,
    steps: document.getElementById("steps").value,
    sizeChoice: sizeChoice,
    sizeCustom: sizeCustom.value,
    seed: document.getElementById("seed").value,
    lora: document.getElementById("lora").value,
    mode: mode,
  };
  if (!negativeWrap.hidden) bag.negative_prompt = negativeEl.value;
  if (stackForm.strength !== null) bag.strength = strengthEl.value;
  forms[id] = bag;
  drops[id] = refFiles.slice();
  saveForms();
}

function overlayForm(bag, form) {
  if (!bag) return;
  document.getElementById("prompt").value = bag.prompt || "";
  const stepsEl = document.getElementById("steps");
  let steps = Number(bag.steps);
  if (!Number.isFinite(steps)) steps = form.default_steps;
  steps = Math.min(form.max_steps, Math.max(form.min_steps, steps));
  stepsEl.value = String(steps);
  const choice = bag.sizeChoice || form.default_size;
  const preset = sizePresets.querySelector('[data-size="' + choice + '"]');
  if (preset && choice !== "custom") {
    setSizeChoice(choice);
  } else {
    setSizeChoice("custom");
    sizeCustom.value = bag.sizeCustom || form.default_size;
  }
  document.getElementById("seed").value = bag.seed || "";
  document.getElementById("lora").value = bag.lora || "";
  setTab(bag.mode === "generate" ? "generate" : "edit");
  if (form.negative_prompt !== null && Object.prototype.hasOwnProperty.call(bag, "negative_prompt")) {
    negativeEl.value = bag.negative_prompt;
  }
  if (form.strength !== null && Object.prototype.hasOwnProperty.call(bag, "strength")) {
    strengthEl.value = bag.strength;
  }
}

function restoreDrops(id, form) {
  refFiles = (drops[id] || []).slice();
  const cap = form.max_edit_images;
  while (refFiles.length > cap) refFiles.pop();
  if (refFile && !library.includes(refFile) && !refFiles.includes(refFile)) clearRef();
  renderThumbs();
}
```

- [ ] **Step 2: Make `applyForm` schema-only, then overlay**

Keep min/max, drop hint, hide/show negative/strength. **Remove** the `while (refFiles.length > cap)` trim from `applyForm` (drops restore does that). **Remove** writing `negativeEl.value = form.negative_prompt` / strength default when a bag will overlay — still write those defaults here so a first visit (no bag) prefills.

After schema, callers must:

```javascript
applyForm(row.form);
overlayForm(forms[row.id], row.form);
restoreDrops(row.id, row.form);
appliedStackId = row.id;
```

- [ ] **Step 3: Snapshot before switch**

`applyLoadedStack`: if `appliedStackId` and `row.id !== appliedStackId`, `snapshotStack(appliedStackId)` **before** apply/overlay. Today it returns early when `row.id === appliedStackId` — keep that (no snapshot).

Header `change`: `snapshotStack(appliedStackId)` **before** POST. On `!res.ok` / catch with `!switched`: revert select, do not overlay. On 200: applyForm + overlayForm + restoreDrops for the new id.

`pollHealth` CLI path (`model !== stackEl.value && !switchInFlight`): `applyLoadedStack` already snapshots when the id changes.

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_stack.py -v
```

Expected: `test_studio_per_stack_form_bag_js` still fails until Task 3 adds `pinLibrary` (or add a stub `function pinLibrary` in this task if you want this commit green). Prefer implementing `pinLibrary` in Task 3; keep this commit compiling (no syntax errors). If the new test is already in the tree, add an empty `function pinLibrary(file) { if (library.indexOf(file) < 0) library.push(file); }` here so pytest is green, then Task 3 wires Show/Caption.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/app.js
git commit -m "feat: snapshot studio form per stack"
```

---

### Task 3: Show library; Caption lists library

**Files:**
- Modify: `src/flux3/static/app.js`

- [ ] **Step 1: Pin on Show; Caption from library**

```javascript
function pinLibrary(file) {
  if (library.indexOf(file) < 0) library.push(file);
}

function renderCaptionList() {
  captionList.innerHTML = "";
  library.forEach((file) => {
    const text = captionCache.get(file);
    if (text === undefined) return;
    // ... same DOM as today, img click -> showRef(file)
  });
}
```

In `showCaption`, on cache hit **and** after a successful fetch (when `refFiles.includes(file)` still holds for a live drop, **or** always pin even if later removed — pin as soon as caption succeeds):

```javascript
    captionCache.set(file, text);
    pinLibrary(file);
    renderCaptionList();
    revealCaptionCol();
    showRef(file);
```

Cache-hit path: `pinLibrary(file); renderCaptionList(); revealCaptionCol(); showRef(file);` (today cache-hit does not call `showRef` — **do** call `showRef` so Refs stays the Show viewer).

Drop-well `×`: `captionCache.delete` **remove**. Keep `if (refFile === file) clearRef()` only when `library.indexOf(file) < 0`. Do not `library.splice`.

`applyForm` / switch: do not `clearRef()` if `library.includes(refFile)`.

- [ ] **Step 2: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_per_stack_form_bag_js tests/test_api.py::test_studio_stack_switcher_js tests/test_api.py::test_ui_js_polls_jobs -v
```

Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add src/flux3/static/app.js tests/test_api.py
git commit -m "feat: pin Show into Refs library across stacks"
```

---

### Task 4: README + browser check

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Studio sentence**

After the existing header-stack / form-follows-stack sentence, add:

```
Studio remembers each stack's prompt, steps, size, seed, LoRA, tab, and negative/strength in this browser (`localStorage`). Dropped edit images stay per stack in this tab only. Show pins a file into Refs/Caption across stacks; Edit Run still sends the drop well.
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: per-stack studio form and Show library"
```

- [ ] **Step 3: Browser-check against live serve** (restart serve only if the user asks — static files load on refresh if uvicorn already serves from disk; this repo serves `static/` live, so a hard refresh is enough)

1. XL loaded: type a prompt, 8 steps, drop 1 image, Show it (Caption + Refs fill).
2. Switch to Klein: prompt/steps snap to Klein bag or defaults; drop well empty or Klein’s; Refs/Caption still show the shown file.
3. Switch back to XL: prompt and drop well restored; library still there.
4. Reload: XL fields restored from localStorage; drop well empty; Refs empty until Show.

---

## Coverage

| Requirement | Task |
|---|---|
| Per-stack form bag + localStorage | 2 |
| Overlay after schema, first visit defaults | 2 |
| Snapshot before POST; failed load leaves form | 2 |
| CLI health sync snapshots | 2 |
| Per-stack drops, trim to cap | 2 |
| Show library, Caption from library | 3 |
| Edit Run = drop well | unchanged submit |
| Reload drops/library empty | 2+3 (no persist) |
| Spec + tests + README | 1, 4 |
