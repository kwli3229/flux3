# flux3 studio UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split Edit-default studio at `GET /` plus `GET /v1/jobs` metadata list for queue and gallery.

**Architecture:** `JobStore.list_jobs` / `to_list_item` (prompt on, `result` always null). FastAPI `GET /v1/jobs` before `GET /v1/jobs/{id}`. Vanilla `src/flux3/static/{index.html,style.css,app.js}`: split layout, drag-drop refs, poll list, Cancel, click-to-load PNG.

**Tech Stack:** Python 3.12, FastAPI, existing JobStore, vanilla HTML/CSS/JS, pytest TestClient.

**Spec:** `docs/superpowers/specs/2026-11-06-flux3-studio-ui-design.md`

Implement on a git worktree of `main`. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the worktree. Do not `uv sync`. Do not stop the live GPU serve.

---

## File structure

- Modify: `src/flux3/jobs.py` — `list_jobs`, `to_list_item`
- Modify: `src/flux3/api.py` — `GET /v1/jobs`
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/style.css`
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_jobs.py`, `tests/test_api.py`, `tests/test_start_sh.py`
- Modify: `start.sh`, `README.md`

---

### Task 1: JobStore list (metadata, newest first)

**Files:**
- Modify: `src/flux3/jobs.py`
- Modify: `tests/test_jobs.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_jobs.py` (imports already at top):

```python
def test_list_jobs_newest_first_no_result_bytes():
    now = [1000.0]
    seq = {"n": 0}

    def ids() -> str:
        seq["n"] += 1
        return f"job_{seq['n']}"

    store = JobStore(id_factory=ids, time_fn=lambda: now[0])
    store.enqueue(
        kind="generate",
        prompt="old",
        width=64,
        height=64,
        seed=None,
        steps=16,
        loras=(),
    )
    now[0] = 1001.0
    store.enqueue(
        kind="edit",
        prompt="new",
        width=None,
        height=None,
        seed=None,
        steps=16,
        loras=(),
        images=[Image.new("RGB", (4, 4), (1, 2, 3))],
    )
    items = [store.to_list_item(j) for j in store.list_jobs()]
    assert [i["prompt"] for i in items] == ["new", "old"]
    assert items[0]["id"] == "job_2"
    assert items[0]["kind"] == "edit"
    assert items[0]["result"] is None
    assert items[0]["error"] is None
    assert "b64_json" not in str(items)
    assert items[1]["queue_position"] == 0
    assert items[0]["queue_position"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py::test_list_jobs_newest_first_no_result_bytes -v`

Expected: FAIL (`list_jobs` missing)

- [ ] **Step 3: Implement list helpers**

Add to `JobStore` in `src/flux3/jobs.py` after `to_dict`:

```python
    def list_jobs(self) -> list[Job]:
        with self._cv:
            self._expire_locked()
            jobs = list(self._jobs.values())
        jobs.sort(key=lambda job: job.created, reverse=True)
        return jobs

    def to_list_item(self, job: Job) -> dict:
        body = self.to_dict(job)
        body["result"] = None
        body["prompt"] = job.prompt
        return body
```

Do not put `prompt` on `to_dict` (GET by id stays unchanged).

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/jobs.py tests/test_jobs.py
git commit -m "feat: list jobs metadata newest first"
```

---

### Task 2: GET /v1/jobs

**Files:**
- Modify: `src/flux3/api.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_api.py`:

```python
import json


def test_list_jobs_metadata_newest_first():
    now = [1000.0]
    seq = {"n": 0}

    def ids() -> str:
        seq["n"] += 1
        return f"job_{seq['n']}"

    from flux3.jobs import JobStore

    store = JobStore(id_factory=ids, time_fn=lambda: now[0])
    client = TestClient(create_app(FakeEngine(), jobs=store))
    first = client.post("/v1/images/generations", json={"prompt": "old"})
    assert first.status_code == 202
    now[0] = 1001.0
    second = client.post("/v1/images/generations", json={"prompt": "new"})
    assert second.status_code == 202
    _wait_job(client, first.json()["id"])
    _wait_job(client, second.json()["id"])
    response = client.get("/v1/jobs")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    prompts = [item["prompt"] for item in body["data"]]
    assert prompts[0] == "new"
    assert prompts[1] == "old"
    assert all(item["result"] is None for item in body["data"])
    raw = json.dumps(body)
    assert "b64_json" not in raw
    detail = client.get(f"/v1/jobs/{second.json()['id']}")
    assert detail.status_code == 200
    assert "b64_json" in detail.json()["result"]["data"][0]


def test_list_jobs_includes_queued():
    engine = BlockingEngine()
    client = TestClient(create_app(engine))
    try:
        first = client.post("/v1/images/generations", json={"prompt": "run"})
        assert engine.entered.wait(2)
        second = client.post("/v1/images/generations", json={"prompt": "wait"})
        body = client.get("/v1/jobs").json()
        statuses = {item["id"]: item["status"] for item in body["data"]}
        assert statuses[first.json()["id"]] == "running"
        assert statuses[second.json()["id"]] == "queued"
        assert body["data"][0]["result"] is None
    finally:
        engine.release.set()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_list_jobs_metadata_newest_first -v`

Expected: FAIL (404 on GET `/v1/jobs` — path captured as job_id or missing)

- [ ] **Step 3: Add the route**

In `src/flux3/api.py`, register **before** `@app.get("/v1/jobs/{job_id}")`:

```python
    @app.get("/v1/jobs")
    async def list_jobs() -> dict:
        return {
            "object": "list",
            "data": [store.to_list_item(job) for job in store.list_jobs()],
        }
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_jobs.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/api.py tests/test_api.py
git commit -m "feat: GET /v1/jobs metadata list"
```

---

### Task 3: Studio HTML (Edit default, split, drop well)

**Files:**
- Modify: `src/flux3/static/index.html`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing tests**

Replace `test_root_serves_html_ui` and add:

```python
def test_root_serves_html_ui():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Generate" in body
    assert "Edit" in body
    assert 'id="tab-edit"' in body
    assert 'id="queue"' in body
    assert 'id="gallery"' in body
    assert 'id="drop"' in body
    edit_idx = body.find('id="tab-edit"')
    gen_idx = body.find('id="tab-generate"')
    edit_snip = body[edit_idx : edit_idx + 80]
    gen_snip = body[gen_idx : gen_idx + 80]
    assert "active" in edit_snip
    assert "active" not in gen_snip
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui -v`

Expected: FAIL (`id="queue"` missing and Generate is active)

- [ ] **Step 3: Replace `src/flux3/static/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>flux3</title>
  <link rel="stylesheet" href="/static/style.css">
</head>
<body>
  <header>
    <h1>flux3</h1>
    <span id="health" class="health down">down</span>
  </header>
  <main class="studio">
    <section class="form-col">
      <nav>
        <button type="button" id="tab-generate" class="tab" data-tab="generate">Generate</button>
        <button type="button" id="tab-edit" class="tab active" data-tab="edit">Edit</button>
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
      <h2>Queue</h2>
      <ul id="queue" class="queue"></ul>
    </section>
    <section class="result-col">
      <figure id="result" hidden>
        <img id="result-img" alt="result">
        <figcaption id="revised"></figcaption>
        <a id="download" download="flux3.png">download flux3.png</a>
      </figure>
      <h2>Recent</h2>
      <ul id="gallery" class="gallery"></ul>
    </section>
  </main>
  <script src="/static/app.js"></script>
</body>
</html>
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_static_css_served -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/index.html tests/test_api.py
git commit -m "feat: studio HTML with Edit default"
```

---

### Task 4: Studio CSS

**Files:**
- Modify: `src/flux3/static/style.css`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing test**

```python
def test_studio_css_background():
    css = (Path(__file__).resolve().parents[1] / "src/flux3/static/style.css").read_text()
    assert "#0c0d10" in css
    assert "#c4b5a0" in css
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_css_background -v`

Expected: FAIL (`#0c0d10` missing)

- [ ] **Step 3: Replace `src/flux3/static/style.css`**

```css
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body {
  font: 15px/1.4 system-ui, sans-serif;
  margin: 0;
  padding: 1.25rem 1.5rem 2rem;
  background: #0c0d10;
  color: #e8e6e1;
}
header {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  border-bottom: 1px solid #2a2d33;
  padding-bottom: 0.75rem;
  margin-bottom: 1rem;
}
h1 {
  font-size: 0.8rem;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  font-weight: 600;
  margin: 0;
}
h2 {
  font-size: 0.7rem;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: #9aa0a8;
  margin: 1rem 0 0.4rem;
  font-weight: 600;
}
.health { font-size: 0.75rem; color: #9aa0a8; }
.health.ok { color: #8fd9a8; }
.health.loading { color: #e6c07b; }
.health.down { color: #f0a8a8; }
.studio {
  display: grid;
  grid-template-columns: minmax(260px, 38%) 1fr;
  gap: 1.25rem;
}
@media (max-width: 799px) {
  .studio { grid-template-columns: 1fr; }
}
nav { display: flex; gap: 1rem; margin-bottom: 0.75rem; }
.tab {
  background: none; color: #9aa0a8; border: 0; padding: 0 0 0.2rem;
  cursor: pointer; letter-spacing: 0.08em; text-transform: uppercase; font-size: 0.75rem;
}
.tab.active { color: #e8e6e1; border-bottom: 1px solid #c4b5a0; }
form { display: grid; gap: 0.7rem; }
label { display: grid; gap: 0.25rem; font-size: 0.8rem; color: #9aa0a8; }
input, textarea, select {
  font: inherit; background: #15171c; color: #e8e6e1; border: 1px solid #2a2d33; padding: 0.4rem;
}
button[type="submit"] {
  font: inherit; cursor: pointer; background: #c4b5a0; color: #111; border: 0; padding: 0.55rem;
}
.hidden { display: none; }
.error { color: #f0a8a8; }
.status { color: #9aa0a8; }
.drop {
  border: 1px dashed #3a3f48; background: #15171c; padding: 0.8rem; color: #9aa0a8;
  cursor: pointer; font-size: 0.85rem;
}
.drop.drag { border-color: #c4b5a0; }
.thumbs, .gallery, .queue { list-style: none; margin: 0; padding: 0; }
.thumbs { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.thumbs li { position: relative; }
.thumbs img { width: 56px; height: 56px; object-fit: cover; display: block; background: #15171c; }
.thumbs button {
  position: absolute; top: 0; right: 0; background: #111; color: #e8e6e1; border: 0; cursor: pointer;
  font-size: 0.7rem; line-height: 1; padding: 0.1rem 0.25rem;
}
.queue li, .gallery li {
  background: #15171c; border: 1px solid #2a2d33; padding: 0.45rem 0.55rem;
  margin-bottom: 0.35rem; font-size: 0.8rem;
}
.gallery { display: flex; flex-wrap: wrap; gap: 0.4rem; }
.gallery li {
  width: 7.5rem; min-height: 3.5rem; cursor: default; margin: 0;
}
.gallery li.ok { cursor: pointer; }
.gallery li.current { border-color: #c4b5a0; }
.queue button {
  font: inherit; font-size: 0.75rem; background: none; color: #c4b5a0; border: 0; cursor: pointer; float: right;
}
#result img { max-width: 100%; height: auto; display: block; }
figure { margin: 0 0 1rem; }
figcaption { color: #9aa0a8; font-size: 0.85rem; margin-top: 0.4rem; }
a { color: #c4b5a0; }
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_studio_css_background tests/test_api.py::test_static_css_served -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/style.css tests/test_api.py
git commit -m "feat: quiet studio CSS"
```

---

### Task 5: Studio JS (drop, list poll, cancel, gallery click)

**Files:**
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing tests**

Replace `test_ui_js_polls_jobs`:

```python
def test_ui_js_polls_jobs():
    js = (Path(__file__).resolve().parents[1] / "src/flux3/static/app.js").read_text()
    assert "/v1/jobs/" in js
    assert "/v1/jobs" in js
    assert "queued" in js
    assert "running" in js
    assert "dragover" in js or "drop" in js
    assert "DELETE" in js or "method: \"DELETE\"" in js or "method:'DELETE'" in js
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_ui_js_polls_jobs -v`

Expected: FAIL (`dragover`/`drop` or DELETE missing)

- [ ] **Step 3: Replace `src/flux3/static/app.js`**

Keep health / generate-edit POST / waitJob / showImage / blob revoke / last-image-on-error. Edit is default. Drop well. Poll `GET /v1/jobs`. Cancel DELETE. Gallery click loads GET by id. 30 min timeout on waitJob.

```javascript
const healthEl = document.getElementById("health");
const form = document.getElementById("form");
const submit = document.getElementById("submit");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");
const resultEl = document.getElementById("result");
const resultImg = document.getElementById("result-img");
const revised = document.getElementById("revised");
const download = document.getElementById("download");
const editFiles = document.getElementById("edit-files");
const sizePreset = document.getElementById("size-preset");
const sizeCustom = document.getElementById("size-custom");
const sizeOmit = document.getElementById("size-omit");
const tabGenerate = document.getElementById("tab-generate");
const tabEdit = document.getElementById("tab-edit");
const drop = document.getElementById("drop");
const fileInput = document.getElementById("images");
const thumbs = document.getElementById("thumbs");
const queueEl = document.getElementById("queue");
const galleryEl = document.getElementById("gallery");

const JOB_WAIT_MS = 1800000;
let mode = "edit";
let resultUrl = null;
let currentJobId = null;
let refFiles = [];

function setTab(next) {
  mode = next;
  tabGenerate.classList.toggle("active", mode === "generate");
  tabEdit.classList.toggle("active", mode === "edit");
  editFiles.classList.toggle("hidden", mode !== "edit");
  sizeOmit.disabled = mode !== "edit";
  if (mode === "generate" && sizePreset.value === "") {
    sizePreset.value = "1024x1024";
  }
}

setTab("edit");
tabGenerate.addEventListener("click", () => setTab("generate"));
tabEdit.addEventListener("click", () => setTab("edit"));
sizePreset.addEventListener("change", () => {
  sizeCustom.classList.toggle("hidden", sizePreset.value !== "custom");
});

function parseLora(raw) {
  return raw.split(",").map((s) => s.trim()).filter(Boolean);
}

function sizeValue() {
  if (sizePreset.value === "custom") return sizeCustom.value.trim();
  return sizePreset.value;
}

async function pollHealth() {
  try {
    const res = await fetch("/health");
    const json = await res.json().catch(() => null);
    if (res.status === 200) {
      const model = json && json.model ? " · " + json.model : "";
      healthEl.textContent = "ok" + model;
      healthEl.className = "health ok";
    } else {
      healthEl.textContent = "loading";
      healthEl.className = "health loading";
    }
  } catch {
    healthEl.textContent = "down";
    healthEl.className = "health down";
  }
}

pollHealth();
setInterval(pollHealth, 5000);

function showError(text) {
  errorEl.hidden = false;
  errorEl.textContent = text;
}

function hideError() {
  errorEl.hidden = true;
  errorEl.textContent = "";
}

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
      refFiles.splice(index, 1);
      renderThumbs();
    });
    li.appendChild(img);
    li.appendChild(btn);
    thumbs.appendChild(li);
  });
}

function addFiles(list) {
  const incoming = Array.from(list || []);
  for (const file of incoming) {
    if (!file.type || !file.type.startsWith("image/")) continue;
    if (refFiles.length >= 10) break;
    refFiles.push(file);
  }
  renderThumbs();
}

drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  addFiles(fileInput.files);
  fileInput.value = "";
});
drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("drag");
});
drop.addEventListener("dragleave", () => drop.classList.remove("drag"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("drag");
  addFiles(event.dataTransfer.files);
});

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function jobLine(job) {
  if (job.status === "queued") {
    const n = job.queue_position == null ? 0 : job.queue_position;
    return "queued (" + n + " ahead)";
  }
  if (job.status === "running") return "running";
  return job.status || "waiting";
}

function shortId(id) {
  return (id || "").slice(0, 10);
}

async function waitJob(id, onStatus) {
  const deadline = Date.now() + JOB_WAIT_MS;
  for (;;) {
    const res = await fetch("/v1/jobs/" + id);
    const job = await res.json().catch(() => null);
    if (res.status === 404) {
      throw new Error((job && job.error && job.error.message) || "job not found");
    }
    if (!job) throw new Error(res.statusText);
    onStatus(jobLine(job));
    if (job.status === "succeeded") {
      if (!job.result || !job.result.data || !job.result.data[0]) {
        throw new Error("job succeeded without image");
      }
      return job.result;
    }
    if (job.status === "failed") {
      throw new Error((job.error && job.error.message) || "job failed");
    }
    if (job.status === "cancelled") {
      throw new Error("job was cancelled");
    }
    if (Date.now() >= deadline) {
      throw new Error("timed out waiting for job");
    }
    await sleep(1000);
  }
}

function showImage(json) {
  const b64 = json.data[0].b64_json;
  return fetch("data:image/png;base64," + b64)
    .then((r) => r.blob())
    .then((blob) => {
      if (resultUrl) URL.revokeObjectURL(resultUrl);
      resultUrl = URL.createObjectURL(blob);
      resultImg.src = resultUrl;
      download.href = resultUrl;
      revised.textContent = json.data[0].revised_prompt || "";
      resultEl.hidden = false;
    });
}

async function cancelJob(id) {
  const res = await fetch("/v1/jobs/" + id, { method: "DELETE" });
  const json = await res.json().catch(() => null);
  if (!res.ok) {
    showError((json && json.error && json.error.message) || res.statusText);
  }
}

async function openJob(id) {
  const res = await fetch("/v1/jobs/" + id);
  const job = await res.json().catch(() => null);
  if (!res.ok) {
    showError((job && job.error && job.error.message) || "job not found");
    return;
  }
  if (job.status !== "succeeded" || !job.result) {
    showError(job.status === "failed" && job.error ? job.error.message : job.status);
    return;
  }
  currentJobId = id;
  hideError();
  await showImage(job.result);
  renderLists(window._jobsCache || []);
}

function renderLists(jobs) {
  window._jobsCache = jobs;
  const active = jobs.filter((j) => j.status === "running" || j.status === "queued");
  active.sort((a, b) => {
    if (a.status === "running" && b.status !== "running") return -1;
    if (b.status === "running" && a.status !== "running") return 1;
    return (a.queue_position || 0) - (b.queue_position || 0);
  });
  queueEl.innerHTML = "";
  for (const job of active) {
    const li = document.createElement("li");
    const line = shortId(job.id) + " " + job.kind + " · " + jobLine(job);
    li.appendChild(document.createTextNode(line + " "));
    if (job.status === "queued") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = "Cancel";
      btn.addEventListener("click", () => cancelJob(job.id));
      li.appendChild(btn);
    }
    queueEl.appendChild(li);
  }
  const done = jobs.filter((j) => j.status === "succeeded" || j.status === "failed" || j.status === "cancelled");
  galleryEl.innerHTML = "";
  for (const job of done) {
    const li = document.createElement("li");
    const snippet = (job.prompt || "").slice(0, 48);
    li.textContent = snippet + (job.status === "succeeded" ? "" : " · " + job.status);
    if (job.id === currentJobId) li.classList.add("current");
    if (job.status === "succeeded") {
      li.classList.add("ok");
      li.addEventListener("click", () => openJob(job.id));
    }
    galleryEl.appendChild(li);
  }
}

async function pollJobs() {
  try {
    const res = await fetch("/v1/jobs");
    if (!res.ok) return;
    const body = await res.json();
    renderLists(body.data || []);
  } catch {
    /* keep last list */
  }
}

pollJobs();
setInterval(pollJobs, 1000);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt) {
    showError("prompt is required");
    return;
  }
  if (mode === "edit") {
    if (!refFiles.length) {
      showError("at least one image is required");
      return;
    }
    if (refFiles.length > 10) {
      showError("at most 10 images");
      return;
    }
  }
  hideError();
  submit.disabled = true;
  statusEl.hidden = false;
  statusEl.textContent = "waiting for image…";
  const steps = Number(document.getElementById("steps").value);
  const seedRaw = document.getElementById("seed").value;
  const lora = parseLora(document.getElementById("lora").value);
  const size = sizeValue();
  try {
    let res;
    if (mode === "generate") {
      const body = { model: "flux-3-klein", prompt };
      if (size) body.size = size;
      if (steps) body.steps = steps;
      if (seedRaw !== "") body.seed = Number(seedRaw);
      if (lora.length) body.lora = lora;
      res = await fetch("/v1/images/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } else {
      const data = new FormData();
      data.append("prompt", prompt);
      for (const file of refFiles) data.append("image", file);
      if (size) data.append("size", size);
      if (steps) data.append("steps", String(steps));
      if (seedRaw !== "") data.append("seed", seedRaw);
      for (const item of lora) data.append("lora", item);
      res = await fetch("/v1/images/edits", { method: "POST", body: data });
    }
    if (res.status === 503) {
      showError("model is still loading");
      return;
    }
    const json = await res.json().catch(() => null);
    if (res.status === 202) {
      currentJobId = json.id;
      const result = await waitJob(json.id, (line) => {
        statusEl.textContent = line;
      });
      await showImage(result);
      return;
    }
    if (!res.ok) {
      const msg = json && json.error && json.error.message ? json.error.message : res.statusText;
      showError(msg);
      return;
    }
    await showImage(json);
  } catch (err) {
    showError(String(err && err.message ? err.message : err));
  } finally {
    submit.disabled = false;
    statusEl.hidden = true;
  }
});
```

Thumb object URLs from `URL.createObjectURL` are not revoked (small leaks). Do not revoke them on each render if that would blank visible thumbs; acceptable for this page.

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_jobs.py tests/test_cli.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/app.js tests/test_api.py
git commit -m "feat: studio JS drop queue gallery"
```

---

### Task 6: Docs

**Files:**
- Modify: `README.md`
- Modify: `start.sh`
- Modify: `tests/test_start_sh.py`

- [ ] **Step 1: Write the failing test**

In `tests/test_start_sh.py` `test_api_manual_contains_routes`, after the existing asserts add:

```python
    assert any(
        "GET" in ln and "/v1/jobs" in ln and "{id}" not in ln
        for ln in text.splitlines()
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py::test_api_manual_contains_routes -v`

Expected: FAIL (today the only GET jobs line includes `{id}`)

- [ ] **Step 3: Update docs**

In `start.sh` `cmd_api`, after the DELETE line add:

```
GET  /v1/jobs                → list jobs (metadata; no PNG). Newest first.
```

In `README.md` replace the browser UI sentence:

```
Browser studio on the same port: `http://<tailscale-ip>:3333/` (Edit tab default; generate/edit; live queue and recent results). Restart serve after pulling so static files reload.
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_start_sh.py tests/test_api.py tests/test_jobs.py tests/test_cli.py -v`

Then: `/home/kwai/pods/flux3/.venv/bin/python -m pytest -q`

Expected: PASS (gpu tests deselected)

- [ ] **Step 5: Commit**

```bash
git add README.md start.sh tests/test_start_sh.py
git commit -m "docs: studio UI and GET /v1/jobs list"
```

---

## Self-review (spec coverage)

| Spec | Task |
|---|---|
| GET /v1/jobs metadata, newest first, no b64, prompt, result null | 1, 2 |
| GET by id unchanged | 2 |
| Edit default tab | 3 |
| Split layout, drop well, queue, gallery nodes | 3 |
| Quiet studio colors #0c0d10 / #c4b5a0 | 4 |
| Drag-drop, Cancel DELETE, gallery click, 30 min timeout, health + model | 5 |
| Keep last image, blob revoke, 429/503 | 5 |
| Narrow stack via CSS | 4 |
| start.sh + README | 6 |
| No React, no persist, no thumbs on list | not implemented |

Types: `list_jobs` / `to_list_item` used in Tasks 1–2 and the API.
