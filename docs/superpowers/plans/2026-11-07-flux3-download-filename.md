# Dated Download Filenames Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Studio downloads and job `/jpeg` `/png` `Content-Disposition` filenames use `{yy}Y{mm}M{dd}-{job_id[:12]}` from `job.created` (serve host local time).

**Architecture:** Pure helper `filename_stem(job_id, created)` in `src/flux3/filenames.py`. `JobStore.to_dict` adds derived `filename_stem`. Image routes use `{stem}.jpg` / `{stem}.png`. Studio sets the `download` attribute from that field. CLI `-o` is unchanged.

**Tech Stack:** Python 3.12, FastAPI, vanilla JS, pytest TestClient.

**Spec:** `docs/superpowers/specs/2026-11-07-flux3-download-filename-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the repo root.

---

## File structure

- Create: `src/flux3/filenames.py` — `filename_stem`
- Create: `tests/test_filenames.py`
- Modify: `src/flux3/jobs.py` — `filename_stem` on `to_dict`
- Modify: `src/flux3/api.py` — Content-Disposition on `/jpeg` and `/png`
- Modify: `src/flux3/static/index.html`, `app.js`
- Modify: `tests/test_jobs.py`, `tests/test_api.py`

---

### Task 1: filename_stem helper

**Files:**
- Create: `tests/test_filenames.py`
- Create: `src/flux3/filenames.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_filenames.py`:

```python
import time

from flux3.filenames import filename_stem


def test_filename_stem_utc_date_and_short_id(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    stem = filename_stem("job_ef0dab65187c44b0b78e494bd3724242", 1794009600)
    assert stem == "26Y11M07-job_ef0dab65"


def test_filename_stem_short_id_uses_whole_id(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    assert filename_stem("job_1", 1794009600) == "26Y11M07-job_1"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_filenames.py -v`

Expected: FAIL with `ModuleNotFoundError: No module named 'flux3.filenames'`

- [ ] **Step 3: Write minimal implementation**

Create `src/flux3/filenames.py`:

```python
from __future__ import annotations

from datetime import datetime


def filename_stem(job_id: str, created: int) -> str:
    dt = datetime.fromtimestamp(created)
    return f"{dt:%y}Y{dt:%m}M{dt:%d}-{job_id[:12]}"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_filenames.py -v`

Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add tests/test_filenames.py src/flux3/filenames.py
git commit -m "feat: filename_stem yyYmmMdd plus short job id"
```

---

### Task 2: Job JSON and Content-Disposition

**Files:**
- Modify: `src/flux3/jobs.py`
- Modify: `src/flux3/api.py`
- Modify: `tests/test_jobs.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_jobs.py`, add import:

```python
from flux3.filenames import filename_stem
```

In `test_enqueue_to_dict_queue_position`, after `assert isinstance(da["created"], int)` add:

```python
    assert da["filename_stem"] == filename_stem(da["id"], da["created"])
    assert db["filename_stem"] == filename_stem(db["id"], db["created"])
```

In `tests/test_api.py` `test_job_jpeg_and_png_file_routes`, keep the rest of the test. At the top of `tests/test_api.py` add:

```python
from flux3.filenames import filename_stem
```

After `done = _wait_job(client, job_id)` add:

```python
    stem = done["filename_stem"]
    assert stem == filename_stem(done["id"], done["created"])
```

Replace:

```python
    assert "flux3.jpg" in jpeg.headers["content-disposition"]
```

with:

```python
    assert f'filename="{stem}.jpg"' in jpeg.headers["content-disposition"]
    assert "inline" in jpeg.headers["content-disposition"]
```

Replace:

```python
    assert "flux3.png" in png.headers["content-disposition"]
```

with:

```python
    assert f'filename="{stem}.png"' in png.headers["content-disposition"]
    assert "attachment" in png.headers["content-disposition"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py::test_enqueue_to_dict_queue_position tests/test_api.py::test_job_jpeg_and_png_file_routes -v`

Expected: FAIL — `to_dict` has no `filename_stem`; Content-Disposition still `flux3.jpg` / `flux3.png`.

- [ ] **Step 3: Write minimal implementation**

In `src/flux3/jobs.py` add:

```python
from flux3.filenames import filename_stem
```

In `to_dict`, add `"filename_stem": filename_stem(job.id, job.created)` next to `"created"`:

```python
            return {
                "id": job.id,
                "object": "job",
                "created": job.created,
                "filename_stem": filename_stem(job.id, job.created),
                "kind": job.kind,
                "status": job.status,
                "queue_position": position,
                "result": job.result,
                "error": job.error,
            }
```

In `src/flux3/api.py` add:

```python
from flux3.filenames import filename_stem
```

In `get_job_jpeg`, replace the Content-Disposition header:

```python
        stem = filename_stem(job.id, job.created)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Content-Disposition": f'inline; filename="{stem}.jpg"'},
        )
```

In `get_job_png`:

```python
        stem = filename_stem(job.id, job.created)
        return Response(
            content=png,
            media_type="image/png",
            headers={"Content-Disposition": f'attachment; filename="{stem}.png"'},
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py tests/test_api.py tests/test_filenames.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/jobs.py src/flux3/api.py tests/test_jobs.py tests/test_api.py
git commit -m "feat: dated filename_stem on jobs and image routes"
```

---

### Task 3: Studio download attribute

**Files:**
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_api.py` `test_root_serves_html_ui`, replace:

```python
    assert "flux3.jpg" in body
```

with:

```python
    assert "download jpg" in body
    assert 'download="flux3.jpg"' not in body
    assert 'download="flux3.png"' not in body
```

In `test_ui_js_polls_jobs`, add:

```python
    assert "filename_stem" in js
    assert 'stem + ".jpg"' in js
    assert 'stem + ".png"' in js
    assert 'download="flux3.jpg"' not in js
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_root_serves_html_ui tests/test_api.py::test_ui_js_polls_jobs -v`

Expected: FAIL — HTML still has `download="flux3.jpg"`; JS has no `filename_stem`.

- [ ] **Step 3: Write minimal implementation**

In `src/flux3/static/index.html` replace the two download anchors:

```html
        <a id="download-jpeg">download jpg</a>
        <a id="download-png">png</a>
```

In `src/flux3/static/app.js`, change `waitJob` succeeded return from `job.result` to the full `job`:

```javascript
    if (job.status === "succeeded") {
      if (!job.result || !job.result.data || !job.result.data[0]) {
        throw new Error("job succeeded without image");
      }
      return job;
    }
```

Replace `showImage` with:

```javascript
function showImage(jobId, json, filenameStem) {
  if (resultUrl) {
    URL.revokeObjectURL(resultUrl);
    resultUrl = null;
  }
  const jpegHref = "/v1/jobs/" + jobId + "/jpeg";
  const stem = filenameStem || "";
  resultImg.src = jpegHref;
  downloadJpeg.href = jpegHref;
  downloadPng.href = "/v1/jobs/" + jobId + "/png";
  if (stem) {
    downloadJpeg.download = stem + ".jpg";
    downloadPng.download = stem + ".png";
  }
  revised.textContent = (json && json.data && json.data[0] && json.data[0].revised_prompt) || "";
  resultEl.hidden = false;
}
```

In the submit handler, replace the 202 success path:

```javascript
      const job = await waitJob(json.id, (line) => {
        statusEl.textContent = line;
      });
      showImage(json.id, job.result, job.filename_stem);
```

Replace the non-202 success call:

```javascript
    showImage(currentJobId, json, json.filename_stem);
```

In `openJob`, replace `showImage(id, job.result)` with:

```javascript
  showImage(id, job.result, job.filename_stem);
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_jobs.py tests/test_filenames.py tests/test_cli.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/static/index.html src/flux3/static/app.js tests/test_api.py
git commit -m "feat: studio download names use filename_stem"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `filename_stem` helper, local time, 12-char id | 1 |
| `to_dict` / job JSON `filename_stem` | 2 |
| `/jpeg` inline `{stem}.jpg` | 2 |
| `/png` attachment `{stem}.png` | 2 |
| Studio `download` attribute from `filename_stem` | 3 |
| `waitJob` exposes `filename_stem` | 3 |
| Visible text `download jpg` / `png` | 3 |
| CLI `-o` unchanged | no task |
