# JPEG sidecar Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve a light JPEG sidecar and a raw PNG file for succeeded jobs; studio shows JPEG and links PNG.

**Architecture:** Store PNG only in `JobStore`. `GET /v1/jobs/{id}/jpeg` encodes JPEG on the fly (`png_to_jpeg`, quality 85). `GET /v1/jobs/{id}/png` returns the stored bytes. OpenAI `GET /v1/jobs/{id}` JSON is unchanged. Studio `<img>` and main download use `/jpeg`.

**Tech Stack:** Python 3.12, FastAPI, Pillow, vanilla JS, pytest TestClient.

**Spec:** `docs/superpowers/specs/2026-11-06-flux3-jpeg-sidecar-design.md`

Do not `uv sync`. Do not stop the live GPU serve.

---

## File structure

- Create: `src/flux3/jpeg.py` — `png_to_jpeg`
- Create: `tests/test_jpeg.py`
- Modify: `src/flux3/constants.py` — `JPEG_QUALITY = 85`
- Modify: `src/flux3/api.py` — `/jpeg` and `/png`
- Modify: `src/flux3/static/index.html`, `app.js`
- Modify: `tests/test_api.py`, `tests/test_constants.py`, `tests/test_start_sh.py`
- Modify: `README.md`, `start.sh`

---

### Task 1: png_to_jpeg helper

**Files:**
- Create: `tests/test_jpeg.py`
- Create: `src/flux3/jpeg.py`
- Modify: `src/flux3/constants.py`
- Modify: `tests/test_constants.py`

- [ ] **Step 1: Write failing tests** in `tests/test_jpeg.py`
- [ ] **Step 2: Run tests, expect fail** (`png_to_jpeg` missing)
- [ ] **Step 3: Add `JPEG_QUALITY = 85` and `png_to_jpeg`**
- [ ] **Step 4: Tests pass**
- [ ] **Step 5: Commit** `feat: png_to_jpeg helper quality 85`

Helper: Pillow RGB JPEG, quality `JPEG_QUALITY`, `optimize=True`. Magic `\xff\xd8\xff`. Noisy RGB image JPEG smaller than PNG. Invalid bytes raise `ValueError`.

---

### Task 2: Job image routes

**Files:**
- Modify: `src/flux3/api.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write failing route tests**
- [ ] **Step 2: Run, expect fail**
- [ ] **Step 3: Add `GET /v1/jobs/{job_id}/jpeg` and `/png`**
- [ ] **Step 4: Tests pass**
- [ ] **Step 5: Commit** `feat: GET /v1/jobs/{id}/jpeg and /png`

404 `job not found`. 409 `job has no image` when status is not succeeded. 500 `job image is not a png` if payload corrupt. JPEG: `image/jpeg`, `Content-Disposition: inline; filename="flux3.jpg"`. PNG: `image/png`, `attachment; filename="flux3.png"`. JSON GET still PNG `b64_json`.

---

### Task 3: Studio JPEG pane

**Files:**
- Modify: `src/flux3/static/index.html`
- Modify: `src/flux3/static/app.js`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Failing HTML/JS asserts** (`download-jpeg`, no `data:image/png;base64` for result img)
- [ ] **Step 2: Run, expect fail**
- [ ] **Step 3: Result img + main download `/jpeg`; secondary `png` link `/png`; drop blob object URL**
- [ ] **Step 4: Tests pass**
- [ ] **Step 5: Commit** `feat: studio shows JPEG, png as link`

---

### Task 4: Docs

**Files:**
- Modify: `README.md`, `start.sh`
- Modify: `tests/test_start_sh.py`

- [ ] **Step 1: Failing start.sh assert for `/jpeg`**
- [ ] **Step 2: Add curl JPEG example**
- [ ] **Step 3: Tests pass**
- [ ] **Step 4: Commit** `docs: curl JPEG sidecar example`
