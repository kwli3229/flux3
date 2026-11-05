# Flux3 GGUF Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the Diffusers Klein engine with persistent `llama-server` (uncensored pup GGUF) and `sd-server` (Klein GGUF + uncensored TE), keeping the Tailscale OpenAI CLI/API.

**Architecture:** `GGUFEngine` downloads AtomicChat files, starts two localhost CUDA children, then under one `threading.Lock` calls llama chat-completions (caption) and sd.cpp `POST /sdcpp/v1/img_gen` (PNG). FastAPI/Typer stay. CLI no longer loads a local pipeline when the server is down.

**Tech Stack:** Python 3.11+, FastAPI, uvicorn, Typer, httpx, Pillow, huggingface-hub, llama.cpp `d4c345d6c4c0396be18b5878fbf78359124a68bf`, stable-diffusion.cpp `58bb3c1b1cd4749e94e39f537e9adfce295dcaee`, CUDA 13.4 (`/opt/cuda`), pytest, uv.

**Spec:** `docs/superpowers/specs/2026-11-05-flux3-sdcpp-gguf-design.md` (CLI/API contract: `2026-11-04-flux3-cli-api-design.md`).

---

## File map

| File | Responsibility |
|---|---|
| `src/flux3/constants.py` | model id, ports, GGUF repo/file names, pinned commits, pup sampling |
| `src/flux3/weights.py` | `hf_hub_download` all GGUFs + `system_prompts.json`; VAE fallback |
| `src/flux3/pup_client.py` | llama-server `/v1/chat/completions` (t2i / i2i) |
| `src/flux3/sd_client.py` | sd-server `/sdcpp/v1/img_gen` + job poll |
| `src/flux3/supervisor.py` | free port, spawn/wait/stop `llama-server` and `sd-server` |
| `src/flux3/engine.py` | `Engine` protocol, `EngineResult`, `GGUFEngine` (replaces `DiffusersEngine`) |
| `src/flux3/serve.py` | `run_serve` uses `GGUFEngine` |
| `src/flux3/cli.py` | connection refused → exit 1, “start flux3 serve” |
| `scripts/build-engines.sh` | clone pinned commits, CUDA 13.4 build into `bin/` |
| `pyproject.toml` | drop torch/diffusers/FLA; keep FastAPI stack + huggingface-hub |
| `.gitignore` | `bin/`, `vendor/` |
| `README.md` | GGUF install, build, serve |
| `tests/test_weights.py` | download mapping |
| `tests/test_pup_client.py` | t2i/i2i payloads |
| `tests/test_sd_client.py` | img_gen payload + poll |
| `tests/test_supervisor.py` | spawn argv, ready, stop |
| `tests/test_engine.py` | generate/edit/lock against fake HTTP |
| `tests/test_cli.py` | refused → no local engine |
| `tests/test_gpu.py` | live GGUFEngine |
| `tests/test_kernels.py` | delete (FLA/torch) |

Do not change API route handlers except through engine swap. Do not bind children to Tailscale.

---

### Task 1: Constants, gitignore, slim pyproject

**Files:**
- Modify: `src/flux3/constants.py`
- Modify: `.gitignore`
- Modify: `pyproject.toml`
- Delete: `tests/test_kernels.py` (if present)

- [ ] **Step 1: Write a failing constants test**

Create `tests/test_constants.py`:

```python
from flux3.constants import (
    HF_DIT_ID,
    HF_PUP_ID,
    HF_TE_ID,
    LLAMA_COMMIT,
    PUP_GGUF,
    SD_COMMIT,
    TE_GGUF,
)


def test_gguf_repos_and_pins():
    assert HF_PUP_ID == "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
    assert HF_TE_ID == "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
    assert HF_DIT_ID == "AtomicChat/FLUX-3-Image-Klein-GGUF"
    assert PUP_GGUF == "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
    assert TE_GGUF == "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
    assert LLAMA_COMMIT == "d4c345d6c4c0396be18b5878fbf78359124a68bf"
    assert SD_COMMIT == "58bb3c1b1cd4749e94e39f537e9adfce295dcaee"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /home/kwai/pods/flux3 && .venv/bin/python -m pytest tests/test_constants.py -v`

Expected: FAIL (`ImportError` or `AssertionError` — old constants still have BFL pup/klein ids).

- [ ] **Step 3: Write constants, gitignore, pyproject**

Replace `src/flux3/constants.py` with:

```python
MODEL_ID = "flux-3-klein"
DEFAULT_PORT = 3333
DEFAULT_SIZE = "1024x1024"
DEFAULT_STEPS = 16
MIN_STEPS = 4
MAX_STEPS = 16
MIN_DIM = 64
DIM_MULTIPLE = 16
MAX_EDIT_IMAGES = 10
HEALTH_POLL_SEC = 2.0
HEALTH_WAIT_SEC = 600.0

HF_PUP_ID = "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
HF_TE_ID = "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
HF_DIT_ID = "AtomicChat/FLUX-3-Image-Klein-GGUF"
HF_KLEIN_ID = "black-forest-labs/flux-3-image-klein"

PUP_GGUF = "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
PUP_MMPROJ = "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
PUP_PROMPTS = "system_prompts.json"
TE_GGUF = "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
DIT_GGUF = "FLUX-3-Image-Klein-AD-Q5_K.gguf"
VAE_NAME = "ae.safetensors"
VAE_REPO_PATH = "vae/ae.safetensors"

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "d4c345d6c4c0396be18b5878fbf78359124a68bf"
SD_REPO = "https://github.com/leejet/stable-diffusion.cpp"
SD_COMMIT = "58bb3c1b1cd4749e94e39f537e9adfce295dcaee"

PUP_MAX_TOKENS = 3584
PUP_PRESENCE_PENALTY = 1.5
I2I_USER_SCAFFOLD = (
    "Reference images follow in order (the first image, the second image, ...).\n"
    "User request: {instruction}\n"
    "Output the caption."
)
```

Append to `.gitignore`:

```
bin/
vendor/
```

Replace `pyproject.toml` dependencies and drop the CUDA torch index:

```toml
[project]
name = "flux3"
version = "0.1.0"
description = "CLI and OpenAI-compatible API for local FLUX 3 Image Klein"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "huggingface-hub>=0.26.0",
  "fastapi>=0.115.0",
  "uvicorn[standard]>=0.32.0",
  "typer>=0.15.0",
  "httpx>=0.27.0",
  "pillow>=11.0.0",
  "python-multipart>=0.0.18",
]

[project.optional-dependencies]
dev = ["pytest>=8.0.0"]

[project.scripts]
flux3 = "flux3.cli:app"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
pythonpath = ["src"]
addopts = "-m 'not gpu'"
markers = [
  "gpu: needs CUDA, GGUF weights, and built llama-server/sd-server",
]
```

Delete `tests/test_kernels.py` if it exists.

Do **not** run `uv sync` yet (current venv still has torch; engine tests still import Diffusers until Task 6).

- [ ] **Step 4: Run constants test**

Run: `.venv/bin/python -m pytest tests/test_constants.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/constants.py .gitignore pyproject.toml tests/test_constants.py
git rm -f tests/test_kernels.py 2>/dev/null || true
git commit -m "chore: pin GGUF repos and drop torch from pyproject"
```

---

### Task 2: Weight downloads

**Files:**
- Create: `src/flux3/weights.py`
- Create: `tests/test_weights.py`

- [ ] **Step 1: Write the failing test**

`tests/test_weights.py`:

```python
from unittest.mock import patch

from flux3.constants import HF_DIT_ID, HF_KLEIN_ID, HF_PUP_ID, HF_TE_ID
from flux3.weights import download_weights


def test_downloads_atomicchat_files_and_local_vae():
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename.split('/')[-1]}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights()
    assert paths.pup.endswith("FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf")
    assert paths.mmproj.endswith("mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf")
    assert paths.prompts.endswith("system_prompts.json")
    assert paths.te.endswith("Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf")
    assert paths.dit.endswith("FLUX-3-Image-Klein-AD-Q5_K.gguf")
    assert paths.vae == "/klein/ae.safetensors"
    assert (HF_PUP_ID, "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf") in calls
    assert (HF_TE_ID, "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf") in calls
    assert (HF_DIT_ID, "FLUX-3-Image-Klein-AD-Q5_K.gguf") in calls
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)


def test_vae_falls_back_to_atomicchat():
    def fake_hub(repo_id, filename, **kwargs):
        return f"/cache/{filename}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value=None),
    ):
        paths = download_weights()
    assert paths.vae == "/cache/vae/ae.safetensors"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_weights.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.weights`

- [ ] **Step 3: Implement `weights.py`**

```python
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download, try_to_load_from_cache

from flux3.constants import (
    DIT_GGUF,
    HF_DIT_ID,
    HF_KLEIN_ID,
    HF_PUP_ID,
    HF_TE_ID,
    PUP_GGUF,
    PUP_MMPROJ,
    PUP_PROMPTS,
    TE_GGUF,
    VAE_NAME,
    VAE_REPO_PATH,
)
from flux3.errors import ServerError


@dataclass(frozen=True)
class WeightPaths:
    pup: str
    mmproj: str
    prompts: str
    te: str
    dit: str
    vae: str


def _local_klein_vae() -> str | None:
    path = try_to_load_from_cache(HF_KLEIN_ID, VAE_NAME)
    if path and Path(path).is_file():
        return str(path)
    return None


def _hub(repo_id: str, filename: str) -> str:
    try:
        return hf_hub_download(repo_id, filename)
    except Exception as exc:
        raise ServerError(
            f"failed to download {repo_id}/{filename}: {exc}",
            status_code=503,
        ) from exc


def download_weights() -> WeightPaths:
    vae = _local_klein_vae() or _hub(HF_DIT_ID, VAE_REPO_PATH)
    return WeightPaths(
        pup=_hub(HF_PUP_ID, PUP_GGUF),
        mmproj=_hub(HF_PUP_ID, PUP_MMPROJ),
        prompts=_hub(HF_PUP_ID, PUP_PROMPTS),
        te=_hub(HF_TE_ID, TE_GGUF),
        dit=_hub(HF_DIT_ID, DIT_GGUF),
        vae=vae,
    )
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_weights.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/weights.py tests/test_weights.py
git commit -m "feat: download AtomicChat GGUF weights"
```

---

### Task 3: Prompt-upsampler HTTP client

**Files:**
- Create: `src/flux3/pup_client.py`
- Create: `tests/test_pup_client.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_pup_client.py`:

```python
import json

import httpx
import pytest
from PIL import Image

from flux3.errors import ServerError
from flux3.pup_client import PupClient

PROMPTS = {"t2i": "T2I SYSTEM", "i2i": "I2I SYSTEM"}


def _client(handler) -> PupClient:
    transport = httpx.MockTransport(handler)
    return PupClient(
        "http://127.0.0.1:9",
        prompts=PROMPTS,
        http=httpx.Client(transport=transport, base_url="http://127.0.0.1:9"),
    )


def test_t2i_sends_system_prompt_thinking_off():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "a long caption"}}]},
        )

    text = _client(handler).upsample("a fox")
    assert text == "a long caption"
    assert captured["url"].endswith("/v1/chat/completions")
    body = captured["body"]
    assert body["messages"][0] == {"role": "system", "content": "T2I SYSTEM"}
    assert body["messages"][1] == {"role": "user", "content": "a fox"}
    assert body["chat_template_kwargs"]["enable_thinking"] is False
    assert body["temperature"] == 0
    assert body["presence_penalty"] == 1.5
    assert body["max_tokens"] == 3584


def test_i2i_attaches_images_and_scaffold():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "edit caption"}}]},
        )

    img = Image.new("RGB", (8, 8), (1, 2, 3))
    text = _client(handler).upsample("make it night", images=[img])
    assert text == "edit caption"
    body = captured["body"]
    assert body["messages"][0]["content"] == "I2I SYSTEM"
    user = body["messages"][1]["content"]
    assert isinstance(user, list)
    assert user[0]["type"] == "image_url"
    assert user[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert user[-1]["type"] == "text"
    assert "User request: make it night" in user[-1]["text"]


def test_empty_caption_is_500():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "  "}}]})

    with pytest.raises(ServerError) as exc:
        _client(handler).upsample("x")
    assert exc.value.status_code == 500
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_pup_client.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.pup_client`

- [ ] **Step 3: Implement `pup_client.py`**

```python
from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import httpx
from PIL import Image

from flux3.constants import I2I_USER_SCAFFOLD, PUP_MAX_TOKENS, PUP_PRESENCE_PENALTY
from flux3.errors import ServerError


def load_system_prompts(path: str) -> dict[str, str]:
    data = json.loads(Path(path).read_text())
    return {"t2i": data["t2i"], "i2i": data["i2i"]}


def _png_data_url(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class PupClient:
    def __init__(
        self,
        base_url: str,
        *,
        prompts: dict[str, str],
        http: httpx.Client | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._prompts = prompts
        self._http = http or httpx.Client(timeout=120.0)

    def upsample(
        self, prompt: str, images: list[Image.Image] | None = None
    ) -> str:
        if images:
            content: list | str = [
                *[
                    {"type": "image_url", "image_url": {"url": _png_data_url(im)}}
                    for im in images
                ],
                {
                    "type": "text",
                    "text": I2I_USER_SCAFFOLD.format(instruction=prompt),
                },
            ]
            system = self._prompts["i2i"]
        else:
            content = prompt
            system = self._prompts["t2i"]
        try:
            response = self._http.post(
                f"{self._base}/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "temperature": 0,
                    "presence_penalty": PUP_PRESENCE_PENALTY,
                    "max_tokens": PUP_MAX_TOKENS,
                },
            )
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"] or ""
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(f"prompt upsampler failed: {exc}", status_code=500) from exc
        text = text.replace("<|im_end|>", "").strip()
        if not text:
            raise ServerError("prompt upsampler returned an empty caption", status_code=500)
        return text
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_pup_client.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/pup_client.py tests/test_pup_client.py
git commit -m "feat: call llama-server for Klein prompt upsample"
```

---

### Task 4: sd-server img_gen client

**Files:**
- Create: `src/flux3/sd_client.py`
- Create: `tests/test_sd_client.py`

Pinned sd.cpp schema (`examples/common/common.cpp` at `58bb3c1b`): `prompt`, `width`, `height`, `seed`, `sample_params.sample_method`, `sample_params.sample_steps`, `sample_params.guidance.txt_cfg`, `ref_images` as base64 PNG strings, `output_format`. Jobs: `POST /sdcpp/v1/img_gen` returns `{id,status}`; poll `GET /sdcpp/v1/jobs/{id}` until `status=="completed"`; PNG is `result.images[0].b64_json`.

- [ ] **Step 1: Write the failing tests**

`tests/test_sd_client.py`:

```python
import base64
import json
from io import BytesIO

import httpx
from PIL import Image

from flux3.sd_client import SdClient
from tests.fake_engine import tiny_png_bytes

PNG_B64 = base64.b64encode(tiny_png_bytes()).decode("ascii")


def test_generate_posts_img_gen_and_polls():
    posts = []
    gets = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/sdcpp/v1/img_gen"):
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job1", "status": "queued"})
        if request.method == "GET" and "/sdcpp/v1/jobs/job1" in str(request.url):
            gets.append(True)
            return httpx.Response(
                200,
                json={
                    "id": "job1",
                    "status": "completed",
                    "result": {
                        "output_format": "png",
                        "images": [{"index": 0, "b64_json": PNG_B64}],
                    },
                },
            )
        return httpx.Response(404)

    client = SdClient(
        "http://127.0.0.1:9",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:9"),
        poll_s=0.01,
    )
    png = client.generate(
        prompt="caption",
        width=1024,
        height=1024,
        seed=4,
        steps=16,
        images=None,
    )
    assert png == tiny_png_bytes()
    body = posts[0]
    assert body["prompt"] == "caption"
    assert body["width"] == 1024
    assert body["height"] == 1024
    assert body["seed"] == 4
    assert body["sample_params"]["sample_method"] == "euler"
    assert body["sample_params"]["sample_steps"] == 16
    assert body["sample_params"]["guidance"]["txt_cfg"] == 1.0
    assert "ref_images" not in body or body["ref_images"] in (None, [])
    assert gets


def test_edit_sends_ref_images_and_omits_size():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={
                "id": "job2",
                "status": "completed",
                "result": {"images": [{"b64_json": PNG_B64}]},
            },
        )

    client = SdClient(
        "http://127.0.0.1:9",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    client.generate(
        prompt="edit caption",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
    )
    body = posts[0]
    assert "width" not in body
    assert "height" not in body
    assert "seed" not in body
    assert len(body["ref_images"]) == 1
    raw = body["ref_images"][0]
    if "," in raw:
        raw = raw.split(",", 1)[1]
    Image.open(BytesIO(base64.b64decode(raw)))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_sd_client.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.sd_client`

- [ ] **Step 3: Implement `sd_client.py`**

```python
from __future__ import annotations

import base64
import io
import time

import httpx
from PIL import Image

from flux3.errors import ServerError


def _png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class SdClient:
    def __init__(
        self,
        base_url: str,
        *,
        http: httpx.Client | None = None,
        poll_s: float = 0.5,
        timeout_s: float = 600.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._http = http or httpx.Client(timeout=600.0)
        self._poll_s = poll_s
        self._timeout_s = timeout_s

    def generate(
        self,
        *,
        prompt: str,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        images: list[Image.Image] | None,
    ) -> bytes:
        body: dict = {
            "prompt": prompt,
            "output_format": "png",
            "sample_params": {
                "sample_method": "euler",
                "sample_steps": steps,
                "guidance": {"txt_cfg": 1.0},
            },
        }
        if width is not None:
            body["width"] = width
        if height is not None:
            body["height"] = height
        if seed is not None:
            body["seed"] = seed
        if images:
            body["ref_images"] = [_png_b64(im) for im in images]
        try:
            queued = self._http.post(f"{self._base}/sdcpp/v1/img_gen", json=body)
            queued.raise_for_status()
            job_id = queued.json()["id"]
            deadline = time.monotonic() + self._timeout_s
            while time.monotonic() <= deadline:
                job = self._http.get(f"{self._base}/sdcpp/v1/jobs/{job_id}")
                job.raise_for_status()
                payload = job.json()
                status = payload.get("status")
                if status == "completed":
                    b64 = payload["result"]["images"][0]["b64_json"]
                    if "," in b64:
                        b64 = b64.split(",", 1)[1]
                    return base64.b64decode(b64)
                if status in {"failed", "cancelled"}:
                    err = (payload.get("error") or {}).get("message") or status
                    raise ServerError(f"sd-server job {status}: {err}", status_code=500)
                time.sleep(self._poll_s)
            raise ServerError("timed out waiting for sd-server", status_code=500)
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(f"sd-server failed: {exc}", status_code=500) from exc
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_sd_client.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/sd_client.py tests/test_sd_client.py
git commit -m "feat: call sd-server img_gen for Klein GGUF"
```

---

### Task 5: Child process supervisor

**Files:**
- Create: `src/flux3/supervisor.py`
- Create: `tests/test_supervisor.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_supervisor.py`:

```python
from unittest.mock import MagicMock, patch

import httpx
import pytest

from flux3.errors import ServerError
from flux3.supervisor import ChildServers, start_children
from flux3.weights import WeightPaths

WEIGHTS = WeightPaths(
    pup="/w/pup.gguf",
    mmproj="/w/mmproj.gguf",
    prompts="/w/system_prompts.json",
    te="/w/te.gguf",
    dit="/w/dit.gguf",
    vae="/w/ae.safetensors",
)


def test_start_spawns_llama_and_sd_with_localhost_and_weights():
    pops = []

    def fake_popen(argv, **kwargs):
        pops.append(argv)
        proc = MagicMock()
        proc.poll.return_value = None
        proc.pid = 1
        return proc

    llama_ok = httpx.Response(200, json={})
    sd_ok = httpx.Response(200, json={"state": "ready"})

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return llama_ok
        if request.url.path == "/sdcpp/v1/models/status":
            return sd_ok
        return httpx.Response(404)

    with (
        patch("flux3.supervisor.subprocess.Popen", side_effect=fake_popen),
        patch("flux3.supervisor.free_localhost_port", side_effect=[41001, 41002]),
        patch("flux3.supervisor._binary", side_effect=lambda name, env: f"/bin/{name}"),
        patch(
            "flux3.supervisor.httpx.Client",
            return_value=httpx.Client(transport=httpx.MockTransport(handler)),
        ),
    ):
        children = start_children(WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    assert isinstance(children, ChildServers)
    llama_argv, sd_argv = pops
    assert llama_argv[0] == "/bin/llama-server"
    assert "--host" in llama_argv and "127.0.0.1" in llama_argv
    assert "-m" in llama_argv and "/w/pup.gguf" in llama_argv
    assert "--mmproj" in llama_argv and "/w/mmproj.gguf" in llama_argv
    assert "--jinja" in llama_argv
    assert sd_argv[0] == "/bin/sd-server"
    assert "--listen-ip" in sd_argv and "127.0.0.1" in sd_argv
    assert "--diffusion-model" in sd_argv and "/w/dit.gguf" in sd_argv
    assert "--llm" in sd_argv and "/w/te.gguf" in sd_argv
    assert "--vae" in sd_argv and "/w/ae.safetensors" in sd_argv
    assert children.llama_url == "http://127.0.0.1:41001"
    assert children.sd_url == "http://127.0.0.1:41002"
    children.stop()


def test_missing_binary_is_503():
    with patch("flux3.supervisor._binary", side_effect=ServerError("missing", status_code=503)):
        with pytest.raises(ServerError, match="missing"):
            start_children(WEIGHTS, ready_timeout_s=0.1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_supervisor.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.supervisor`

- [ ] **Step 3: Implement `supervisor.py`**

```python
from __future__ import annotations

import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from flux3.errors import ServerError
from flux3.weights import WeightPaths


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def free_localhost_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _binary(name: str, env_key: str) -> str:
    path = os.environ.get(env_key) or str(repo_root() / "bin" / name)
    if not Path(path).is_file():
        raise ServerError(
            f"{name} not found at {path}; run scripts/build-engines.sh",
            status_code=503,
        )
    return path


@dataclass
class ChildServers:
    llama: subprocess.Popen
    sd: subprocess.Popen
    llama_url: str
    sd_url: str

    def stop(self) -> None:
        for proc in (self.llama, self.sd):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()

    def alive(self) -> bool:
        return self.llama.poll() is None and self.sd.poll() is None


def _wait_http(url: str, ok, *, timeout_s: float, poll_s: float, name: str) -> None:
    deadline = time.monotonic() + timeout_s
    last = "not contacted"
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() <= deadline:
            try:
                response = client.get(url)
                if ok(response):
                    return
                last = f"HTTP {response.status_code} {response.text[:200]}"
            except Exception as exc:
                last = str(exc)
            time.sleep(poll_s)
    raise ServerError(f"{name} did not become ready: {last}", status_code=503)


def start_children(
    weights: WeightPaths,
    *,
    ready_timeout_s: float = 600.0,
    poll_s: float = 1.0,
) -> ChildServers:
    llama_bin = _binary("llama-server", "FLUX3_LLAMA_SERVER")
    sd_bin = _binary("sd-server", "FLUX3_SD_SERVER")
    llama_host = os.environ.get("FLUX3_LLAMA_HOST", "127.0.0.1")
    sd_host = os.environ.get("FLUX3_SD_HOST", "127.0.0.1")
    llama_port = free_localhost_port()
    sd_port = free_localhost_port()
    llama_cmd = [
        llama_bin,
        "--host", llama_host,
        "--port", str(llama_port),
        "-m", weights.pup,
        "--mmproj", weights.mmproj,
        "--jinja",
        "-ngl", "99",
        "-c", "8192",
    ]
    sd_cmd = [
        sd_bin,
        "--listen-ip", sd_host,
        "--listen-port", str(sd_port),
        "--diffusion-model", weights.dit,
        "--llm", weights.te,
        "--vae", weights.vae,
        "--cfg-scale", "1.0",
        "--sampling-method", "euler",
    ]
    llama = subprocess.Popen(llama_cmd)
    sd = subprocess.Popen(sd_cmd)
    children = ChildServers(
        llama=llama,
        sd=sd,
        llama_url=f"http://{llama_host}:{llama_port}",
        sd_url=f"http://{sd_host}:{sd_port}",
    )
    try:
        _wait_http(
            f"{children.llama_url}/health",
            lambda r: r.status_code == 200,
            timeout_s=ready_timeout_s,
            poll_s=poll_s,
            name="llama-server",
        )
        _wait_http(
            f"{children.sd_url}/sdcpp/v1/models/status",
            lambda r: r.status_code == 200 and r.json().get("state") == "ready",
            timeout_s=ready_timeout_s,
            poll_s=poll_s,
            name="sd-server",
        )
    except Exception:
        children.stop()
        raise
    return children
```

If the supervisor test mocks `httpx.Client` globally, `_wait_http` must use that mock. The test patches `flux3.supervisor.httpx.Client`; keep `_wait_http` constructing `httpx.Client(...)` so the patch applies. Do **not** pass the test transport into `start_children` in production.

If the test is flaky because `_wait_http` creates a real Client before the patch site: the patch is on `flux3.supervisor.httpx.Client`, which `_wait_http` uses. Good.

`start_children` in the test also patches `httpx.Client` for the whole module, so `_wait_http` gets MockTransport. The `return_value=httpx.Client(transport=...)` means every `httpx.Client()` call returns that same client. Fine for the test.

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_supervisor.py -v`

Expected: PASS

If `_binary` is called with `(name, env)` vs `(name, env_key)` mismatch, align the test `side_effect=lambda name, env: f"/bin/{name}"` with the implementation signature `_binary(name, env_key)`.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/supervisor.py tests/test_supervisor.py
git commit -m "feat: supervise llama-server and sd-server on localhost"
```

---

### Task 6: GGUFEngine

**Files:**
- Modify: `src/flux3/engine.py` (replace `DiffusersEngine` with `GGUFEngine`; keep `Engine` / `EngineResult`)
- Modify: `tests/test_engine.py` (rewrite)

- [ ] **Step 1: Rewrite `tests/test_engine.py` as failing tests against `GGUFEngine`**

Replace the file:

```python
import json
from io import BytesIO
from unittest.mock import MagicMock, patch

import httpx
import pytest
from PIL import Image

from flux3.engine import EngineResult, GGUFEngine
from flux3.errors import ServerError
from flux3.pup_client import PupClient
from flux3.sd_client import SdClient
from flux3.supervisor import ChildServers
from tests.fake_engine import tiny_png_bytes


def _png_image(width=64, height=64):
    return Image.new("RGB", (width, height), (0, 0, 255))


def test_load_starts_children_and_becomes_ready():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    children = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    engine = GGUFEngine()
    with (
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", return_value=children) as start,
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load()
    start.assert_called_once()
    assert engine.is_ready()


def test_generate_upsamples_then_img_gen_and_releases_lock():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "long fox caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("a fox", width=1024, height=1024, seed=4, steps=16)
    assert isinstance(result, EngineResult)
    assert result.revised_prompt == "long fox caption"
    assert result.width == 1024
    Image.open(BytesIO(result.png))
    engine._pup.upsample.assert_called_once_with("a fox", images=None)
    engine._sd.generate.assert_called_once()
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["prompt"] == "long fox caption"
    assert kwargs["width"] == 1024
    assert kwargs["seed"] == 4
    assert kwargs["steps"] == 16
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_edit_passes_images_to_both_clients():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "edit caption"
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    ref = _png_image(64, 48)
    engine.edit("night", [ref], width=None, height=None, seed=None, steps=16)
    pup_kwargs = engine._pup.upsample.call_args
    assert pup_kwargs.args[0] == "night"
    assert pup_kwargs.kwargs["images"][0].size == (64, 48)
    sd_kwargs = engine._sd.generate.call_args.kwargs
    assert sd_kwargs["prompt"] == "edit caption"
    assert sd_kwargs["images"][0].size == (64, 48)
    assert sd_kwargs["width"] is None


def test_lock_released_on_crash():
    engine = GGUFEngine()
    engine._ready = True
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "c"
    engine._sd = MagicMock()
    engine._sd.generate.side_effect = RuntimeError("oom")
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 500
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_generate_before_ready_is_503():
    engine = GGUFEngine()
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 503
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_engine.py -v`

Expected: FAIL (`GGUFEngine` missing; old Diffusers tests gone).

- [ ] **Step 3: Replace `src/flux3/engine.py`**

Keep `EngineResult` and `Engine` protocol identical. New body:

```python
from __future__ import annotations

import atexit
import io
import threading
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from flux3.errors import ServerError
from flux3.pup_client import PupClient, load_system_prompts
from flux3.sd_client import SdClient
from flux3.supervisor import ChildServers, start_children
from flux3.weights import download_weights


@dataclass(frozen=True)
class EngineResult:
    png: bytes
    revised_prompt: str
    width: int
    height: int


class Engine(Protocol):
    def is_ready(self) -> bool: ...

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
    ) -> EngineResult: ...

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
    ) -> EngineResult: ...


def _png_size(png: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(png)) as image:
        return image.size


class GGUFEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False
        self._children: ChildServers | None = None
        self._pup: PupClient | None = None
        self._sd: SdClient | None = None
        atexit.register(self.close)

    def is_ready(self) -> bool:
        return self._ready and self._children is not None and self._children.alive()

    def load(self) -> None:
        try:
            weights = download_weights()
            prompts = load_system_prompts(weights.prompts)
            children = start_children(weights)
            self._children = children
            self._pup = PupClient(children.llama_url, prompts=prompts)
            self._sd = SdClient(children.sd_url)
        except ServerError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ServerError(f"failed to start GGUF engines: {exc}", status_code=503) from exc
        self._ready = True

    def close(self) -> None:
        self._ready = False
        if self._children is not None:
            self._children.stop()
            self._children = None

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
    ) -> EngineResult:
        return self._run(
            prompt,
            images=None,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
        )

    def edit(
        self,
        prompt: str,
        images: list[Image.Image],
        *,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
    ) -> EngineResult:
        rgb = [im.convert("RGB") for im in images]
        return self._run(
            prompt,
            images=rgb,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
        )

    def _run(
        self,
        prompt: str,
        *,
        images: list[Image.Image] | None,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
    ) -> EngineResult:
        if not self.is_ready() or self._pup is None or self._sd is None:
            raise ServerError("model is still loading", status_code=503)
        with self._lock:
            try:
                caption = self._pup.upsample(prompt, images=images)
                png = self._sd.generate(
                    prompt=caption,
                    width=width,
                    height=height,
                    seed=seed,
                    steps=steps,
                    images=images,
                )
            except ServerError:
                raise
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc
        out_w, out_h = _png_size(png)
        return EngineResult(
            png=png,
            revised_prompt=caption,
            width=width if width is not None else out_w,
            height=height if height is not None else out_h,
        )
```

Remove all torch/diffusers helpers (`_use_fp8`, `_cached_repo`, `_fp8_weight_path`, `_load_prompt_upsampler`, `DiffusersEngine`).

- [ ] **Step 4: Run engine tests**

Run: `.venv/bin/python -m pytest tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/engine.py tests/test_engine.py
git commit -m "feat: GGUFEngine sequences pup then sd.cpp"
```

---

### Task 7: Wire serve + CLI (no in-process fallback)

**Files:**
- Modify: `src/flux3/serve.py`
- Modify: `src/flux3/cli.py`
- Modify: `tests/test_cli.py` (`test_connection_refused_falls_back_to_local`)

Keep `http_client_factory=lambda: None` as a **test-only** hook that still uses `engine_factory` (existing generate/edit CLI tests). Production `app = build_app()` uses real httpx; connection refused must not call `engine_factory`.

- [ ] **Step 1: Change the refused-connection test**

In `tests/test_cli.py` replace `test_connection_refused_falls_back_to_local` with:

```python
def test_connection_refused_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    local_engine = FakeEngine()
    import httpx

    class Refused:
        def get(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

        def post(self, *args, **kwargs):
            raise httpx.ConnectError("refused")

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: Refused(),
            base_url_factory=lambda: "http://100.64.0.1:3333",
        ),
        ["generate", "local"],
    )
    assert result.exit_code == 1, result.output
    assert not local_engine.generate_calls
    text = f"{result.stderr}{result.output}".lower()
    assert "flux3 serve" in text
```

- [ ] **Step 2: Run that test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_cli.py::test_connection_refused_exits_1 -v`

Expected: FAIL (still exit 0 / local generate).

- [ ] **Step 3: Update `cli.py` resolve + `serve.py`**

In `src/flux3/cli.py`:

- `default_engine` should import `GGUFEngine` (only used when tests pass `http_client_factory=None`).
- `resolve()`: if `http_client_factory is None`, keep current test hook (`return None, None, engine_factory()`).
- If `wait_for_server` returns False (nothing listening): `raise ServerError("start flux3 serve", status_code=503)` — do **not** call `engine_factory()`.
- If Tailscale lookup fails while building the base URL, raise that error (do not load a local engine).

`resolve()` target:

```python
    def resolve() -> tuple[httpx.Client | None, str | None, Engine | None]:
        if http_client_factory is None:
            return None, None, engine_factory()
        client = http_client_factory() if http_client_factory else httpx.Client()
        base = base_url_factory()
        if wait_for_server(client, base, wait_s=wait_s, poll_s=poll_s):
            return client, base, None
        raise ServerError("start flux3 serve", status_code=503)
```

Note: today `http_client_factory: Callable[[], httpx.Client | None] | None = None` and `if http_client_factory is None: use real Client`. Tests pass `lambda: None` meaning “no HTTP”. Distinguish:

- `http_client_factory is None` → production: real `httpx.Client()`, then health-check; refuse → ServerError
- `http_client_factory is not None` and returns `None` → tests: local `engine_factory()`
- `http_client_factory` returns a client → use it

```python
    def resolve() -> tuple[httpx.Client | None, str | None, Engine | None]:
        if http_client_factory is not None:
            client = http_client_factory()
            if client is None:
                return None, None, engine_factory()
        else:
            client = httpx.Client()
        base = base_url_factory()
        if wait_for_server(client, base, wait_s=wait_s, poll_s=poll_s):
            return client, base, None
        raise ServerError("start flux3 serve", status_code=503)
```

`default_engine`:

```python
def default_engine() -> Engine:
    from flux3.engine import GGUFEngine

    engine = GGUFEngine()
    engine.load()
    return engine
```

(Unused in production CLI after this change; keep for the test hook.)

`src/flux3/serve.py`:

```python
from flux3.engine import GGUFEngine
...
def run_serve(*, port: int, engine=None) -> None:
    host = tailscale_ipv4()
    engine = engine or GGUFEngine()
    app = create_app(engine)

    def _load() -> None:
        try:
            engine.load()
        except Exception:
            import logging
            logging.exception("engine load failed")
            os._exit(1)

    threading.Thread(target=_load, daemon=True).start()
    uvicorn.run(app, host=host, port=port)
```

On process exit, `GGUFEngine.close` via atexit stops children.

- [ ] **Step 4: Run CLI + API tests**

Run: `.venv/bin/python -m pytest tests/test_cli.py tests/test_api.py tests/test_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/cli.py src/flux3/serve.py tests/test_cli.py
git commit -m "feat: serve GGUFEngine and require flux3 serve for CLI"
```

---

### Task 8: GPU tests and full unit suite

**Files:**
- Modify: `tests/test_gpu.py`

- [ ] **Step 1: Point live tests at `GGUFEngine`, drop torch**

Replace `tests/test_gpu.py`:

```python
import os

import pytest
from PIL import Image

from flux3.engine import GGUFEngine

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("FLUX3_GPU_TESTS"):
        pytest.skip("set FLUX3_GPU_TESTS=1 to run live Klein tests")
    eng = GGUFEngine()
    eng.load()
    yield eng
    eng.close()


def test_live_generate(engine, tmp_path):
    result = engine.generate(
        "a red bicycle leaning on a white wall",
        width=256,
        height=256,
        seed=1,
        steps=4,
    )
    image = Image.open(__import__("io").BytesIO(result.png))
    assert image.size[0] > 0
    assert result.revised_prompt
    (tmp_path / "gen.png").write_bytes(result.png)


def test_live_edit(engine, tmp_path):
    gen = engine.generate(
        "a dog sitting on grass, afternoon sun",
        width=256,
        height=256,
        seed=2,
        steps=4,
    )
    ref = Image.open(__import__("io").BytesIO(gen.png)).convert("RGB")
    result = engine.edit(
        "put a red bandana around the dog's neck",
        [ref],
        width=None,
        height=None,
        seed=2,
        steps=4,
    )
    image = Image.open(__import__("io").BytesIO(result.png))
    assert image.size[0] > 0
    (tmp_path / "edit.png").write_bytes(result.png)
```

Grep the repo for `DiffusersEngine`, `torch`, `diffusers`, `FLUX3_DEVICE`, `_use_fp8`. Remove leftover imports.

- [ ] **Step 2: Run the full unit suite (no gpu)**

Run: `.venv/bin/python -m pytest -q`

Expected: all non-gpu tests PASS. Failures from leftover Diffusers imports must be fixed in this task.

- [ ] **Step 3: Commit**

```bash
git add tests/test_gpu.py src tests
git commit -m "test: point GPU smoke at GGUFEngine"
```

---

### Task 9: Build script and README

**Files:**
- Create: `scripts/build-engines.sh`
- Modify: `README.md`

- [ ] **Step 1: Add `scripts/build-engines.sh`**

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
mkdir -p "$ROOT/vendor" "$ROOT/bin"

LLAMA_COMMIT="d4c345d6c4c0396be18b5878fbf78359124a68bf"
SD_COMMIT="58bb3c1b1cd4749e94e39f537e9adfce295dcaee"

if [[ ! -d "$ROOT/vendor/llama.cpp/.git" ]]; then
  git clone https://github.com/ggml-org/llama.cpp "$ROOT/vendor/llama.cpp"
fi
git -C "$ROOT/vendor/llama.cpp" fetch --depth 1 origin "$LLAMA_COMMIT"
git -C "$ROOT/vendor/llama.cpp" checkout --detach "$LLAMA_COMMIT"
cmake -S "$ROOT/vendor/llama.cpp" -B "$ROOT/vendor/llama.cpp/build" \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$ROOT/vendor/llama.cpp/build" --target llama-server -j"$(nproc)"
cp "$ROOT/vendor/llama.cpp/build/bin/llama-server" "$ROOT/bin/llama-server"

if [[ ! -d "$ROOT/vendor/stable-diffusion.cpp/.git" ]]; then
  git clone https://github.com/leejet/stable-diffusion.cpp "$ROOT/vendor/stable-diffusion.cpp"
fi
git -C "$ROOT/vendor/stable-diffusion.cpp" fetch --depth 1 origin "$SD_COMMIT"
git -C "$ROOT/vendor/stable-diffusion.cpp" checkout --detach "$SD_COMMIT"
cmake -S "$ROOT/vendor/stable-diffusion.cpp" -B "$ROOT/vendor/stable-diffusion.cpp/build" \
  -DSD_CUDA=ON \
  -DSD_BUILD_EXAMPLES=ON \
  -DSD_SERVER_BUILD_FRONTEND=OFF \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build "$ROOT/vendor/stable-diffusion.cpp/build" --target sd-server -j"$(nproc)"
# sd-server lands in build/bin (or build/bin/Release)
cp "$ROOT/vendor/stable-diffusion.cpp/build/bin/sd-server" "$ROOT/bin/sd-server" \
  || cp "$ROOT/vendor/stable-diffusion.cpp/build/bin/Release/sd-server" "$ROOT/bin/sd-server"

chmod +x "$ROOT/bin/llama-server" "$ROOT/bin/sd-server"
echo "built $ROOT/bin/llama-server and $ROOT/bin/sd-server"
```

`chmod +x scripts/build-engines.sh`

If `git fetch --depth 1 origin <sha>` fails (unadvertised), use `git fetch --depth 1 origin master && git fetch origin <sha> && git checkout --detach <sha>`.

- [ ] **Step 2: Rewrite README install/serve/config**

Replace Diffusers/torch/`HF_TOKEN`/in-process fallback with:

```markdown
# flux3

CLI and OpenAI-compatible HTTP API for **FLUX 3 Image Klein** via llama.cpp (prompt upsampler) and stable-diffusion.cpp (image GGUF). Binds Tailscale IPv4 only.

## Requirements

- Python 3.11+
- NVIDIA GPU, 24 GB+ VRAM, CUDA toolkit 13.4 at `/opt/cuda`
- cmake, git, C++ compiler
- [Tailscale](https://tailscale.com/) up
- `scripts/build-engines.sh` once (writes `bin/llama-server` and `bin/sd-server`)

AtomicChat GGUFs are ungated. `HF_TOKEN` is only needed if you rely on a local gated Klein `ae.safetensors` and it is missing (fallback downloads AtomicChat `vae/ae.safetensors`).

## Install

```bash
uv venv --python 3.12
uv sync --extra dev
source .venv/bin/activate
./scripts/build-engines.sh
```

## Serve (Tailscale only, port 3333, no auth)

```bash
export HF_HOME=/home/kwai/pods/flux3/.hf-cache
export HF_HUB_DISABLE_XET=1
unset HF_ENDPOINT
flux3 serve
```

`GET /health` is 503 until both children have loaded. CLI `generate` / `edit` need this server; they do not load models in-process.

## Config

| Variable | Default | Meaning |
|---|---|---|
| `HF_HOME` | HF default | GGUF cache |
| `FLUX3_PORT` | `3333` | Tailscale bind / CLI health |
| `FLUX3_BASE_URL` | `http://<tailscale-ip>:3333` | CLI override |
| `FLUX3_LLAMA_SERVER` | `bin/llama-server` | llama-server binary |
| `FLUX3_SD_SERVER` | `bin/sd-server` | sd-server binary |
```

Keep the existing CLI/API curl examples. Delete the “loads the model in-process” sentence.

- [ ] **Step 3: `uv lock` against the slim pyproject**

Run: `cd /home/kwai/pods/flux3 && uv lock`

Expected: lock without torch/diffusers/transformers.

Do not `uv sync` until cutover (next task) if a Diffusers serve is still running.

- [ ] **Step 4: Commit**

```bash
git add scripts/build-engines.sh README.md uv.lock pyproject.toml
git commit -m "docs: build llama.cpp and sd.cpp CUDA 13.4 engines"
```

---

### Task 10: Cutover

**Files:** none required (ops)

- [ ] **Step 1: Stop Diffusers serve**

In herdr pane `wN:p4`, if `flux3 serve` is the Diffusers process, Ctrl+C until the shell is idle.

- [ ] **Step 2: Sync the slim venv and build binaries**

```bash
cd /home/kwai/pods/flux3
uv sync --extra dev
./scripts/build-engines.sh
```

Expected: `bin/llama-server` and `bin/sd-server` exist; `python -c "import torch"` fails.

- [ ] **Step 3: Start GGUF serve**

In pane `wN:p4` (real GPU, not the bwrap sandbox):

```bash
source /home/kwai/pods/flux3/.venv/bin/activate
export HF_HOME=/home/kwai/pods/flux3/.hf-cache
export HF_HUB_DISABLE_XET=1
unset HF_ENDPOINT HF_HUB_OFFLINE
flux3 serve
```

Wait until `GET http://100.64.235.68:3333/health` is `{"status":"ok","model":"flux-3-klein"}`. First run downloads ~16 GB of GGUFs.

- [ ] **Step 4: Smoke generate**

```bash
python - <<'PY'
import json, urllib.request, base64, pathlib
url = "http://100.64.235.68:3333/v1/images/generations"
payload = json.dumps({
    "model": "flux-3-klein",
    "prompt": "a red cube on a white table, studio light",
    "size": "256x256",
    "n": 1,
    "steps": 4,
}).encode()
req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as r:
    body = json.loads(r.read())
pathlib.Path("/tmp/flux3-gguf-smoke.png").write_bytes(base64.b64decode(body["data"][0]["b64_json"]))
print("ok", len(body["data"][0]["revised_prompt"]))
PY
```

Expected: HTTP 200, non-empty `revised_prompt`, PNG written. Serve logs must not mention Diffusers.

- [ ] **Step 5: Commit only if leftover tracked files remain**

No commit unless code changed during cutover.

---

## Spec coverage

| Spec section | Task |
|---|---|
| Architecture / supervisor / localhost / GPU lock | 5, 6 |
| Weights table + VAE fallback | 2 |
| Pinned llama.cpp / sd.cpp / CUDA 13.4 | 1, 9 |
| llama-server argv, `/health` | 5 |
| sd-server argv, models/status ready | 5 |
| t2i/i2i pup payload | 3 |
| img_gen + poll + refs | 4 |
| generate/edit sequence + revised_prompt | 6 |
| CLI/API/health / no in-process fallback | 7 |
| Errors: missing binaries, download, empty caption, child crash | 2, 3, 5, 6 |
| Config env vars | 5, 9 |
| Slim Python deps | 1, 9 |
| Tests + GPU marker | 1–8 |
| Cutover | 10 |

## Type names (locked)

`WeightPaths`, `download_weights`, `PupClient.upsample`, `SdClient.generate`, `ChildServers`, `start_children`, `GGUFEngine` (`load` / `close` / `is_ready` / `generate` / `edit`), `EngineResult`.
