# Flux3 CLI + OpenAI-compatible API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship a Python CLI and OpenAI Images API that run local FLUX 3 Image Klein (Diffusers) for generate and edit, bound to Tailscale port 3333 with no auth.

**Architecture:** Injectable `Engine` protocol. FastAPI adapts OpenAI `/v1/images/generations` and `/v1/images/edits`. Typer CLI calls the server when healthy, otherwise loads the engine in-process. `DiffusersEngine` wraps `ModularPipeline` with a `threading.Lock`. Tests use `FakeEngine` (1×1 PNG); CI never downloads weights.

**Tech Stack:** Python 3.11+, Diffusers ≥0.42, FastAPI, uvicorn, Typer, httpx, Pillow, PyTorch CUDA, pytest, uv.

---

## File map

Create these files. Each has one job.

| File | Responsibility |
|---|---|
| `pyproject.toml` | package, deps, `flux3` script, pytest marker |
| `.gitignore` | venv, caches, `out.png` |
| `src/flux3/__init__.py` | version |
| `src/flux3/constants.py` | model id, port, size/steps limits |
| `src/flux3/sizes.py` | parse `WIDTHxHEIGHT` |
| `src/flux3/errors.py` | `InvalidRequestError`, `ServerError`, OpenAI JSON envelope |
| `src/flux3/schemas.py` | shared request parsing for API + CLI |
| `src/flux3/engine.py` | `Engine` protocol, `EngineResult`, `DiffusersEngine` |
| `src/flux3/api.py` | `create_app(engine)` |
| `src/flux3/tailscale.py` | `tailscale ip -4` |
| `src/flux3/cli.py` | Typer `generate` / `edit` / `serve` |
| `tests/fake_engine.py` | in-memory engine for tests |
| `tests/conftest.py` | tiny PNG, TestClient fixtures |
| `tests/test_sizes.py` | size parse |
| `tests/test_schemas.py` | request validation |
| `tests/test_api.py` | HTTP routes |
| `tests/test_tailscale.py` | Tailscale IP helper |
| `tests/test_cli.py` | CLI |
| `tests/test_engine.py` | DiffusersEngine load/lock with mocks |
| `tests/test_gpu.py` | optional live Klein |
| `README.md` | install, HF token, Tailscale, examples |

---

### Task 1: Scaffold the package

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/flux3/__init__.py`
- Create: `src/flux3/constants.py`

- [ ] **Step 1: Write project metadata and constants**

`.gitignore`:

```
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
dist/
*.egg-info/
out.png
.coverage
```

`src/flux3/__init__.py`:

```python
__version__ = "0.1.0"
```

`src/flux3/constants.py`:

```python
MODEL_ID = "flux-3-klein"
HF_MODEL_ID = "black-forest-labs/flux-3-image-klein"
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
```

`pyproject.toml`:

```toml
[project]
name = "flux3"
version = "0.1.0"
description = "CLI and OpenAI-compatible API for local FLUX 3 Image Klein"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
  "diffusers>=0.42.0",
  "transformers>=4.51.0",
  "accelerate>=1.0.0",
  "huggingface-hub>=0.26.0",
  "torch>=2.5.0",
  "torchvision>=0.20.0",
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
markers = [
  "gpu: needs CUDA and downloaded Klein weights",
]
```

- [ ] **Step 2: Install editable with dev extras**

Run: `uv venv && uv pip install -e ".[dev]"`

If `uv` is missing, `python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev]"`. PyTorch CUDA wheels can wait until Task 12; CPU torch is enough for unit tests.

Expected: package imports.

- [ ] **Step 3: Commit**

```bash
git add pyproject.toml .gitignore src/flux3/__init__.py src/flux3/constants.py
git commit -m "chore: scaffold flux3 package metadata and constants"
```

---

### Task 2: Parse `WIDTHxHEIGHT`

**Files:**
- Create: `tests/test_sizes.py`
- Create: `src/flux3/sizes.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from flux3.sizes import SizeError, parse_size


def test_parse_1024_square():
    assert parse_size("1024x1024") == (1024, 1024)


def test_parse_landscape():
    assert parse_size("1280x720") == (1280, 720)


def test_rejects_not_multiple_of_16():
    with pytest.raises(SizeError, match="multiple of 16"):
        parse_size("1000x1000")


def test_rejects_too_small():
    with pytest.raises(SizeError, match="at least 64"):
        parse_size("32x32")


def test_rejects_garbage():
    with pytest.raises(SizeError, match="WIDTHxHEIGHT"):
        parse_size("big")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sizes.py -v`

Expected: FAIL with `ModuleNotFoundError: flux3.sizes`

- [ ] **Step 3: Write minimal implementation**

`src/flux3/sizes.py`:

```python
from __future__ import annotations

import re

from flux3.constants import DIM_MULTIPLE, MIN_DIM


class SizeError(ValueError):
    pass


_SIZE = re.compile(r"^(\d+)x(\d+)$")


def parse_size(value: str) -> tuple[int, int]:
    match = _SIZE.fullmatch(value.strip())
    if not match:
        raise SizeError("size must be WIDTHxHEIGHT, for example 1024x1024")
    width, height = int(match.group(1)), int(match.group(2))
    if width < MIN_DIM or height < MIN_DIM:
        raise SizeError(f"width and height must be at least {MIN_DIM}")
    if width % DIM_MULTIPLE or height % DIM_MULTIPLE:
        raise SizeError(f"width and height must be a multiple of {DIM_MULTIPLE}")
    return width, height
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sizes.py -v`

Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add tests/test_sizes.py src/flux3/sizes.py
git commit -m "feat: parse OpenAI-style WIDTHxHEIGHT sizes"
```

---

### Task 3: OpenAI error envelope

**Files:**
- Create: `tests/test_errors.py`
- Create: `src/flux3/errors.py`

- [ ] **Step 1: Write the failing tests**

```python
from flux3.errors import InvalidRequestError, ServerError, error_body


def test_invalid_request_envelope_sets_param():
    err = InvalidRequestError("n must be 1", param="n")
    assert error_body(err) == {
        "error": {
            "message": "n must be 1",
            "type": "invalid_request_error",
            "param": "n",
            "code": None,
        }
    }
    assert err.status_code == 400


def test_server_error_defaults_to_500():
    err = ServerError("pipeline crashed")
    body = error_body(err)
    assert body["error"]["type"] == "server_error"
    assert err.status_code == 500


def test_loading_error_is_503():
    err = ServerError("model is still loading", status_code=503)
    assert err.status_code == 503
    assert error_body(err)["error"]["type"] == "server_error"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_errors.py -v`

Expected: FAIL with `ModuleNotFoundError: flux3.errors`

- [ ] **Step 3: Write minimal implementation**

`src/flux3/errors.py`:

```python
from __future__ import annotations


class Flux3Error(Exception):
    def __init__(
        self,
        message: str,
        *,
        type: str,
        param: str | None = None,
        status_code: int,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.type = type
        self.param = param
        self.status_code = status_code


class InvalidRequestError(Flux3Error):
    def __init__(self, message: str, *, param: str | None = None) -> None:
        super().__init__(
            message,
            type="invalid_request_error",
            param=param,
            status_code=400,
        )


class ServerError(Flux3Error):
    def __init__(self, message: str, *, status_code: int = 500) -> None:
        super().__init__(
            message,
            type="server_error",
            param=None,
            status_code=status_code,
        )


def error_body(exc: Flux3Error) -> dict:
    return {
        "error": {
            "message": exc.message,
            "type": exc.type,
            "param": exc.param,
            "code": None,
        }
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_errors.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_errors.py src/flux3/errors.py
git commit -m "feat: add OpenAI-shaped error envelope"
```

---

### Task 4: Shared request validation

**Files:**
- Create: `tests/test_schemas.py`
- Create: `src/flux3/schemas.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from flux3.errors import InvalidRequestError
from flux3.schemas import ImageRequest, parse_image_request


def test_generate_defaults():
    req = parse_image_request({"prompt": "a fox"}, default_size="1024x1024")
    assert req == ImageRequest(
        prompt="a fox",
        width=1024,
        height=1024,
        seed=None,
        steps=16,
    )


def test_edit_omits_size_when_missing():
    req = parse_image_request({"prompt": "make it night"}, default_size=None)
    assert req.width is None and req.height is None


def test_rejects_empty_prompt():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request({"prompt": "  "}, default_size="1024x1024")
    assert exc.value.param == "prompt"


def test_rejects_n_not_one():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request({"prompt": "x", "n": 2}, default_size="1024x1024")
    assert exc.value.param == "n"


def test_rejects_unknown_model():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "model": "dall-e-3"}, default_size="1024x1024"
        )
    assert exc.value.param == "model"


def test_rejects_url_response_format():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "response_format": "url"}, default_size="1024x1024"
        )
    assert exc.value.param == "response_format"


def test_rejects_steps_out_of_range():
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request({"prompt": "x", "steps": 50}, default_size="1024x1024")
    assert exc.value.param == "steps"


def test_ignores_unknown_fields():
    req = parse_image_request(
        {"prompt": "x", "quality": "hd", "style": "vivid"},
        default_size="1024x1024",
    )
    assert req.prompt == "x"


def test_parses_stringy_multipart_numbers():
    req = parse_image_request(
        {"prompt": "x", "n": "1", "seed": "7", "steps": "8"},
        default_size="1024x1024",
    )
    assert req.seed == 7 and req.steps == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_schemas.py -v`

Expected: FAIL with `ModuleNotFoundError: flux3.schemas`

- [ ] **Step 3: Write minimal implementation**

`src/flux3/schemas.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from flux3.constants import (
    DEFAULT_STEPS,
    MAX_STEPS,
    MIN_STEPS,
    MODEL_ID,
)
from flux3.errors import InvalidRequestError
from flux3.sizes import SizeError, parse_size


@dataclass(frozen=True)
class ImageRequest:
    prompt: str
    width: int | None
    height: int | None
    seed: int | None
    steps: int


def _as_int(value: object, *, param: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise InvalidRequestError(f"{param} must be an integer", param=param)
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidRequestError(f"{param} must be an integer", param=param) from exc


def parse_image_request(
    data: dict,
    *,
    default_size: str | None,
) -> ImageRequest:
    prompt = data.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise InvalidRequestError("prompt is required", param="prompt")

    model = data.get("model")
    if model is not None and model != MODEL_ID:
        raise InvalidRequestError(
            f"model must be {MODEL_ID}",
            param="model",
        )

    if "n" in data and data["n"] is not None:
        n = _as_int(data["n"], param="n")
        if n != 1:
            raise InvalidRequestError("n must be 1", param="n")

    response_format = data.get("response_format")
    if response_format is not None and response_format != "b64_json":
        raise InvalidRequestError(
            "response_format must be b64_json",
            param="response_format",
        )

    seed = None
    if data.get("seed") is not None:
        seed = _as_int(data["seed"], param="seed")

    steps = DEFAULT_STEPS
    if data.get("steps") is not None:
        steps = _as_int(data["steps"], param="steps")
        if steps < MIN_STEPS or steps > MAX_STEPS:
            raise InvalidRequestError(
                f"steps must be between {MIN_STEPS} and {MAX_STEPS}",
                param="steps",
            )

    size_value = data.get("size") or default_size
    width = height = None
    if size_value is not None:
        try:
            width, height = parse_size(str(size_value))
        except SizeError as exc:
            raise InvalidRequestError(str(exc), param="size") from exc

    return ImageRequest(
        prompt=prompt.strip(),
        width=width,
        height=height,
        seed=seed,
        steps=steps,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_schemas.py tests/test_sizes.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_schemas.py src/flux3/schemas.py
git commit -m "feat: validate generate and edit request fields"
```

---

### Task 5: Fake engine and pytest fixtures

**Files:**
- Create: `src/flux3/engine.py` (protocol + result only; real Diffusers class in Task 12)
- Create: `tests/fake_engine.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write protocol, fake, and a tiny characterization test**

`tests/test_fake_engine.py`:

```python
from io import BytesIO

from PIL import Image

from tests.fake_engine import FakeEngine, LoadingEngine


def test_fake_generate_returns_png_and_caption():
    engine = FakeEngine()
    result = engine.generate("a fox", width=1024, height=1024, seed=1, steps=16)
    image = Image.open(BytesIO(result.png))
    assert image.size == (1, 1)
    assert result.revised_prompt.startswith("upsampled:")
    assert result.width == 1024 and result.height == 1024
    assert engine.is_ready() is True


def test_loading_engine_is_not_ready():
    assert LoadingEngine().is_ready() is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_fake_engine.py -v`

Expected: FAIL importing `flux3.engine` / `tests.fake_engine`

- [ ] **Step 3: Write protocol, result, fake**

`src/flux3/engine.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image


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
```

`tests/fake_engine.py`:

```python
from __future__ import annotations

from io import BytesIO

from PIL import Image

from flux3.engine import EngineResult
from flux3.errors import ServerError


def tiny_png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (1, 1), (255, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


class FakeEngine:
    def __init__(self) -> None:
        self.generate_calls: list[dict] = []
        self.edit_calls: list[dict] = []

    def is_ready(self) -> bool:
        return True

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
    ) -> EngineResult:
        self.generate_calls.append(
            {"prompt": prompt, "width": width, "height": height, "seed": seed, "steps": steps}
        )
        return EngineResult(
            png=tiny_png_bytes(),
            revised_prompt=f"upsampled: {prompt}",
            width=width,
            height=height,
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
        self.edit_calls.append(
            {
                "prompt": prompt,
                "n_images": len(images),
                "width": width,
                "height": height,
                "seed": seed,
                "steps": steps,
            }
        )
        if width is None or height is None:
            width, height = images[0].size
        return EngineResult(
            png=tiny_png_bytes(),
            revised_prompt=f"upsampled: {prompt}",
            width=width,
            height=height,
        )


class LoadingEngine(FakeEngine):
    def is_ready(self) -> bool:
        return False

    def generate(self, *args, **kwargs) -> EngineResult:
        raise ServerError("model is still loading", status_code=503)

    def edit(self, *args, **kwargs) -> EngineResult:
        raise ServerError("model is still loading", status_code=503)


class BoomEngine(FakeEngine):
    def generate(self, *args, **kwargs) -> EngineResult:
        raise ServerError("pipeline crashed", status_code=500)

    def edit(self, *args, **kwargs) -> EngineResult:
        raise ServerError("pipeline crashed", status_code=500)
```

`tests/conftest.py`:

```python
from io import BytesIO

import pytest
from PIL import Image


@pytest.fixture
def red_png_file():
    buf = BytesIO()
    Image.new("RGB", (64, 64), (255, 0, 0)).save(buf, format="PNG")
    buf.seek(0)
    buf.name = "red.png"
    return buf
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_fake_engine.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/engine.py tests/fake_engine.py tests/conftest.py tests/test_fake_engine.py
git commit -m "feat: add injectable engine protocol and fake engine"
```

---

### Task 6: Health and models routes

**Files:**
- Create: `tests/test_api.py`
- Create: `src/flux3/api.py`

- [ ] **Step 1: Write the failing tests**

```python
from fastapi.testclient import TestClient

from flux3.api import create_app
from flux3.constants import MODEL_ID
from tests.fake_engine import FakeEngine, LoadingEngine


def test_health_ok_when_ready():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": MODEL_ID}


def test_health_503_when_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "loading"}


def test_models_lists_klein():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL_ID


def test_ignores_authorization_header():
    client = TestClient(create_app(FakeEngine()))
    response = client.get("/v1/models", headers={"Authorization": "Bearer sk-test"})
    assert response.status_code == 200
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`

Expected: FAIL with `ModuleNotFoundError: flux3.api`

- [ ] **Step 3: Write create_app with health and models**

`src/flux3/api.py`:

```python
from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from flux3.constants import MODEL_ID
from flux3.engine import Engine
from flux3.errors import Flux3Error, error_body


def create_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="flux3")
    app.state.engine = engine

    @app.exception_handler(Flux3Error)
    async def flux3_error(_, exc: Flux3Error) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=error_body(exc))

    @app.get("/health")
    async def health() -> JSONResponse:
        if not engine.is_ready():
            return JSONResponse(status_code=503, content={"status": "loading"})
        return JSONResponse({"status": "ok", "model": MODEL_ID})

    @app.get("/v1/models")
    async def models() -> dict:
        return {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "owned_by": "black-forest-labs",
                }
            ],
        }

    return app
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/api.py
git commit -m "feat: add /health and /v1/models"
```

---

### Task 7: `POST /v1/images/generations`

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/api.py`

- [ ] **Step 1: Append failing generate tests to `tests/test_api.py`**

```python
import base64
from io import BytesIO

from PIL import Image

from tests.fake_engine import BoomEngine, FakeEngine, LoadingEngine


def test_generate_returns_b64_png_and_revised_prompt():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "a red fox", "seed": 3},
    )
    assert response.status_code == 200
    body = response.json()
    png = base64.b64decode(body["data"][0]["b64_json"])
    assert Image.open(BytesIO(png)).size == (1, 1)
    assert body["data"][0]["revised_prompt"] == "upsampled: a red fox"
    assert body["size"] == "1024x1024"
    assert body["output_format"] == "png"
    assert engine.generate_calls[0]["width"] == 1024
    assert "url" not in body["data"][0]


def test_generate_rejects_n_greater_than_one():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x", "n": 2},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "n"
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_generate_503_while_loading():
    client = TestClient(create_app(LoadingEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_generate_500_on_pipeline_crash():
    client = TestClient(create_app(BoomEngine()))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x"},
    )
    assert response.status_code == 500
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `pytest tests/test_api.py::test_generate_returns_b64_png_and_revised_prompt -v`

Expected: FAIL 404 (route missing)

- [ ] **Step 3: Add generate route and image response helper**

Add to `src/flux3/api.py`:

```python
import base64
import time

from fastapi import Request

from flux3.errors import ServerError
from flux3.schemas import parse_image_request


def _image_payload(result) -> dict:
    return {
        "created": int(time.time()),
        "data": [
            {
                "b64_json": base64.b64encode(result.png).decode("ascii"),
                "revised_prompt": result.revised_prompt,
            }
        ],
        "size": f"{result.width}x{result.height}",
        "output_format": "png",
    }


def _require_ready(engine: Engine) -> None:
    if not engine.is_ready():
        raise ServerError("model is still loading", status_code=503)
```

Inside `create_app`, after the models route:

```python
    @app.post("/v1/images/generations")
    async def generations(payload: dict) -> dict:
        _require_ready(engine)
        req = parse_image_request(payload, default_size="1024x1024")
        result = await asyncio.to_thread(
            engine.generate,
            req.prompt,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
        )
        return _image_payload(result)
```

Add `import asyncio` at the top of `api.py`. `req.width` / `req.height` are ints here because `default_size` is set.

Keep the rest of `create_app` as in Task 6.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/api.py
git commit -m "feat: add OpenAI image generations endpoint"
```

---

### Task 8: `POST /v1/images/edits`

**Files:**
- Modify: `tests/test_api.py`
- Modify: `src/flux3/api.py`

- [ ] **Step 1: Append failing edit tests**

```python
from io import BytesIO

from PIL import Image


def _png_bytes(size=(64, 64)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (0, 255, 0)).save(buf, format="PNG")
    return buf.getvalue()


def test_edit_accepts_multipart_image():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "make it night"},
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert engine.edit_calls[0]["n_images"] == 1
    assert engine.edit_calls[0]["width"] is None
    assert response.json()["data"][0]["revised_prompt"] == "upsampled: make it night"


def test_edit_accepts_image_bracket_name_and_two_files():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "combine"},
        files=[
            ("image[]", ("a.png", _png_bytes(), "image/png")),
            ("image[]", ("b.png", _png_bytes((80, 80)), "image/png")),
        ],
    )
    assert response.status_code == 200
    assert engine.edit_calls[0]["n_images"] == 2


def test_edit_rejects_more_than_ten_images():
    client = TestClient(create_app(FakeEngine()))
    files = [("image", (f"{i}.png", _png_bytes(), "image/png")) for i in range(11)]
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=files,
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"


def test_edit_rejects_mask():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/images/edits",
        data={"prompt": "x"},
        files=[
            ("image", ("a.png", _png_bytes(), "image/png")),
            ("mask", ("m.png", _png_bytes(), "image/png")),
        ],
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "mask"


def test_edit_requires_image():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/images/edits", data={"prompt": "x"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "image"
```

- [ ] **Step 2: Run the new tests to verify they fail**

Run: `pytest tests/test_api.py::test_edit_accepts_multipart_image -v`

Expected: FAIL 404

- [ ] **Step 3: Add edits route**

Add imports in `src/flux3/api.py`:

```python
from io import BytesIO

from PIL import Image

from flux3.constants import MAX_EDIT_IMAGES
from flux3.errors import InvalidRequestError
```

Inside `create_app`:

```python
    @app.post("/v1/images/edits")
    async def edits(request: Request) -> dict:
        _require_ready(engine)
        form = await request.form()
        if form.get("mask") is not None:
            raise InvalidRequestError("mask is not supported", param="mask")
        files = list(form.getlist("image")) + list(form.getlist("image[]"))
        if not files:
            raise InvalidRequestError("at least one image is required", param="image")
        if len(files) > MAX_EDIT_IMAGES:
            raise InvalidRequestError(
                f"at most {MAX_EDIT_IMAGES} images are allowed",
                param="image",
            )
        images: list[Image.Image] = []
        for item in files:
            raw = await item.read()
            images.append(Image.open(BytesIO(raw)).convert("RGB"))
        payload = {
            "prompt": form.get("prompt"),
            "model": form.get("model"),
            "n": form.get("n"),
            "size": form.get("size"),
            "seed": form.get("seed"),
            "steps": form.get("steps"),
            "response_format": form.get("response_format"),
        }
        req = parse_image_request(payload, default_size=None)
        result = await asyncio.to_thread(
            engine.edit,
            req.prompt,
            images,
            width=req.width,
            height=req.height,
            seed=req.seed,
            steps=req.steps,
        )
        return _image_payload(result)
```

Starlette `UploadFile.read` is async; `form.getlist` values may be `str` or `UploadFile`. Only treat objects with `.read` as files:

```python
        files = [
            item
            for key in ("image", "image[]")
            for item in form.getlist(key)
            if hasattr(item, "read")
        ]
```

Use that list comprehension instead of the naive `getlist` concat.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_api.py src/flux3/api.py
git commit -m "feat: add OpenAI image edits endpoint"
```

---

### Task 9: Tailscale IPv4 helper

**Files:**
- Create: `tests/test_tailscale.py`
- Create: `src/flux3/tailscale.py`

- [ ] **Step 1: Write the failing tests**

```python
import subprocess

import pytest

from flux3.errors import ServerError
from flux3.tailscale import tailscale_ipv4


def test_reads_first_ipv4_line(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout="100.64.1.2\n100.64.1.3\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert tailscale_ipv4() == "100.64.1.2"


def test_missing_binary(monkeypatch):
    def fake_run(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ServerError, match="Tailscale"):
        tailscale_ipv4()


def test_nonzero_exit(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=1, stdout="", stderr="failed"
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ServerError, match="Tailscale"):
        tailscale_ipv4()


def test_empty_stdout(monkeypatch):
    def fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=args[0], returncode=0, stdout="\n", stderr=""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(ServerError, match="Tailscale"):
        tailscale_ipv4()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_tailscale.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.tailscale`

- [ ] **Step 3: Write implementation**

`src/flux3/tailscale.py`:

```python
from __future__ import annotations

import subprocess

from flux3.errors import ServerError


def tailscale_ipv4() -> str:
    try:
        completed = subprocess.run(
            ["tailscale", "ip", "-4"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except FileNotFoundError as exc:
        raise ServerError(
            "Tailscale is not installed; install it and run `tailscale up`",
            status_code=503,
        ) from exc
    if completed.returncode != 0:
        raise ServerError(
            "Tailscale has no IPv4 address; run `tailscale up`",
            status_code=503,
        )
    first = completed.stdout.strip().splitlines()
    if not first or not first[0].strip():
        raise ServerError(
            "Tailscale has no IPv4 address; run `tailscale up`",
            status_code=503,
        )
    return first[0].strip()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_tailscale.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add tests/test_tailscale.py src/flux3/tailscale.py
git commit -m "feat: resolve Tailscale IPv4 for serve bind"
```

---

### Task 10: CLI generate and edit

**Files:**
- Create: `tests/test_cli.py`
- Create: `src/flux3/cli.py`

CLI must: validate locally (exit 2), prefer HTTP when `/health` is 200, poll 503, fall back on connection refused, write `-o` (default `out.png`), print path, `--verbose` metadata on stderr.

Inject dependencies on a Typer app factory so tests do not load Diffusers.

- [ ] **Step 1: Write the failing tests**

```python
from pathlib import Path

from typer.testing import CliRunner

from flux3.api import create_app
from flux3.cli import build_app
from tests.fake_engine import FakeEngine, LoadingEngine


runner = CliRunner()


def test_generate_writes_default_out_png(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    engine = FakeEngine()
    result = runner.invoke(
        build_app(engine_factory=lambda: engine, http_client_factory=lambda: None),
        ["generate", "a fox"],
    )
    assert result.exit_code == 0, result.output
    assert Path("out.png").is_file()
    assert "out.png" in result.stdout
    assert engine.generate_calls[0]["prompt"] == "a fox"


def test_edit_requires_image(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        build_app(engine_factory=lambda: FakeEngine(), http_client_factory=lambda: None),
        ["edit", "make it night"],
    )
    assert result.exit_code == 2
    assert "image" in result.stderr.lower() or "image" in result.output.lower()


def test_edit_writes_output(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from tests.fake_engine import tiny_png_bytes

    img = tmp_path / "dog.png"
    img.write_bytes(tiny_png_bytes())
    engine = FakeEngine()
    result = runner.invoke(
        build_app(engine_factory=lambda: engine, http_client_factory=lambda: None),
        ["edit", "bandana", "--image", str(img), "-o", "edited.png"],
    )
    assert result.exit_code == 0, result.output
    assert Path("edited.png").is_file()
    assert engine.edit_calls[0]["n_images"] == 1


def test_empty_prompt_exits_2(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        build_app(engine_factory=lambda: FakeEngine(), http_client_factory=lambda: None),
        ["generate", "   "],
    )
    assert result.exit_code == 2


def test_verbose_prints_revised_prompt(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(
        build_app(engine_factory=lambda: FakeEngine(), http_client_factory=lambda: None),
        ["generate", "a fox", "--verbose"],
    )
    assert result.exit_code == 0
    assert "upsampled:" in result.stderr


def test_uses_http_when_health_ok(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    local_engine = FakeEngine()
    api = create_app(server_engine)
    from fastapi.testclient import TestClient

    http = TestClient(api)

    class ClientAdapter:
        def get(self, url, **kwargs):
            path = url.split("http://test")[-1] if "://" in url else url
            # TestClient wants path
            from urllib.parse import urlparse

            parsed = urlparse(url) if "://" in url else None
            target = parsed.path if parsed else url
            return http.get(target)

        def post(self, url, **kwargs):
            from urllib.parse import urlparse

            target = urlparse(url).path
            return http.post(target, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "via server"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.generate_calls
    assert not local_engine.generate_calls
```

The HTTP adapter in the last test is brittle. Implement `build_app` so tests can pass `httpx.Client` with `ASGITransport`:

Replace `test_uses_http_when_health_ok` with:

```python
def test_uses_http_when_health_ok(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    local_engine = FakeEngine()
    api = create_app(server_engine)
    import httpx

    transport = httpx.ASGITransport(app=api)
    client = httpx.Client(transport=transport, base_url="http://test")
    result = runner.invoke(
        build_app(
            engine_factory=lambda: local_engine,
            http_client_factory=lambda: client,
            base_url_factory=lambda: "http://test",
        ),
        ["generate", "via server"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.generate_calls
    assert not local_engine.generate_calls
```

Add:

```python
def test_connection_refused_falls_back_to_local(tmp_path, monkeypatch):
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
    assert result.exit_code == 0, result.output
    assert local_engine.generate_calls
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.cli`

- [ ] **Step 3: Write CLI**

`src/flux3/cli.py`:

```python
from __future__ import annotations

import base64
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import typer
from PIL import Image

from flux3.constants import (
    DEFAULT_PORT,
    DEFAULT_SIZE,
    HEALTH_POLL_SEC,
    HEALTH_WAIT_SEC,
    MAX_EDIT_IMAGES,
)
from flux3.engine import Engine, EngineResult
from flux3.errors import Flux3Error, InvalidRequestError, ServerError
from flux3.schemas import parse_image_request
from flux3.tailscale import tailscale_ipv4


def _port() -> int:
    return int(os.environ.get("FLUX3_PORT", DEFAULT_PORT))


def default_base_url() -> str:
    if os.environ.get("FLUX3_BASE_URL"):
        return os.environ["FLUX3_BASE_URL"].rstrip("/")
    return f"http://{tailscale_ipv4()}:{_port()}"


def default_engine() -> Engine:
    from flux3.engine import DiffusersEngine

    engine = DiffusersEngine()
    engine.load()
    return engine


def _write_png(path: Path, png: bytes) -> None:
    path.write_bytes(png)
    typer.echo(str(path))


def _verbose(result: EngineResult, seed: int | None) -> None:
    typer.echo(f"seed={seed}", err=True)
    typer.echo(f"size={result.width}x{result.height}", err=True)
    typer.echo(result.revised_prompt, err=True)


def _exit_for(exc: Flux3Error) -> None:
    typer.echo(exc.message, err=True)
    raise typer.Exit(2 if isinstance(exc, InvalidRequestError) else 1)


def _health(client: httpx.Client, base: str) -> int | None:
    try:
        response = client.get(f"{base}/health", timeout=5.0)
    except httpx.ConnectError:
        return None
    except httpx.HTTPError as exc:
        raise ServerError(f"health check failed: {exc}", status_code=503) from exc
    return response.status_code


def wait_for_server(
    client: httpx.Client,
    base: str,
    *,
    wait_s: float = HEALTH_WAIT_SEC,
    poll_s: float = HEALTH_POLL_SEC,
) -> bool:
    """Return True if server became ready. False if nothing is listening."""
    deadline = time.monotonic() + wait_s
    saw_loading = False
    while time.monotonic() <= deadline:
        status = _health(client, base)
        if status is None:
            if saw_loading:
                time.sleep(poll_s)
                continue
            return False
        if status == 200:
            return True
        if status == 503:
            saw_loading = True
            time.sleep(poll_s)
            continue
        time.sleep(poll_s)
    raise ServerError("timed out waiting for the model to load", status_code=503)


def _result_from_http(response: httpx.Response) -> EngineResult:
    if response.status_code >= 400:
        body = response.json()
        err = body.get("error", {})
        message = err.get("message", response.text)
        param = err.get("param")
        if response.status_code == 400:
            raise InvalidRequestError(message, param=param)
        raise ServerError(message, status_code=response.status_code)
    payload = response.json()
    png = base64.b64decode(payload["data"][0]["b64_json"])
    size = payload.get("size", "0x0")
    width, height = (int(part) for part in size.split("x"))
    return EngineResult(
        png=png,
        revised_prompt=payload["data"][0].get("revised_prompt", ""),
        width=width,
        height=height,
    )


def build_app(
    *,
    engine_factory: Callable[[], Engine] = default_engine,
    http_client_factory: Callable[[], httpx.Client | None] | None = None,
    base_url_factory: Callable[[], str] = default_base_url,
    wait_s: float = HEALTH_WAIT_SEC,
    poll_s: float = HEALTH_POLL_SEC,
) -> typer.Typer:
    cli = typer.Typer(no_args_is_help=True, add_completion=False)

    def resolve() -> tuple[httpx.Client | None, str | None, Engine | None]:
        client = http_client_factory() if http_client_factory else httpx.Client()
        if client is None:
            return None, None, engine_factory()
        try:
            base = base_url_factory()
        except Flux3Error:
            return None, None, engine_factory()
        if wait_for_server(client, base, wait_s=wait_s, poll_s=poll_s):
            return client, base, None
        return None, None, engine_factory()

    @cli.command()
    def generate(
        prompt: str = typer.Argument(...),
        output: Path = typer.Option(Path("out.png"), "--output", "-o"),
        size: str = typer.Option(DEFAULT_SIZE, "--size"),
        seed: int | None = typer.Option(None, "--seed"),
        steps: int | None = typer.Option(None, "--steps"),
        verbose: bool = typer.Option(False, "--verbose"),
    ) -> None:
        try:
            body = {"prompt": prompt, "size": size, "response_format": "b64_json"}
            if seed is not None:
                body["seed"] = seed
            if steps is not None:
                body["steps"] = steps
            req = parse_image_request(body, default_size=DEFAULT_SIZE)
            client, base, engine = resolve()
            if client is not None and base is not None:
                result = _result_from_http(
                    client.post(f"{base}/v1/images/generations", json=body, timeout=600.0)
                )
            else:
                assert engine is not None
                result = engine.generate(
                    req.prompt,
                    width=req.width or 1024,
                    height=req.height or 1024,
                    seed=req.seed,
                    steps=req.steps,
                )
            _write_png(output, result.png)
            if verbose:
                _verbose(result, req.seed)
        except Flux3Error as exc:
            _exit_for(exc)

    @cli.command()
    def edit(
        prompt: str = typer.Argument(...),
        image: list[Path] = typer.Option(..., "--image", help="Reference image (repeatable)"),
        output: Path = typer.Option(Path("out.png"), "--output", "-o"),
        size: str | None = typer.Option(None, "--size"),
        seed: int | None = typer.Option(None, "--seed"),
        steps: int | None = typer.Option(None, "--steps"),
        verbose: bool = typer.Option(False, "--verbose"),
    ) -> None:
        try:
            if not image:
                raise InvalidRequestError("at least one --image is required", param="image")
            if len(image) > MAX_EDIT_IMAGES:
                raise InvalidRequestError(
                    f"at most {MAX_EDIT_IMAGES} images are allowed",
                    param="image",
                )
            body: dict = {"prompt": prompt, "response_format": "b64_json"}
            if size:
                body["size"] = size
            if seed is not None:
                body["seed"] = seed
            if steps is not None:
                body["steps"] = steps
            req = parse_image_request(body, default_size=None)
            client, base, engine = resolve()
            if client is not None and base is not None:
                files = [("image", (path.name, path.read_bytes(), "application/octet-stream")) for path in image]
                result = _result_from_http(
                    client.post(
                        f"{base}/v1/images/edits",
                        data={k: str(v) for k, v in body.items()},
                        files=files,
                        timeout=600.0,
                    )
                )
            else:
                assert engine is not None
                images = [Image.open(path).convert("RGB") for path in image]
                result = engine.edit(
                    req.prompt,
                    images,
                    width=req.width,
                    height=req.height,
                    seed=req.seed,
                    steps=req.steps,
                )
            _write_png(output, result.png)
            if verbose:
                _verbose(result, req.seed)
        except Flux3Error as exc:
            _exit_for(exc)

    return cli


app = build_app()
```

Do not add `serve` yet (Task 11).

Typer `--image` required: use `image: list[Path] = typer.Option(None, "--image")` and raise InvalidRequestError when missing, so exit code is 2 (Typer's default missing-option is 2 as well, but message must mention image).

Fix `edit` option:

```python
        image: list[Path] = typer.Option([], "--image"),
```

Then the `if not image` branch runs.

`http_client_factory: lambda: None` means skip HTTP and use local engine. `resolve` already handles `client is None`.

When `http_client_factory` is omitted, production uses `httpx.Client()`. `wait_for_server` on a dead Tailscale URL: `tailscale_ipv4()` may raise; catch and local-fallback. Already in `resolve`.

If Tailscale is up but nothing listens, `_health` returns `None` (`ConnectError`) → fallback. Good.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_cli.py -v`

Expected: PASS. If `edit` required-option fights Typer, adjust as above and re-run.

Also run: `pytest tests/test_api.py tests/test_schemas.py tests/test_sizes.py -v`

- [ ] **Step 5: Commit**

```bash
git add tests/test_cli.py src/flux3/cli.py
git commit -m "feat: add flux3 generate and edit CLI"
```

---

### Task 11: `flux3 serve`

**Files:**
- Create: `src/flux3/serve.py`
- Modify: `src/flux3/cli.py` (add serve command if missing)
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

```python
from flux3.errors import ServerError
from flux3.serve import run_serve


def test_serve_binds_tailscale_ip(monkeypatch):
    calls = {}

    def fake_ipv4():
        return "100.64.9.9"

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            calls["host"] = host
            calls["port"] = port
            calls["ready"] = app.state.engine.is_ready()

    class ImmediateEngine:
        def __init__(self):
            self.loaded = False

        def is_ready(self):
            return self.loaded

        def load(self):
            self.loaded = True

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", fake_ipv4)
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    monkeypatch.setattr("flux3.serve.DiffusersEngine", ImmediateEngine)

    run_serve(port=3333)
    assert calls["host"] == "100.64.9.9"
    assert calls["port"] == 3333
    # uvicorn starts before load finishes: engine not ready at run() call
    # load happens on a thread; ImmediateEngine.load is sync on that thread.
    # Assert host/port only if race is messy; join is required in implementation.


def test_serve_exits_without_tailscale(monkeypatch):
    def boom():
        raise ServerError("Tailscale has no IPv4 address; run `tailscale up`", status_code=503)

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", boom)
    try:
        run_serve(port=3333)
        assert False, "should have raised"
    except ServerError as exc:
        assert "Tailscale" in exc.message
```

The first test needs `run_serve` to call `uvicorn.run` with the Tailscale host **before** waiting for load, and to start `engine.load` on a daemon thread.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py::test_serve_binds_tailscale_ip tests/test_cli.py::test_serve_exits_without_tailscale -v`

Put those tests in `tests/test_serve.py` instead, so CLI tests stay focused.

Run: `pytest tests/test_serve.py -v`

Expected: FAIL `ModuleNotFoundError: flux3.serve`

- [ ] **Step 3: Write serve module and wire the command**

`src/flux3/serve.py`:

```python
from __future__ import annotations

import threading

import uvicorn

from flux3.api import create_app
from flux3.engine import DiffusersEngine
from flux3.tailscale import tailscale_ipv4


def run_serve(*, port: int, engine: DiffusersEngine | None = None) -> None:
    host = tailscale_ipv4()
    engine = engine or DiffusersEngine()
    app = create_app(engine)
    thread = threading.Thread(target=engine.load, daemon=True)
    thread.start()
    uvicorn.run(app, host=host, port=port)
```

`DiffusersEngine` does not exist yet. Add a stub on `src/flux3/engine.py` so serve imports:

```python
class DiffusersEngine:
    def __init__(self) -> None:
        self._ready = False

    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        raise ServerError(
            "DiffusersEngine.load is not implemented yet",
            status_code=503,
        )

    def generate(self, *args, **kwargs):
        raise ServerError("model is still loading", status_code=503)

    def edit(self, *args, **kwargs):
        raise ServerError("model is still loading", status_code=503)
```

Import `ServerError` in `engine.py`.

Add this command inside `build_app` in `src/flux3/cli.py` before `return cli`:

```python
    @cli.command()
    def serve(
        port: int = typer.Option(_port(), "--port"),
    ) -> None:
        from flux3.serve import run_serve

        try:
            run_serve(port=port)
        except Flux3Error as exc:
            _exit_for(exc)
```

Inject engine into `run_serve` for the bind test:

```python
def test_serve_binds_tailscale_ip(monkeypatch):
    calls = {}

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            calls["host"] = host
            calls["port"] = port

    class StubEngine:
        def is_ready(self):
            return False

        def load(self):
            pass

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    from flux3.serve import run_serve

    run_serve(port=3333, engine=StubEngine())
    assert calls == {"host": "100.64.9.9", "port": 3333}
```

Type `engine` as `Engine` with a `load` method. Define:

```python
class LoadableEngine(Engine, Protocol):
    def load(self) -> None: ...
```

Or type `engine: Any` in `run_serve` to keep v1 small:

```python
def run_serve(*, port: int, engine=None) -> None:
    host = tailscale_ipv4()
    engine = engine or DiffusersEngine()
    app = create_app(engine)
    threading.Thread(target=engine.load, daemon=True).start()
    uvicorn.run(app, host=host, port=port)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_serve.py tests/test_cli.py tests/test_api.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/serve.py src/flux3/engine.py src/flux3/cli.py tests/test_serve.py tests/test_cli.py
git commit -m "feat: add flux3 serve on Tailscale IPv4"
```

---

### Task 12: DiffusersEngine

**Files:**
- Modify: `src/flux3/engine.py`
- Create: `tests/test_engine.py`

Mock `diffusers` and `torch` so CI stays offline.

- [ ] **Step 1: Write the failing tests**

```python
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from flux3.engine import DiffusersEngine, EngineResult
from flux3.errors import ServerError


def _pipe_output(width=64, height=64, caption="caption"):
    image = Image.new("RGB", (width, height), (0, 0, 255))
    return {"images": [image], "prompt": caption}


def test_load_requires_cuda():
    engine = DiffusersEngine()
    with patch("flux3.engine.torch") as torch:
        torch.cuda.is_available.return_value = False
        with pytest.raises(ServerError, match="CUDA"):
            engine.load()


def test_generate_encodes_png_and_releases_lock():
    engine = DiffusersEngine()
    engine._ready = True
    engine._device = "cuda"
    pipe = MagicMock()
    pipe.return_value = _pipe_output(caption="long fox caption")
    engine._pipe = pipe
    result = engine.generate("a fox", width=1024, height=1024, seed=4, steps=16)
    assert isinstance(result, EngineResult)
    assert result.revised_prompt == "long fox caption"
    assert result.width == 1024
    Image.open(BytesIO(result.png))
    pipe.assert_called_once()
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_edit_passes_images():
    engine = DiffusersEngine()
    engine._ready = True
    engine._device = "cuda"
    pipe = MagicMock()
    pipe.return_value = _pipe_output(width=64, height=64)
    engine._pipe = pipe
    ref = Image.new("RGB", (64, 48), (1, 2, 3))
    engine.edit("night", [ref], width=None, height=None, seed=None, steps=16)
    kwargs = pipe.call_args.kwargs
    assert kwargs["image"][0].size == (64, 48)
    assert "height" not in kwargs or kwargs["height"] is None


def test_lock_released_on_crash():
    engine = DiffusersEngine()
    engine._ready = True
    engine._device = "cuda"
    pipe = MagicMock(side_effect=RuntimeError("CUDA out of memory"))
    engine._pipe = pipe
    with pytest.raises(ServerError) as exc:
        engine.generate("x", width=64, height=64, seed=None, steps=16)
    assert exc.value.status_code == 500
    assert engine._lock.acquire(blocking=False)
    engine._lock.release()


def test_fp8_true_on_ada(monkeypatch):
    from flux3.engine import _use_fp8

    class FakeTorch:
        class cuda:
            @staticmethod
            def get_device_capability():
                return (8, 9)

    assert _use_fp8(FakeTorch()) is True


def test_fp8_false_on_ampere():
    from flux3.engine import _use_fp8

    class FakeTorch:
        class cuda:
            @staticmethod
            def get_device_capability():
                return (8, 0)

    assert _use_fp8(FakeTorch()) is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_engine.py -v`

Expected: FAIL (`_use_fp8` missing / `DiffusersEngine.generate` not implemented)

- [ ] **Step 3: Implement DiffusersEngine**

Replace the stub in `src/flux3/engine.py` with the protocol, `EngineResult`, helpers, and class. Keep the Protocol and `EngineResult` from Task 5.

Full `src/flux3/engine.py`:

```python
from __future__ import annotations

import io
import os
import threading
from dataclasses import dataclass
from typing import Protocol

from PIL import Image

from flux3.constants import HF_MODEL_ID
from flux3.errors import ServerError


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


def _use_fp8(torch_mod) -> bool:
    major, minor = torch_mod.cuda.get_device_capability()
    return (major, minor) >= (8, 9)


def _png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


class DiffusersEngine:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ready = False
        self._pipe = None
        self._device = os.environ.get("FLUX3_DEVICE", "cuda")

    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        import torch
        from diffusers import ModularPipeline

        if self._device != "cuda" or not torch.cuda.is_available():
            raise ServerError(
                "CUDA is required (FLUX3_DEVICE=cuda)",
                status_code=503,
            )
        try:
            pipe = ModularPipeline.from_pretrained(HF_MODEL_ID)
            dtypes = {"vae": torch.float32, "default": torch.bfloat16}
            if _use_fp8(torch):
                try:
                    from diffusers import BFLQuantizationConfig, Flux3Transformer2DModel

                    transformer = Flux3Transformer2DModel.from_single_file(
                        f"https://huggingface.co/{HF_MODEL_ID}/blob/main/variants/fp8r/model.safetensors",
                        config=HF_MODEL_ID,
                        subfolder="transformer",
                        quantization_config=BFLQuantizationConfig(
                            compute_dtype=torch.bfloat16
                        ),
                        dtype=torch.bfloat16,
                    )
                    pipe.load_components(dtype=dtypes)
                    pipe.update_components(transformer=transformer)
                except Exception:
                    pipe.load_components(dtype=dtypes)
            else:
                pipe.load_components(dtype=dtypes)
            pipe.to("cuda")
        except ServerError:
            raise
        except Exception as exc:
            raise ServerError(
                f"failed to load Klein weights: {exc}",
                status_code=503,
            ) from exc
        self._pipe = pipe
        self._ready = True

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
        if not self._ready or self._pipe is None:
            raise ServerError("model is still loading", status_code=503)
        import torch

        kwargs: dict = {
            "prompt": prompt,
            "num_inference_steps": steps,
            "output": ["images", "prompt"],
        }
        if width is not None:
            kwargs["width"] = width
        if height is not None:
            kwargs["height"] = height
        if images:
            kwargs["image"] = images if len(images) > 1 else images[0]
        if seed is not None:
            kwargs["generator"] = torch.Generator(device="cuda").manual_seed(seed)
        with self._lock:
            try:
                out = self._pipe(**kwargs)
            except Exception as exc:
                raise ServerError(str(exc), status_code=500) from exc
        image = out["images"][0]
        caption = out["prompt"] if isinstance(out["prompt"], str) else str(out["prompt"])
        out_w, out_h = image.size
        return EngineResult(
            png=_png_bytes(image),
            revised_prompt=caption,
            width=out_w,
            height=out_h,
        )
```

Note: lock must wrap the `try` and release on exception. `with self._lock` does that. Tests that `acquire(blocking=False)` succeeds after a crash.

For `test_generate_encodes_png`, `engine._lock` must exist in `__init__`.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_engine.py tests/test_api.py tests/test_cli.py tests/test_serve.py -v`

Expected: PASS

If `pipe.to("cuda")` is invoked during generate tests, those tests set `_pipe` and `_ready` without `load()`, so they never call `to`. Good.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/engine.py tests/test_engine.py
git commit -m "feat: load Klein via Diffusers ModularPipeline"
```

---

### Task 13: Optional GPU tests

**Files:**
- Create: `tests/test_gpu.py`

- [ ] **Step 1: Write skipped-by-default GPU tests**

```python
import os

import pytest
from PIL import Image

from flux3.engine import DiffusersEngine

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("FLUX3_GPU_TESTS"):
        pytest.skip("set FLUX3_GPU_TESTS=1 to run live Klein tests")
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    eng = DiffusersEngine()
    eng.load()
    return eng


def test_live_generate(engine, tmp_path):
    result = engine.generate(
        "a red bicycle leaning on a white wall",
        width=1024,
        height=1024,
        seed=1,
        steps=4,
    )
    image = Image.open(__import__("io").BytesIO(result.png))
    assert image.size == (1024, 1024)
    assert result.revised_prompt
    (tmp_path / "gen.png").write_bytes(result.png)


def test_live_edit(engine, tmp_path):
    gen = engine.generate(
        "a dog sitting on grass, afternoon sun",
        width=1024,
        height=1024,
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

CI never sets `FLUX3_GPU_TESTS`, so collection may still import torch. Guard the skip **before** constructing the engine. `pytest -m gpu` without the env var skips. Default `pytest` excludes nothing unless we add:

In `pyproject.toml` pytest ini:

```toml
addopts = "-m 'not gpu'"
```

Add that so normal runs skip gpu tests without needing the env var. GPU tests then run with `pytest -m gpu` **and** `FLUX3_GPU_TESTS=1`.

Update `pyproject.toml` `addopts`.

- [ ] **Step 2: Run default suite (gpu tests excluded)**

Run: `pytest -v`

Expected: PASS, gpu tests deselected

- [ ] **Step 3: Commit**

```bash
git add tests/test_gpu.py pyproject.toml
git commit -m "test: add optional live Klein generate and edit"
```

---

### Task 14: README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README covering install, license, Tailscale, CLI, API**

```markdown
# flux3

CLI and OpenAI-compatible HTTP API for **FLUX 3 Image Klein** running locally through Hugging Face Diffusers.

## Requirements

- Python 3.11+
- NVIDIA GPU, 24 GB+ VRAM
- [Tailscale](https://tailscale.com/) up on this machine
- Hugging Face account: accept the [FLUX Kommunity License](https://huggingface.co/black-forest-labs/flux-3-image-klein) and set `HF_TOKEN`

## Install

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cu128
```

## Serve (Tailscale only, port 3333, no auth)

```bash
export HF_TOKEN=hf_...
flux3 serve
```

Binds the first address from `tailscale ip -4`. Peers on your tailnet can call the API. Nothing listens on `0.0.0.0`.

## CLI

```bash
flux3 generate "a red bicycle against a white wall" -o bike.png
flux3 edit "put a red bandana on the dog" --image dog.png -o out.png
```

If `flux3 serve` is healthy, the CLI uses it. If nothing is listening, it loads the model in-process (slow).

## API

```bash
TS=$(tailscale ip -4 | head -1)

curl http://$TS:3333/health

curl http://$TS:3333/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model":"flux-3-klein","prompt":"a red fox in snow","size":"1024x1024"}' \
  | jq -r '.data[0].b64_json' | base64 -d > fox.png

curl http://$TS:3333/v1/images/edits \
  -F 'prompt=make it night' \
  -F 'image=@fox.png' \
  | jq -r '.data[0].b64_json' | base64 -d > night.png
```

OpenAI SDKs work if `base_url` is `http://<tailscale-ip>:3333/v1` and any API key string is sent (it is ignored).

## Config

| Variable | Default | Meaning |
|---|---|---|
| `HF_TOKEN` | unset | Hugging Face token for gated weights |
| `FLUX3_PORT` | `3333` | serve / CLI health port |
| `FLUX3_BASE_URL` | `http://<tailscale-ip>:3333` | CLI override |
| `FLUX3_DEVICE` | `cuda` | must be CUDA |

## Tests

```bash
pytest
FLUX3_GPU_TESTS=1 pytest -m gpu
```
```

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add install, Tailscale serve, CLI and API usage"
```

---

## Self-review (plan vs spec)

| Spec item | Task |
|---|---|
| Diffusers ModularPipeline, distilled Klein | 12 |
| Prompt upsampler on (pipeline default) | 12 (`pipe(...)` with no `pup` off switch) |
| Generate + edit, max 10 images | 7, 8, 10 |
| OpenAI `/v1/images/generations` and `/edits` | 7, 8 |
| `b64_json`, `n=1`, ignore unknown fields | 4, 7 |
| `mask` → 400 | 8 |
| `/health` loading vs ready, `/v1/models` | 6 |
| No auth, ignore Authorization | 6 |
| Tailscale IPv4 bind only, port 3333 | 9, 11 |
| CLI generate/edit/serve, `-o out.png`, verbose | 10, 11 |
| HTTP if healthy, poll 503, fallback on refused | 10 |
| GPU lock, 500 on crash, lock released | 12 |
| CUDA / HF failure → 503 | 12 |
| FP8 on 8.9+, else BF16, VAE fp32 | 12 |
| Size multiples of 16, min 64 | 2, 4 |
| steps 4–16, default 16 | 4 |
| Fake engine tests, no HF in CI | 5–8, 13 |
| GPU tests optional | 13 |
| README HF_TOKEN + Tailscale | 14 |

No TBD left in task code. Names used throughout: `ImageRequest`, `parse_image_request`, `Engine`, `EngineResult`, `DiffusersEngine`, `FakeEngine`, `create_app`, `build_app`, `run_serve`, `tailscale_ipv4`, `InvalidRequestError`, `ServerError`.
