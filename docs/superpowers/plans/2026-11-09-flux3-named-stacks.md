# Named Stacks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load one named image stack from `stacks/*.toml`, start serve on it, and recycle llama-server + sd-server in-process via `POST /v1/stacks/load` without restarting uvicorn.

**Architecture:** `stack.py` parses tomls. `GGUFEngine.load` / `switch` download that stack's weights and spawn children under the existing GPU lock. Health is 503 while swapping. `GET /v1/models` lists every stack id with a `loaded` flag. FakeEngine tests never touch the GPU.

**Tech Stack:** Python 3.12 stdlib `tomllib`, FastAPI, Typer, pytest, FakeEngine.

**Spec:** `docs/superpowers/specs/2026-11-09-flux3-named-stacks-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Do not add a studio picker or a second model family. Do not change JobStore, JPEG, or studio columns. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the worktree / repo root. Do not commit leftover `.gitignore` or `.hf-cache`.

---

## File structure

- Create: `stacks/flux-3-klein.toml` — shipped Klein stack (weights, llama, sd, limits, pup)
- Create: `src/flux3/stack.py` — `Stack` dataclasses, `stacks_dir()`, `list_stacks()`, `load_stack(id)`
- Create: `tests/test_stack.py` — parse shipped toml; unknown id; tmp-dir extra stack
- Modify: `src/flux3/weights.py` — `download_weights(stack)`
- Modify: `src/flux3/supervisor.py` — `start_children(stack, weights)` uses stack llama/sd fields
- Modify: `src/flux3/pup_client.py` — pup sampling + i2i scaffold from constructor args
- Modify: `src/flux3/engine.py` — `stack_id`, `switch`, `load(stack_id)`
- Modify: `tests/fake_engine.py` — `stack_id` + `switch` (no children)
- Modify: `src/flux3/api.py` — health.model, `/v1/models` listing, `POST /v1/stacks/load`
- Modify: `src/flux3/schemas.py` — generate/edit `model` must equal loaded stack id
- Modify: `src/flux3/serve.py` — `--stack` / `FLUX3_STACK` into `engine.load`
- Modify: `src/flux3/cli.py` — `serve --stack`, `flux3 stacks`, `flux3 stack NAME`
- Modify: `src/flux3/constants.py` — drop GGUF names and pup scaffold (keep `MODEL_ID`, pins, `HF_KLEIN_ID`, request defaults)
- Modify: `README.md`, `start.sh`, tests that import the old signatures

Request validation (`DEFAULT_STEPS`, `MIN_STEPS`, `MAX_STEPS`, `DEFAULT_SIZE`, `MAX_EDIT_IMAGES`) stays in `constants.py` matching the Klein toml. The toml is the source of truth for child argv and pup sampling. A second family is out of scope.

---

### Task 1: Stack files and loader

**Files:**
- Create: `stacks/flux-3-klein.toml`
- Create: `src/flux3/stack.py`
- Create: `tests/test_stack.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_stack.py`:

```python
from pathlib import Path

import pytest

from flux3.errors import InvalidRequestError
from flux3.stack import list_stacks, load_stack, stacks_dir


def test_stacks_dir_is_repo_stacks():
    path = stacks_dir()
    assert path.name == "stacks"
    assert (path / "flux-3-klein.toml").is_file()
    assert path == Path(__file__).resolve().parents[1] / "stacks"


def test_load_shipped_klein():
    stack = load_stack("flux-3-klein")
    assert stack.id == "flux-3-klein"
    assert stack.weights.pup_repo == "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
    assert stack.weights.pup_file == "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
    assert stack.weights.mmproj_file == "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
    assert stack.weights.prompts_file == "system_prompts.json"
    assert stack.weights.te_repo == "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
    assert stack.weights.te_file == "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
    assert stack.weights.dit_repo == "AtomicChat/FLUX-3-Image-Klein-GGUF"
    assert stack.weights.dit_file == "FLUX-3-Image-Klein-AD-Q5_K.gguf"
    assert stack.weights.vae_repo == "AtomicChat/FLUX-3-Image-Klein-GGUF"
    assert stack.weights.vae_file == "vae/ae.safetensors"
    assert stack.llama.ngl == 99
    assert stack.llama.ctx == 8192
    assert stack.sd.cfg_scale == 1.0
    assert stack.sd.sampling_method == "euler"
    assert stack.limits.min_steps == 4
    assert stack.limits.max_steps == 16
    assert stack.limits.default_steps == 16
    assert stack.limits.default_size == "1024x1024"
    assert stack.limits.max_edit_images == 10
    assert stack.pup.max_tokens == 3584
    assert stack.pup.presence_penalty == 1.5
    assert "User request: {instruction}" in stack.pup.i2i_scaffold


def test_list_stacks_includes_klein():
    ids = [s.id for s in list_stacks()]
    assert "flux-3-klein" in ids


def test_unknown_id_is_invalid_request():
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("definitely-missing")
    assert exc.value.param == "id"
    assert "stack not found" in exc.value.message
    assert exc.value.status_code == 400


def test_list_and_load_from_tmp_dir(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(src.read_text())
    extra = src.read_text().replace('id = "flux-3-klein"', 'id = "extra"', 1)
    (tmp_path / "extra.toml").write_text(extra)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    ids = sorted(s.id for s in list_stacks())
    assert ids == ["extra", "flux-3-klein"]
    assert load_stack("extra").id == "extra"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py -v`

Expected: FAIL — `ModuleNotFoundError: No module named 'flux3.stack'`

- [ ] **Step 3: Write the Klein toml**

Create `stacks/flux-3-klein.toml`:

```toml
id = "flux-3-klein"

[weights]
pup_repo = "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
pup_file = "FLUX-3-Image-Klein-pup-Uncensored-AD-Q5_K_M.gguf"
mmproj_file = "mmproj-FLUX-3-Image-Klein-pup-Uncensored-F16.gguf"
prompts_file = "system_prompts.json"
te_repo = "AtomicChat/FLUX-3-Image-Klein-TE-Uncensored-GGUF"
te_file = "Qwen3-VL-4B-Instruct-Uncensored-Q8_0.gguf"
dit_repo = "AtomicChat/FLUX-3-Image-Klein-GGUF"
dit_file = "FLUX-3-Image-Klein-AD-Q5_K.gguf"
vae_repo = "AtomicChat/FLUX-3-Image-Klein-GGUF"
vae_file = "vae/ae.safetensors"

[llama]
ngl = 99
ctx = 8192

[sd]
cfg_scale = 1.0
sampling_method = "euler"

[limits]
min_steps = 4
max_steps = 16
default_steps = 16
default_size = "1024x1024"
max_edit_images = 10

[pup]
max_tokens = 3584
presence_penalty = 1.5
i2i_scaffold = """Reference images follow in order (the first image, the second image, ...).
User request: {instruction}
Output the caption."""
```

- [ ] **Step 4: Write `src/flux3/stack.py`**

```python
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from flux3.errors import InvalidRequestError


@dataclass(frozen=True)
class StackWeights:
    pup_repo: str
    pup_file: str
    mmproj_file: str
    prompts_file: str
    te_repo: str
    te_file: str
    dit_repo: str
    dit_file: str
    vae_repo: str
    vae_file: str


@dataclass(frozen=True)
class StackLlama:
    ngl: int
    ctx: int


@dataclass(frozen=True)
class StackSd:
    cfg_scale: float
    sampling_method: str


@dataclass(frozen=True)
class StackLimits:
    min_steps: int
    max_steps: int
    default_steps: int
    default_size: str
    max_edit_images: int


@dataclass(frozen=True)
class StackPup:
    max_tokens: int
    presence_penalty: float
    i2i_scaffold: str


@dataclass(frozen=True)
class Stack:
    id: str
    weights: StackWeights
    llama: StackLlama
    sd: StackSd
    limits: StackLimits
    pup: StackPup


def stacks_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "stacks"


def _need(table: dict, key: str, typ, *, param: str):
    value = table.get(key)
    if not isinstance(value, typ):
        raise InvalidRequestError(f"{param} is required", param=param)
    if isinstance(value, str):
        value = value.strip()
        if not value:
            raise InvalidRequestError(f"{param} is required", param=param)
    return value


def _table(data: dict, key: str) -> dict:
    value = data.get(key)
    if not isinstance(value, dict):
        raise InvalidRequestError(f"{key} is required", param=key)
    return value


def _stack_from_data(data: dict) -> Stack:
    weights = _table(data, "weights")
    llama = _table(data, "llama")
    sd = _table(data, "sd")
    limits = _table(data, "limits")
    pup = _table(data, "pup")
    return Stack(
        id=_need(data, "id", str, param="id"),
        weights=StackWeights(
            pup_repo=_need(weights, "pup_repo", str, param="weights.pup_repo"),
            pup_file=_need(weights, "pup_file", str, param="weights.pup_file"),
            mmproj_file=_need(weights, "mmproj_file", str, param="weights.mmproj_file"),
            prompts_file=_need(weights, "prompts_file", str, param="weights.prompts_file"),
            te_repo=_need(weights, "te_repo", str, param="weights.te_repo"),
            te_file=_need(weights, "te_file", str, param="weights.te_file"),
            dit_repo=_need(weights, "dit_repo", str, param="weights.dit_repo"),
            dit_file=_need(weights, "dit_file", str, param="weights.dit_file"),
            vae_repo=_need(weights, "vae_repo", str, param="weights.vae_repo"),
            vae_file=_need(weights, "vae_file", str, param="weights.vae_file"),
        ),
        llama=StackLlama(
            ngl=_need(llama, "ngl", int, param="llama.ngl"),
            ctx=_need(llama, "ctx", int, param="llama.ctx"),
        ),
        sd=StackSd(
            cfg_scale=float(_need(sd, "cfg_scale", (int, float), param="sd.cfg_scale")),
            sampling_method=_need(sd, "sampling_method", str, param="sd.sampling_method"),
        ),
        limits=StackLimits(
            min_steps=_need(limits, "min_steps", int, param="limits.min_steps"),
            max_steps=_need(limits, "max_steps", int, param="limits.max_steps"),
            default_steps=_need(limits, "default_steps", int, param="limits.default_steps"),
            default_size=_need(limits, "default_size", str, param="limits.default_size"),
            max_edit_images=_need(limits, "max_edit_images", int, param="limits.max_edit_images"),
        ),
        pup=StackPup(
            max_tokens=_need(pup, "max_tokens", int, param="pup.max_tokens"),
            presence_penalty=float(
                _need(pup, "presence_penalty", (int, float), param="pup.presence_penalty")
            ),
            i2i_scaffold=_need(pup, "i2i_scaffold", str, param="pup.i2i_scaffold"),
        ),
    )


def list_stacks() -> list[Stack]:
    root = stacks_dir()
    if not root.is_dir():
        return []
    stacks: list[Stack] = []
    for path in sorted(root.glob("*.toml")):
        try:
            data = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise InvalidRequestError(f"invalid stack file {path.name}", param="id") from exc
        stacks.append(_stack_from_data(data))
    return stacks


def load_stack(stack_id: str) -> Stack:
    for stack in list_stacks():
        if stack.id == stack_id:
            return stack
    raise InvalidRequestError("stack not found", param="id")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py -v`

Expected: PASS (5 tests)

- [ ] **Step 6: Commit**

```bash
git add stacks/flux-3-klein.toml src/flux3/stack.py tests/test_stack.py
git commit -m "feat: parse named stacks from stacks/*.toml"
```

---

### Task 2: Weights and supervisor take a Stack

**Files:**
- Modify: `src/flux3/weights.py`
- Modify: `src/flux3/supervisor.py`
- Modify: `tests/test_weights.py`
- Modify: `tests/test_supervisor.py`

- [ ] **Step 1: Write the failing tests**

Replace `tests/test_weights.py` with:

```python
from dataclasses import replace
from unittest.mock import patch

from flux3.constants import HF_KLEIN_ID
from flux3.stack import load_stack
from flux3.weights import download_weights


def test_downloads_stack_files_and_local_vae():
    stack = load_stack("flux-3-klein")
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename.split('/')[-1]}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert paths.pup.endswith(stack.weights.pup_file)
    assert paths.mmproj.endswith(stack.weights.mmproj_file)
    assert paths.prompts.endswith(stack.weights.prompts_file)
    assert paths.te.endswith(stack.weights.te_file)
    assert paths.dit.endswith(stack.weights.dit_file)
    assert paths.vae == "/klein/ae.safetensors"
    assert (stack.weights.pup_repo, stack.weights.pup_file) in calls
    assert (stack.weights.te_repo, stack.weights.te_file) in calls
    assert (stack.weights.dit_repo, stack.weights.dit_file) in calls
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)


def test_vae_falls_back_to_stack_vae():
    stack = load_stack("flux-3-klein")

    def fake_hub(repo_id, filename, **kwargs):
        return f"/cache/{filename}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value=None),
    ):
        paths = download_weights(stack)
    assert paths.vae == f"/cache/{stack.weights.vae_file}"


def test_download_uses_stack_fields_not_klein_names():
    klein = load_stack("flux-3-klein")
    stack = replace(
        klein,
        weights=replace(klein.weights, pup_repo="org/other", pup_file="other.gguf"),
    )
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert ("org/other", "other.gguf") in calls
    assert paths.pup.endswith("other.gguf")
```

In `tests/test_supervisor.py`, add this import next to the existing ones:

```python
from flux3.stack import load_stack
```

After `WEIGHTS = WeightPaths(...)` add:

```python
KLEIN = load_stack("flux-3-klein")
```

Change every `start_children(WEIGHTS,` to `start_children(KLEIN, WEIGHTS,`.

In `test_start_spawns_llama_and_sd_with_localhost_and_weights`, after the existing argv asserts, add:

```python
    assert "-ngl" in llama_argv and str(KLEIN.llama.ngl) in llama_argv
    assert "-c" in llama_argv and str(KLEIN.llama.ctx) in llama_argv
    assert "--cfg-scale" in sd_argv and str(KLEIN.sd.cfg_scale) in sd_argv
    assert "--sampling-method" in sd_argv and KLEIN.sd.sampling_method in sd_argv
```

Add this new test at the end of `tests/test_supervisor.py`:

```python
def test_start_children_uses_stack_llama_and_sd_fields():
    from dataclasses import replace

    stack = replace(
        KLEIN,
        llama=replace(KLEIN.llama, ngl=7, ctx=1024),
        sd=replace(KLEIN.sd, cfg_scale=2.5, sampling_method="heun"),
    )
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

    real_client = httpx.Client
    with (
        patch("flux3.supervisor.subprocess.Popen", side_effect=fake_popen),
        patch("flux3.supervisor.free_localhost_port", side_effect=[41001, 41002]),
        patch("flux3.supervisor._binary", side_effect=lambda name, env: f"/bin/{name}"),
        patch(
            "flux3.supervisor.httpx.Client",
            side_effect=lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
        ),
    ):
        children = start_children(stack, WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    llama_argv, sd_argv = pops
    assert llama_argv[llama_argv.index("-ngl") + 1] == "7"
    assert llama_argv[llama_argv.index("-c") + 1] == "1024"
    assert sd_argv[sd_argv.index("--cfg-scale") + 1] == "2.5"
    assert sd_argv[sd_argv.index("--sampling-method") + 1] == "heun"
    children.stop()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_weights.py tests/test_supervisor.py -v`

Expected: FAIL — `download_weights() takes 0 positional arguments but 1 was given` and/or `start_children() takes 1 positional argument but 2 were given`

- [ ] **Step 3: Implement weights and supervisor**

In `src/flux3/weights.py`, drop the GGUF name imports from `flux3.constants`. Keep `HF_KLEIN_ID` and `VAE_NAME`. Add `from flux3.stack import Stack`. Change `download_weights` to:

```python
def download_weights(stack: Stack) -> WeightPaths:
    w = stack.weights
    vae = _local_klein_vae() or _hub(w.vae_repo, w.vae_file)
    return WeightPaths(
        pup=_hub(w.pup_repo, w.pup_file),
        mmproj=_hub(w.pup_repo, w.mmproj_file),
        prompts=_hub(w.pup_repo, w.prompts_file),
        te=_hub(w.te_repo, w.te_file),
        dit=_hub(w.dit_repo, w.dit_file),
        vae=vae,
    )
```

Keep `_local_klein_vae` using `HF_KLEIN_ID` + `VAE_NAME` (`ae.safetensors` in the gated Klein cache).

In `src/flux3/supervisor.py`, add `from flux3.stack import Stack`. Change the signature and argv:

```python
def start_children(
    stack: Stack,
    weights: WeightPaths,
    *,
    ready_timeout_s: float = 600.0,
    poll_s: float = 1.0,
) -> ChildServers:
```

Replace the hardcoded llama/sd flags:

```python
        "-ngl", str(stack.llama.ngl),
        "-c", str(stack.llama.ctx),
```

```python
        "--cfg-scale", str(stack.sd.cfg_scale),
        "--sampling-method", stack.sd.sampling_method,
```

Leave host/port/weights/lora-dir/wait-http as they are.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_weights.py tests/test_supervisor.py tests/test_stack.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/weights.py src/flux3/supervisor.py tests/test_weights.py tests/test_supervisor.py
git commit -m "feat: download and spawn children from a Stack"
```

---

### Task 3: Engine load/switch and FakeEngine

**Files:**
- Modify: `src/flux3/pup_client.py`
- Modify: `tests/test_pup_client.py`
- Modify: `src/flux3/engine.py`
- Modify: `tests/fake_engine.py`
- Modify: `tests/test_engine.py`
- Modify: `tests/test_fake_engine.py`
- Modify: `tests/test_serve.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_pup_client.py`, change `_client` to pass pup fields from the shipped stack:

```python
from flux3.stack import load_stack

KLEIN = load_stack("flux-3-klein")


def _client(handler) -> PupClient:
    transport = httpx.MockTransport(handler)
    return PupClient(
        "http://127.0.0.1:9",
        prompts=PROMPTS,
        max_tokens=KLEIN.pup.max_tokens,
        presence_penalty=KLEIN.pup.presence_penalty,
        i2i_scaffold=KLEIN.pup.i2i_scaffold,
        http=httpx.Client(transport=transport, base_url="http://127.0.0.1:9"),
    )
```

In `test_t2i_sends_system_prompt_thinking_off` keep `presence_penalty == 1.5` and `max_tokens == 3584` (they still match Klein).

In `tests/fake_engine.py`, add `from flux3.constants import MODEL_ID` and in `FakeEngine.__init__` after `self.caption_calls`:

```python
        self.stack_id = MODEL_ID
        self.switch_calls: list[str] = []
```

Add this method on `FakeEngine` after `caption`:

```python
    def switch(self, stack_id: str) -> None:
        self.switch_calls.append(stack_id)
        self.stack_id = stack_id
```

In `tests/test_fake_engine.py`, add:

```python
from flux3.constants import MODEL_ID


def test_fake_switch_updates_stack_id():
    engine = FakeEngine()
    assert engine.stack_id == MODEL_ID
    engine.switch("other")
    assert engine.stack_id == "other"
    assert engine.is_ready() is True
    assert engine.switch_calls == ["other"]
```

In `tests/test_engine.py`, add imports:

```python
from dataclasses import replace

from flux3.constants import MODEL_ID
from flux3.stack import load_stack
```

Change `test_load_starts_children_and_becomes_ready` so after `engine.load()` it also asserts:

```python
    assert engine.stack_id == MODEL_ID
    assert start.call_args.args[0].id == MODEL_ID
    assert start.call_args.args[1] is weights
```

`engine.load()` with no args must resolve to `MODEL_ID` / `FLUX3_STACK`.

Add these tests at the end of `tests/test_engine.py`:

```python
def test_load_unknown_stack_is_503():
    engine = GGUFEngine()
    with pytest.raises(ServerError) as exc:
        engine.load("definitely-missing")
    assert exc.value.status_code == 503
    assert "stack not found" in exc.value.message
    assert engine.is_ready() is False


def test_switch_same_id_does_not_recycle():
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
        engine.load("flux-3-klein")
        start.reset_mock()
        engine.switch("flux-3-klein")
    start.assert_not_called()
    assert engine.is_ready()
    assert engine.stack_id == "flux-3-klein"


def test_switch_recycles_children_and_updates_stack_id():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    second = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:3",
        sd_url="http://127.0.0.1:4",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    engine = GGUFEngine()
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", side_effect=[first, second]) as start,
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load("flux-3-klein")
        engine.switch("other")
    assert start.call_count == 2
    assert start.call_args.args[0].id == "other"
    first.llama.terminate.assert_called()
    first.sd.terminate.assert_called()
    assert engine.stack_id == "other"
    assert engine.is_ready()
    assert engine._sd is not None


def test_switch_failure_stops_children_and_stays_not_ready():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    engine = GGUFEngine()
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch(
            "flux3.engine.start_children",
            side_effect=[first, ServerError("child died", status_code=503)],
        ),
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load("flux-3-klein")
        with pytest.raises(ServerError, match="child died"):
            engine.switch("other")
    first.llama.terminate.assert_called()
    assert engine.is_ready() is False


def test_switch_waits_for_gpu_lock():
    weights = MagicMock()
    weights.prompts = "/tmp/system_prompts.json"
    first = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:1",
        sd_url="http://127.0.0.1:2",
    )
    second = ChildServers(
        llama=MagicMock(poll=MagicMock(return_value=None)),
        sd=MagicMock(poll=MagicMock(return_value=None)),
        llama_url="http://127.0.0.1:3",
        sd_url="http://127.0.0.1:4",
    )
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")

    def fake_load(stack_id: str):
        return klein if stack_id == "flux-3-klein" else other

    engine = GGUFEngine()
    with (
        patch("flux3.engine.load_stack", side_effect=fake_load),
        patch("flux3.engine.download_weights", return_value=weights),
        patch("flux3.engine.start_children", side_effect=[first, second]),
        patch("flux3.engine.load_system_prompts", return_value={"t2i": "T", "i2i": "I"}),
    ):
        engine.load("flux-3-klein")
        engine._pup = MagicMock()
        engine._sd = MagicMock()
        engine._sd.generate.return_value = tiny_png_bytes()
        first_in = threading.Event()
        switch_started = threading.Event()
        order: list[str] = []

        def upsample(prompt, images=None):
            order.append("upsample")
            first_in.set()
            assert switch_started.wait(timeout=2)
            return "cap"

        engine._pup.upsample.side_effect = upsample

        def gen():
            engine.generate("first", width=64, height=64, seed=None, steps=16)

        def sw():
            assert first_in.wait(timeout=2)
            switch_started.set()
            order.append("switch-enter")
            engine.switch("other")
            order.append("switch-done")

        t1 = threading.Thread(target=gen)
        t2 = threading.Thread(target=sw)
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        assert not t1.is_alive() and not t2.is_alive()
    assert order[0] == "upsample"
    assert "switch-enter" in order
    assert order[-1] == "switch-done"
    assert engine.stack_id == "other"
```

In `tests/test_serve.py` `test_serve_binds_tailscale_ip`, change `StubEngine.load` so the background load thread does not crash (do not write into the host/port `calls` dict):

```python
        def load(self, stack_id=None):
            pass
```

Add these tests:

```python
def test_serve_load_uses_stack_arg(monkeypatch):
    import threading

    calls = {}
    loaded = threading.Event()

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            assert loaded.wait(timeout=2)

    class StubEngine:
        def is_ready(self):
            return False

        def load(self, stack_id=None):
            calls["stack_id"] = stack_id
            loaded.set()

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    monkeypatch.delenv("FLUX3_STACK", raising=False)
    run_serve(port=3333, engine=StubEngine(), stack="flux-3-klein")
    assert calls["stack_id"] == "flux-3-klein"
```

Add a second serve test that `FLUX3_STACK` is used when `stack` is None:

```python
def test_serve_load_uses_env_when_stack_omitted(monkeypatch):
    import threading

    calls = {}
    loaded = threading.Event()

    class FakeUvicorn:
        @staticmethod
        def run(app, host, port):
            assert loaded.wait(timeout=2)

    class StubEngine:
        def is_ready(self):
            return False

        def load(self, stack_id=None):
            calls["stack_id"] = stack_id
            loaded.set()

    monkeypatch.setattr("flux3.serve.tailscale_ipv4", lambda: "100.64.9.9")
    monkeypatch.setattr("flux3.serve.uvicorn", FakeUvicorn)
    monkeypatch.setenv("FLUX3_STACK", "from-env")
    run_serve(port=3333, engine=StubEngine())
    assert calls["stack_id"] == "from-env"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py tests/test_fake_engine.py tests/test_pup_client.py tests/test_serve.py -v`

Expected: FAIL — `FakeEngine` has no `switch` / `load()` does not take a stack / `PupClient` unexpected kwargs / `run_serve()` unexpected keyword `stack`

- [ ] **Step 3: Implement pup, engine, serve, fakes**

`src/flux3/pup_client.py`: drop `from flux3.constants import I2I_USER_SCAFFOLD, PUP_MAX_TOKENS, PUP_PRESENCE_PENALTY`. Constructor:

```python
    def __init__(
        self,
        base_url: str,
        *,
        prompts: dict[str, str],
        max_tokens: int,
        presence_penalty: float,
        i2i_scaffold: str,
        http: httpx.Client | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._prompts = prompts
        self._max_tokens = max_tokens
        self._presence_penalty = presence_penalty
        self._i2i_scaffold = i2i_scaffold
        self._http = http or httpx.Client(timeout=120.0)
```

In `upsample`, use `self._i2i_scaffold.format(instruction=prompt)`, `"presence_penalty": self._presence_penalty`, `"max_tokens": self._max_tokens`.

`src/flux3/engine.py` — Protocol gains `stack_id` and `switch`. Full `Engine` protocol:

```python
class Engine(Protocol):
    stack_id: str

    def is_ready(self) -> bool: ...

    def switch(self, stack_id: str) -> None: ...

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        seed: int | None,
        steps: int,
        loras: tuple[LoraSpec, ...] = (),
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
        loras: tuple[LoraSpec, ...] = (),
    ) -> EngineResult: ...

    def caption(self, prompt: str, images: list[Image.Image]) -> str: ...
```

Imports: add `import os`, `from flux3.constants import MODEL_ID`, `from flux3.errors import Flux3Error, InvalidRequestError, ServerError`, `from flux3.stack import Stack, load_stack`.

`GGUFEngine.__init__`: `self.stack_id = MODEL_ID`.

Replace `load` / add `switch`:

```python
    def load(self, stack_id: str | None = None) -> None:
        name = stack_id or os.environ.get("FLUX3_STACK") or MODEL_ID
        try:
            stack = load_stack(name)
        except InvalidRequestError as exc:
            raise ServerError(exc.message, status_code=503) from exc
        self._load_unlocked(stack)

    def switch(self, stack_id: str) -> None:
        if stack_id == self.stack_id and self.is_ready():
            return
        stack = load_stack(stack_id)
        self._ready = False
        with self._lock:
            if self._children is not None:
                self._children.stop()
                self._children = None
            self._pup = None
            self._sd = None
            self._load_unlocked(stack)

    def _load_unlocked(self, stack: Stack) -> None:
        try:
            weights = download_weights(stack)
            prompts = load_system_prompts(weights.prompts)
            children = start_children(stack, weights)
            self._children = children
            self._pup = PupClient(
                children.llama_url,
                prompts=prompts,
                max_tokens=stack.pup.max_tokens,
                presence_penalty=stack.pup.presence_penalty,
                i2i_scaffold=stack.pup.i2i_scaffold,
            )
            self._sd = SdClient(children.sd_url)
            self.stack_id = stack.id
        except ServerError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise ServerError(f"failed to start GGUF engines: {exc}", status_code=503) from exc
        self._ready = True
```

`close()` stays as it is (`_ready = False`, stop children, drop clients). Do not clear `stack_id` on close.

`src/flux3/serve.py`:

```python
from flux3.constants import MODEL_ID


def run_serve(*, port: int, engine=None, stack: str | None = None) -> None:
    host = tailscale_ipv4()
    stack_id = stack or os.environ.get("FLUX3_STACK") or MODEL_ID
    engine = engine or GGUFEngine()
    app = create_app(engine)

    def _load() -> None:
        try:
            engine.load(stack_id)
        except Exception:
            import logging

            logging.exception("engine load failed")
            os._exit(1)

    threading.Thread(target=_load, daemon=True).start()
    uvicorn.run(app, host=host, port=port)
```

FakeEngine changes from Step 1 are the implementation for fakes.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py tests/test_fake_engine.py tests/test_pup_client.py tests/test_serve.py tests/test_stack.py tests/test_weights.py tests/test_supervisor.py -v`

Expected: PASS

If `test_switch_waits_for_gpu_lock` times out, `switch` is taking the lock before `generate` enters upsample, or `switch` no-ops. `generate` must hold `_lock` through upsample; `switch` must set `_ready = False` then `with self._lock`.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/pup_client.py src/flux3/engine.py src/flux3/serve.py tests/fake_engine.py tests/test_engine.py tests/test_fake_engine.py tests/test_pup_client.py tests/test_serve.py
git commit -m "feat: recycle GGUF children on Engine.switch"
```

---

### Task 4: API models, load, health, model field

**Files:**
- Modify: `src/flux3/schemas.py`
- Modify: `src/flux3/api.py`
- Modify: `tests/test_schemas.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_schemas.py`, change `parse_image_request` unknown-model test to stay as-is (default `model_id` is `MODEL_ID`). Add:

```python
def test_model_must_equal_loaded_stack_id():
    req = parse_image_request(
        {"prompt": "x", "model": "other"},
        default_size="1024x1024",
        model_id="other",
    )
    assert req.prompt == "x"
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "model": "flux-3-klein"},
            default_size="1024x1024",
            model_id="other",
        )
    assert exc.value.param == "model"
```

In `tests/test_api.py`, replace `test_models_lists_klein` with:

```python
def test_models_lists_every_stack_with_loaded_flag():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    ids = [row["id"] for row in body["data"]]
    assert "flux-3-klein" in ids
    for row in body["data"]:
        assert row["object"] == "model"
        assert row["owned_by"] == "flux3"
        assert row["loaded"] is (row["id"] == engine.stack_id)


def test_models_loaded_true_only_on_current(monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    engine = FakeEngine()
    engine.stack_id = "other"
    body = TestClient(create_app(engine)).get("/v1/models").json()
    loaded = {row["id"]: row["loaded"] for row in body["data"]}
    assert loaded == {"flux-3-klein": False, "other": True}
```

Keep `test_health_ok_when_ready` asserting `{"status": "ok", "model": MODEL_ID}` — FakeEngine defaults `stack_id` to `MODEL_ID`. Add:

```python
def test_health_model_is_loaded_stack_id():
    engine = FakeEngine()
    engine.stack_id = "other"
    response = TestClient(create_app(engine)).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "other"}
```

Add load-route tests (after the models tests):

```python
def test_stacks_load_same_id_is_noop_200():
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post("/v1/stacks/load", json={"id": "flux-3-klein"})
    assert response.status_code == 200
    assert response.json() == {"id": "flux-3-klein", "status": "ok"}
    assert engine.switch_calls == []


def test_stacks_load_unknown_id_is_404():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": "nope"})
    assert response.status_code == 404
    assert response.json()["error"]["type"] == "server_error"
    assert "stack not found" in response.json()["error"]["message"]


def test_stacks_load_missing_id_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={})
    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "id"


def test_stacks_load_non_string_id_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post("/v1/stacks/load", json={"id": 1})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "id"


def test_stacks_load_calls_switch_and_returns_200(monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    engine = FakeEngine()
    client = TestClient(create_app(engine))
    response = client.post("/v1/stacks/load", json={"id": "other"})
    assert response.status_code == 200
    assert response.json() == {"id": "other", "status": "ok"}
    assert engine.switch_calls == ["other"]
    assert engine.stack_id == "other"
    assert client.get("/health").json() == {"status": "ok", "model": "other"}


def test_stacks_load_503_when_switch_fails(monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])

    class FailSwitch(FakeEngine):
        def switch(self, stack_id: str) -> None:
            raise ServerError("child died", status_code=503)

    client = TestClient(create_app(FailSwitch()))
    response = client.post("/v1/stacks/load", json={"id": "other"})
    assert response.status_code == 503
    assert response.json()["error"]["type"] == "server_error"


def test_generate_model_must_match_loaded_stack():
    engine = FakeEngine()
    engine.stack_id = "other"
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "x", "model": "flux-3-klein"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "model"
```

In `test_caption_one_image_no_prompt`, the body still uses `MODEL_ID` because FakeEngine defaults to it. Add:

```python
def test_caption_model_is_loaded_stack_id():
    engine = FakeEngine()
    engine.stack_id = "other"
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/captions",
        files=[("image", ("a.png", _png_bytes(), "image/png"))],
    )
    assert response.status_code == 200
    assert response.json()["model"] == "other"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_schemas.py tests/test_api.py::test_models_lists_every_stack_with_loaded_flag tests/test_api.py::test_stacks_load_unknown_id_is_404 tests/test_api.py::test_health_model_is_loaded_stack_id -v`

Expected: FAIL — `/v1/models` still `owned_by: black-forest-labs` and has no `loaded`; `POST /v1/stacks/load` is 404 FastAPI (route missing)

- [ ] **Step 3: Implement schemas + API**

`src/flux3/schemas.py` — add `model_id: str = MODEL_ID` to `parse_image_request` and compare against it:

```python
def parse_image_request(
    data: dict,
    *,
    default_size: str | None,
    model_id: str = MODEL_ID,
) -> ImageRequest:
```

```python
    model = data.get("model")
    if model is not None and model != model_id:
        raise InvalidRequestError(
            f"model must be {model_id}",
            param="model",
        )
```

`src/flux3/api.py` — import `list_stacks`. Add helper:

```python
def _stack_id(engine: Engine) -> str:
    return getattr(engine, "stack_id", MODEL_ID)
```

Health:

```python
        return JSONResponse({"status": "ok", "model": _stack_id(engine)})
```

Replace `GET /v1/models`:

```python
    @app.get("/v1/models")
    async def models() -> dict:
        loaded = _stack_id(engine)
        return {
            "object": "list",
            "data": [
                {
                    "id": stack.id,
                    "object": "model",
                    "owned_by": "flux3",
                    "loaded": stack.id == loaded,
                }
                for stack in list_stacks()
            ],
        }
```

Add `POST /v1/stacks/load` (place it next to models):

```python
    @app.post("/v1/stacks/load")
    async def load_stack_route(payload: dict) -> JSONResponse:
        stack_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(stack_id, str) or not stack_id.strip():
            raise InvalidRequestError("id is required", param="id")
        stack_id = stack_id.strip()
        known = {stack.id for stack in list_stacks()}
        if stack_id not in known:
            raise ServerError("stack not found", status_code=404)
        if _stack_id(engine) == stack_id and engine.is_ready():
            return JSONResponse({"id": stack_id, "status": "ok"})
        try:
            await asyncio.to_thread(engine.switch, stack_id)
        except InvalidRequestError as exc:
            if exc.param == "id":
                raise ServerError("stack not found", status_code=404) from exc
            raise
        except Flux3Error:
            raise
        except Exception as exc:
            raise ServerError(str(exc), status_code=503) from exc
        return JSONResponse({"id": stack_id, "status": "ok"})
```

In `generations` / `edits`, pass `model_id=_stack_id(engine)` into `parse_image_request`.

In `captions`, return `{"text": text, "model": _stack_id(engine)}`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_schemas.py tests/test_api.py tests/test_cli.py -v`

Expected: PASS. `test_cli.py` uses `GET /v1/models` indirectly via generate HTTP; it should keep passing. If a CLI test asserted `owned_by`, update it to `flux3`.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/schemas.py src/flux3/api.py tests/test_schemas.py tests/test_api.py
git commit -m "feat: list stacks and POST /v1/stacks/load"
```

---

### Task 5: CLI serve --stack, stacks, stack NAME

**Files:**
- Modify: `src/flux3/cli.py`
- Modify: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_cli.py`:

```python
def test_stacks_prints_ids_and_loaded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    server_engine = FakeEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["stacks"],
    )
    assert result.exit_code == 0, result.output
    assert "flux-3-klein" in result.stdout
    assert "loaded" in result.stdout.lower()


def test_stack_posts_load(tmp_path, monkeypatch):
    from dataclasses import replace

    from flux3.stack import load_stack

    monkeypatch.chdir(tmp_path)
    klein = load_stack("flux-3-klein")
    other = replace(klein, id="other")
    monkeypatch.setattr("flux3.api.list_stacks", lambda: [klein, other])
    server_engine = FakeEngine()
    http = TestClient(create_app(server_engine))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["stack", "other"],
    )
    assert result.exit_code == 0, result.output
    assert server_engine.switch_calls == ["other"]
    assert "other" in result.stdout


def test_stack_unknown_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    http = TestClient(create_app(FakeEngine()))

    class ClientAdapter:
        def get(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.get(urlparse(url).path, **kwargs)

        def post(self, url, **kwargs):
            kwargs.pop("timeout", None)
            return http.post(urlparse(url).path, **kwargs)

    result = runner.invoke(
        build_app(
            engine_factory=lambda: FakeEngine(),
            http_client_factory=lambda: ClientAdapter(),
            base_url_factory=lambda: "http://test",
        ),
        ["stack", "nope"],
    )
    assert result.exit_code == 1
    assert "stack not found" in f"{result.stderr}{result.output}".lower()


def test_stacks_when_serve_down_exits_1(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLUX3_BASE_URL", "http://127.0.0.1:1")
    result = runner.invoke(
        build_app(wait_s=0.05, poll_s=0.01),
        ["stacks"],
    )
    assert result.exit_code == 1
    assert "flux3 serve" in f"{result.stderr}{result.output}".lower()


def test_serve_forwards_stack_option(monkeypatch):
    captured = {}

    def fake_run_serve(*, port, engine=None, stack=None):
        captured["port"] = port
        captured["stack"] = stack

    monkeypatch.setattr("flux3.serve.run_serve", fake_run_serve)
    result = runner.invoke(build_app(), ["serve", "--stack", "flux-3-klein", "--port", "3333"])
    assert result.exit_code == 0, result.output
    assert captured == {"port": 3333, "stack": "flux-3-klein"}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_cli.py::test_stacks_prints_ids_and_loaded tests/test_cli.py::test_serve_forwards_stack_option -v`

Expected: FAIL — no such command `stacks` / unexpected `--stack`

- [ ] **Step 3: Implement CLI**

In `src/flux3/cli.py`, change `serve` to take `--stack` and pass it:

```python
    @cli.command()
    def serve(
        port: int = typer.Option(_port(), "--port"),
        stack: str | None = typer.Option(None, "--stack"),
    ) -> None:
        from flux3.serve import run_serve

        try:
            run_serve(port=port, stack=stack)
        except Flux3Error as exc:
            _exit_for(exc)
```

Add two commands on the same `cli` Typer, after `serve`:

```python
    @cli.command("stacks")
    def stacks_cmd() -> None:
        try:
            client, base, _engine = resolve()
            assert client is not None and base is not None
            response = client.get(f"{base}/v1/models", timeout=30.0)
            if response.status_code >= 400:
                _result_from_http(response)
            body = response.json()
            for row in body.get("data") or []:
                mark = " (loaded)" if row.get("loaded") else ""
                typer.echo(f"{row['id']}{mark}")
        except Flux3Error as exc:
            _exit_for(exc)

    @cli.command("stack")
    def stack_cmd(name: str = typer.Argument(...)) -> None:
        try:
            client, base, _engine = resolve()
            assert client is not None and base is not None
            response = client.post(
                f"{base}/v1/stacks/load",
                json={"id": name},
                timeout=None,
            )
            if response.status_code >= 400:
                _result_from_http(response)
            body = response.json()
            typer.echo(body.get("id", name))
        except Flux3Error as exc:
            _exit_for(exc)
```

`timeout=None` on load: a real recycle can take minutes (weight download + child ready). Tests use TestClient so it returns immediately.

`resolve()` already raises `ServerError("start flux3 serve")` when nothing is listening, which `_exit_for` turns into exit 1.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_cli.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/flux3/cli.py tests/test_cli.py
git commit -m "feat: CLI stacks list and stack load"
```

---

### Task 6: README, start.sh, drop dead GGUF constants

**Files:**
- Modify: `README.md`
- Modify: `start.sh`
- Modify: `tests/test_start_sh.py`
- Modify: `src/flux3/constants.py`
- Modify: `tests/test_constants.py`

- [ ] **Step 1: Write the failing tests**

In `tests/test_start_sh.py` `test_api_manual_contains_routes`, add:

```python
    assert "/v1/models" in text
    assert "/v1/stacks/load" in text
    assert "FLUX3_STACK" in text
```

Replace `tests/test_constants.py` with:

```python
from flux3.constants import HF_KLEIN_ID, JPEG_QUALITY, LLAMA_COMMIT, MODEL_ID, SD_COMMIT


def test_app_pins_and_default_stack_id():
    assert MODEL_ID == "flux-3-klein"
    assert HF_KLEIN_ID == "black-forest-labs/flux-3-image-klein"
    assert LLAMA_COMMIT == "d4c345d6c4c0396be18b5878fbf78359124a68bf"
    assert SD_COMMIT == "58bb3c1b1cd4749e94e39f537e9adfce295dcaee"
    assert JPEG_QUALITY == 85
```

Add `tests/test_constants.py` assertion that GGUF names are gone — by the new test not importing them. Grep-level: after implementation, `HF_PUP_ID` must not exist. Add:

```python
def test_gguf_names_live_in_stack_toml():
    import flux3.constants as constants

    assert not hasattr(constants, "HF_PUP_ID")
    assert not hasattr(constants, "PUP_GGUF")
    assert not hasattr(constants, "I2I_USER_SCAFFOLD")
    assert not hasattr(constants, "PUP_MAX_TOKENS")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_constants.py tests/test_start_sh.py::test_api_manual_contains_routes -v`

Expected: FAIL — `hasattr` True for `HF_PUP_ID`; start.sh api text missing `/v1/stacks/load`

- [ ] **Step 3: Docs and constants**

`src/flux3/constants.py` — delete these names (nothing should import them after Tasks 2–3):

- `HF_PUP_ID`, `HF_TE_ID`, `HF_DIT_ID`
- `PUP_GGUF`, `PUP_MMPROJ`, `PUP_PROMPTS`, `TE_GGUF`, `DIT_GGUF`, `VAE_REPO_PATH`
- `PUP_MAX_TOKENS`, `PUP_PRESENCE_PENALTY`, `I2I_USER_SCAFFOLD`

Keep `MODEL_ID`, `HF_KLEIN_ID`, `VAE_NAME`, request defaults (`DEFAULT_SIZE`, steps, `MAX_EDIT_IMAGES`), job/JPEG/port pins, `LLAMA_*`, `SD_*`.

`README.md` Config table — add a row:

```markdown
| `FLUX3_STACK` | `flux-3-klein` | Stack id (`stacks/<id>.toml`); `flux3 serve --stack` overrides |
```

CLI section — add:

```bash
flux3 serve --stack flux-3-klein
flux3 stacks
flux3 stack flux-3-klein
```

API section — after `curl http://$TS:3333/health` add:

```bash
curl http://$TS:3333/v1/models
curl -X POST http://$TS:3333/v1/stacks/load \
  -H 'content-type: application/json' \
  -d '{"id":"flux-3-klein"}'
```

Note in Serve prose: switching recycles llama-server and sd-server inside the same process; health is 503 while swapping; queued jobs run on the new stack.

`start.sh` `cmd_api` — after the `GET /health` block add:

```
GET  /v1/models              → list stack ids; loaded one has loaded: true
POST /v1/stacks/load         → {"id":"<stack>"} recycle GPU children (health 503 while swapping)

  curl http://${ts}:${PORT}/v1/models
  curl -s -X POST http://${ts}:${PORT}/v1/stacks/load \
    -H 'content-type: application/json' \
    -d '{"id":"flux-3-klein"}'

FLUX3_STACK selects the stack at start (default flux-3-klein). ./start.sh start leaves it in the environment for exec flux3 serve.
```

Do not change `exec flux3 serve`. `FLUX3_STACK` already passes through.

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_constants.py tests/test_start_sh.py tests/test_stack.py tests/test_weights.py tests/test_supervisor.py tests/test_engine.py tests/test_api.py tests/test_cli.py tests/test_schemas.py tests/test_pup_client.py tests/test_serve.py tests/test_fake_engine.py -v`

Expected: PASS

Then the full non-gpu suite:

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add README.md start.sh tests/test_start_sh.py src/flux3/constants.py tests/test_constants.py
git commit -m "docs: named stacks CLI and API; drop GGUF names from constants"
```

---

## Self-review

**Spec coverage**

| Spec | Task |
|---|---|
| `stacks/flux-3-klein.toml` fields | 1 |
| `list_stacks` / `load_stack`; unknown id 400 `InvalidRequestError` | 1 |
| `download_weights(stack)`; VAE local Klein then toml vae | 2 |
| `start_children(stack, weights)` llama ngl/ctx, sd cfg/sampler | 2 |
| `GGUFEngine.load` → load_stack → download → start; start-time unknown → 503 | 3 |
| `Engine.stack_id` + `switch`; FakeEngine no children | 3 |
| switch sequence: not-ready, GPU lock, stop, start, ready | 3 |
| switch failure stays not-ready, no dead children | 3 |
| same id 200 no-op, do not recycle | 3 + 4 |
| `FLUX3_STACK` / `serve --stack` | 3 + 5 |
| health `model` = stack_id; 503 loading | 4 |
| `GET /v1/models` every id, `owned_by: flux3`, `loaded` | 4 |
| `POST /v1/stacks/load` 400/404/200/503 table | 4 |
| generate/edit `model` must equal loaded stack id | 4 |
| captions `model` = loaded stack id | 4 |
| `flux3 stacks` / `flux3 stack NAME`; serve down exit 1 | 5 |
| `start.sh start` passes `FLUX3_STACK` via env | 6 (no argv change) |
| README | 6 |
| Klein GGUF names / pup scaffold leave `constants.py` | 6 |
| JobStore / JPEG / studio / uv sync / second family / studio picker | out of scope, do not touch |
| Queued jobs run on the new stack | automatic (worker calls engine after switch); no JobStore change |

**Placeholder scan:** none. Every step has commands, expected results, and the code to paste.

**Type consistency:** `Stack`, `StackWeights`, `StackLlama`, `StackSd`, `StackLimits`, `StackPup`. `load_stack(stack_id: str) -> Stack`. `download_weights(stack: Stack) -> WeightPaths`. `start_children(stack: Stack, weights: WeightPaths, ...) -> ChildServers`. `Engine.stack_id: str`. `Engine.switch(stack_id: str) -> None`. `GGUFEngine.load(stack_id: str | None = None) -> None`. `run_serve(..., stack: str | None = None)`. `parse_image_request(..., model_id: str = MODEL_ID)`. POST body `{"id": "..."}` → `{"id": "...", "status": "ok"}`.
