# SDXL Family Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `family` on named stacks, keep the live `Stack` on the engine, and ship CyberRealistic XL v10.0 FP16 + DMD2 as a second stack that generates, img2imgs, and captions.

**Architecture:** `family = "klein" | "sdxl"` in `stacks/*.toml`. `GGUFEngine` holds `self._stack`. Klein still pups then `ref_images`. SDXL skips pup, uses sd-server `--model` plus structured LoRAs, `init_image`/`strength`, and a caption-only llama-server. Request limits come from `engine.stack.limits`. FakeEngine tests, no GPU.

**Tech Stack:** Python 3.12 `tomllib`, FastAPI, Typer, pytest, FakeEngine, sd.cpp `58bb3c1b` `POST /sdcpp/v1/img_gen`.

**Spec:** `docs/superpowers/specs/2026-11-09-flux3-sdxl-family-design.md`

Do not `uv sync`. Do not stop the live GPU serve. Do not add a studio picker. Do not change JPEG or studio columns. Additive Job fields `negative_prompt` and `strength` are required for the HTTP contract. Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest` from the worktree / repo root. Do not commit leftover `.gitignore` or `.hf-cache`.

---

## File structure

- Modify: `stacks/flux-3-klein.toml` — `family = "klein"`
- Create: `stacks/cyberrealistic-xl-v10-dmd2.toml` — shipped SDXL stack
- Modify: `src/flux3/stack.py` — `family`, optional checkpoint weights, `AlwaysLora`, `StackSd.clip_skip` / `negative_prompt`, mix-key parse errors
- Modify: `src/flux3/weights.py` — family-aware download; Klein VAE shortcut only for `klein`; copy `always_loras` into `loras/`
- Modify: `src/flux3/supervisor.py` — SDXL `--model`; Klein trio argv unchanged
- Modify: `src/flux3/sd_client.py` — sampling from stack; SDXL structured `lora`, `init_image`, `strength`, `negative_prompt`
- Modify: `src/flux3/engine.py` — keep `_stack`; skip pup on SDXL generate/edit
- Modify: `tests/fake_engine.py` — `stack` attribute
- Modify: `src/flux3/schemas.py` — limits + family; `negative_prompt` / `strength`
- Modify: `src/flux3/api.py` — models `family`; edit image cap from stack; pass extra fields
- Modify: `src/flux3/jobs.py` — optional `negative_prompt`, `strength` on Job; worker passes them
- Modify: `README.md`
- Tests: `tests/test_stack.py`, `test_weights.py`, `test_supervisor.py`, `test_sd_client.py`, `test_engine.py`, `test_schemas.py`, `test_api.py`, `test_fake_engine.py`

---

### Task 1: Family field, SDXL toml, mix-key parser

**Files:**
- Modify: `stacks/flux-3-klein.toml`
- Create: `stacks/cyberrealistic-xl-v10-dmd2.toml`
- Modify: `src/flux3/stack.py`
- Modify: `tests/test_stack.py`

- [ ] **Step 1: Write the failing tests**

Add to `tests/test_stack.py` (keep existing tests; extend `test_load_shipped_klein` with `assert stack.family == "klein"`):

```python
def test_load_shipped_sdxl():
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    assert stack.id == "cyberrealistic-xl-v10-dmd2"
    assert stack.family == "sdxl"
    assert stack.weights.checkpoint_repo == "cyberdelia/CyberRealisticXL"
    assert stack.weights.checkpoint_file == "CyberRealisticXLPlay_V10.0_FP16.safetensors"
    assert stack.weights.pup_repo == "AtomicChat/FLUX-3-Image-Klein-pup-Uncensored-GGUF"
    assert stack.weights.te_repo is None
    assert stack.weights.dit_file is None
    assert stack.sd.sampling_method == "lcm"
    assert stack.sd.cfg_scale == 1.5
    assert stack.sd.clip_skip == 1
    assert "worst quality" in stack.sd.negative_prompt
    assert stack.limits.min_steps == 8
    assert stack.limits.max_steps == 12
    assert stack.limits.default_steps == 8
    assert stack.limits.max_edit_images == 1
    assert len(stack.always_loras) == 1
    assert stack.always_loras[0].repo == "tianweiy/DMD2"
    assert stack.always_loras[0].file == "dmd2_sdxl_4step_lora_fp16.safetensors"
    assert stack.always_loras[0].strength == 0.7


def test_list_stacks_includes_sdxl():
    ids = [s.id for s in list_stacks()]
    assert "flux-3-klein" in ids
    assert "cyberrealistic-xl-v10-dmd2" in ids


def test_unknown_family_is_parse_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    (tmp_path / "flux-3-klein.toml").write_text(
        src.read_text().replace('family = "klein"', 'family = "flux"', 1)
    )
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "family" in exc.value.message


def test_klein_with_checkpoint_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "flux-3-klein.toml"
    text = src.read_text().replace(
        'vae_file = "vae/ae.safetensors"',
        'vae_file = "vae/ae.safetensors"\ncheckpoint_repo = "x"\ncheckpoint_file = "y.safetensors"',
        1,
    )
    (tmp_path / "flux-3-klein.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("flux-3-klein")
    assert "checkpoint" in exc.value.message


def test_sdxl_with_dit_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "cyberrealistic-xl-v10-dmd2.toml"
    text = src.read_text().replace(
        'prompts_file = "system_prompts.json"',
        'prompts_file = "system_prompts.json"\ndit_repo = "x"\ndit_file = "y.gguf"',
        1,
    )
    (tmp_path / "cyberrealistic-xl-v10-dmd2.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("cyberrealistic-xl-v10-dmd2")
    assert "dit" in exc.value.message
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py::test_load_shipped_sdxl tests/test_stack.py::test_load_shipped_klein -v`

Expected: FAIL — `family` missing / stack not found.

- [ ] **Step 3: Implement parser and tomls**

`stacks/flux-3-klein.toml` first line after `id`:

```toml
id = "flux-3-klein"
family = "klein"
```

Create `stacks/cyberrealistic-xl-v10-dmd2.toml` exactly as in the spec (id, family, weights, llama, sd, limits, pup, `[[always_loras]]`).

In `src/flux3/stack.py`:

```python
@dataclass(frozen=True)
class AlwaysLora:
    repo: str
    file: str
    strength: float


@dataclass(frozen=True)
class StackWeights:
    pup_repo: str
    pup_file: str
    mmproj_file: str
    prompts_file: str
    te_repo: str | None = None
    te_file: str | None = None
    dit_repo: str | None = None
    dit_file: str | None = None
    vae_repo: str | None = None
    vae_file: str | None = None
    checkpoint_repo: str | None = None
    checkpoint_file: str | None = None


@dataclass(frozen=True)
class StackSd:
    cfg_scale: float
    sampling_method: str
    clip_skip: int | None = None
    negative_prompt: str = ""


@dataclass(frozen=True)
class Stack:
    id: str
    family: str
    weights: StackWeights
    llama: StackLlama
    sd: StackSd
    limits: StackLimits
    pup: StackPup
    always_loras: tuple[AlwaysLora, ...] = ()
```

In `_stack_from_data`:

- `family = _need(data, "family", str, param="family")`
- if family not in `{"klein", "sdxl"}` → `InvalidRequestError("family must be klein or sdxl", param="family")`
- shared pup weight keys always required
- klein: require `te_*` `dit_*` `vae_*`; if `checkpoint_repo` or `checkpoint_file` in weights → mix error; `always_loras` key present → mix error; clip_skip/negative_prompt optional (default None / "")
- sdxl: require `checkpoint_repo` / `checkpoint_file`; if any of `te_repo`, `te_file`, `dit_repo`, `dit_file`, `vae_repo`, `vae_file` in weights → mix error; parse `always_loras` as list of tables (`repo`, `file`, `strength` number 0–2); `clip_skip` int; `negative_prompt` string

- [ ] **Step 4: Run tests to verify they pass**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py -v`

Expected: PASS (including existing sibling/unknown-id tests).

- [ ] **Step 5: Commit**

```bash
git add stacks/flux-3-klein.toml stacks/cyberrealistic-xl-v10-dmd2.toml src/flux3/stack.py tests/test_stack.py
git commit -m "feat: parse klein and sdxl stack families"
```

---

### Task 2: Download weights and spawn children by family

**Files:**
- Modify: `src/flux3/weights.py`
- Modify: `src/flux3/supervisor.py`
- Modify: `tests/test_weights.py`
- Modify: `tests/test_supervisor.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_weights.py` — add:

```python
from flux3.lora import lora_dir


def test_sdxl_downloads_checkpoint_and_skips_klein_vae(tmp_path, monkeypatch):
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path))
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        path = tmp_path / filename.replace("/", "_")
        path.write_bytes(b"x")
        return str(path)

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert paths.checkpoint.endswith("CyberRealisticXLPlay_V10.0_FP16.safetensors") or "CyberRealisticXLPlay_V10.0_FP16.safetensors" in paths.checkpoint
    assert paths.te == ""
    assert paths.dit == ""
    assert paths.vae == ""
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)
    assert (stack.weights.checkpoint_repo, stack.weights.checkpoint_file) in calls
    dest = tmp_path / "dmd2_sdxl_4step_lora_fp16.safetensors"
    assert dest.is_file()
```

Keep `test_downloads_stack_files_and_local_vae` working: it still uses klein local VAE.

`tests/test_supervisor.py` — add (reuse the Popen/httpx patches from `test_start_spawns_llama_and_sd_with_localhost_and_weights`):

```python
SDXL_WEIGHTS = WeightPaths(
    pup="/w/pup.gguf",
    mmproj="/w/mmproj.gguf",
    prompts="/w/system_prompts.json",
    te="",
    dit="",
    vae="",
    checkpoint="/w/xl.safetensors",
)


def test_sdxl_start_uses_model_flag_not_trio():
    stack = load_stack("cyberrealistic-xl-v10-dmd2")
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
        children = start_children(stack, SDXL_WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    llama_argv, sd_argv = pops
    assert "-m" in llama_argv and "/w/pup.gguf" in llama_argv
    assert "--model" in sd_argv and "/w/xl.safetensors" in sd_argv
    assert "--diffusion-model" not in sd_argv
    assert "--llm" not in sd_argv
    assert "--vae" not in sd_argv
    assert "--sampling-method" in sd_argv and "lcm" in sd_argv
    children.stop()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_weights.py::test_sdxl_downloads_checkpoint_and_skips_klein_vae tests/test_supervisor.py::test_sdxl_start_uses_model_flag_not_trio -v`

Expected: FAIL — `WeightPaths` has no `checkpoint` / sd-server still gets `--diffusion-model`.

- [ ] **Step 3: Implement**

`WeightPaths`:

```python
@dataclass(frozen=True)
class WeightPaths:
    pup: str
    mmproj: str
    prompts: str
    te: str = ""
    dit: str = ""
    vae: str = ""
    checkpoint: str = ""
```

`download_weights` (`import shutil` at top of `weights.py`; `from flux3.lora import lora_dir`):

```python
def download_weights(stack: Stack) -> WeightPaths:
    w = stack.weights
    pup = _hub(w.pup_repo, w.pup_file)
    mmproj = _hub(w.pup_repo, w.mmproj_file)
    prompts = _hub(w.pup_repo, w.prompts_file)
    for lora in stack.always_loras:
        src = _hub(lora.repo, lora.file)
        dest = lora_dir() / Path(lora.file).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if Path(src).resolve() != dest.resolve():
            shutil.copy2(src, dest)
    if stack.family == "sdxl":
        return WeightPaths(
            pup=pup, mmproj=mmproj, prompts=prompts,
            checkpoint=_hub(w.checkpoint_repo, w.checkpoint_file),
        )
    vae = _local_klein_vae() or _hub(w.vae_repo, w.vae_file)
    return WeightPaths(
        pup=pup, mmproj=mmproj, prompts=prompts,
        te=_hub(w.te_repo, w.te_file),
        dit=_hub(w.dit_repo, w.dit_file),
        vae=vae,
    )
```

`start_children` sd_cmd: shared listen/lora/cfg/sampling; then if `stack.family == "sdxl"`: `--model`, `weights.checkpoint`; else existing `--diffusion-model` / `--llm` / `--vae`.

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_weights.py tests/test_supervisor.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/weights.py src/flux3/supervisor.py tests/test_weights.py tests/test_supervisor.py
git commit -m "feat: download and spawn sdxl checkpoint children"
```

---

### Task 3: SdClient sampling, structured LoRA, img2img

**Files:**
- Modify: `src/flux3/sd_client.py`
- Modify: `tests/test_sd_client.py`

- [ ] **Step 1: Write the failing tests**

Change existing tests to pass `stack=load_stack("flux-3-klein")` into `SdClient(...)`. They must still send euler / txt_cfg 1.0 and `ref_images` on edit.

Add:

```python
def test_sdxl_generate_sends_lcm_structured_lora_and_negative():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job1", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job1", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    client = SdClient(
        "http://127.0.0.1:9",
        stack=stack,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    client.generate(
        prompt="a fox",
        width=1024,
        height=1024,
        seed=4,
        steps=8,
        images=None,
        loras=(LoraSpec("film", 0.6),),
        negative_prompt=None,
        strength=None,
    )
    body = posts[0]
    assert body["prompt"] == "a fox"
    assert body["negative_prompt"] == stack.sd.negative_prompt
    assert body["clip_skip"] == 1
    assert body["sample_params"]["sample_method"] == "lcm"
    assert body["sample_params"]["sample_steps"] == 8
    assert body["sample_params"]["guidance"]["txt_cfg"] == 1.5
    assert "ref_images" not in body or body["ref_images"] in (None, [])
    assert body["lora"][0]["path"] == "dmd2_sdxl_4step_lora_fp16.safetensors"
    assert body["lora"][0]["multiplier"] == 0.7
    assert body["lora"][1]["path"] == "film"
    assert body["lora"][1]["multiplier"] == 0.6


def test_sdxl_edit_sends_init_image_and_strength():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    client = SdClient(
        "http://127.0.0.1:9",
        stack=stack,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    client.generate(
        prompt="edit",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
        loras=(),
        negative_prompt="blurry",
        strength=0.4,
    )
    body = posts[0]
    assert "ref_images" not in body or body["ref_images"] in (None, [])
    assert body["init_image"]
    assert body["strength"] == 0.4
    assert body["negative_prompt"] == "blurry"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_sd_client.py -v`

Expected: FAIL — `SdClient.__init__() got an unexpected keyword argument 'stack'`.

- [ ] **Step 3: Implement**

```python
class SdClient:
    def __init__(self, base_url: str, *, stack: Stack, http=None, poll_s=0.5, timeout_s=600.0) -> None:
        self._stack = stack
        ...

    def generate(
        self,
        *,
        prompt: str,
        width: int | None,
        height: int | None,
        seed: int | None,
        steps: int,
        images: list[Image.Image] | None,
        loras: tuple[LoraSpec, ...] = (),
        negative_prompt: str | None = None,
        strength: float | None = None,
    ) -> bytes:
        stack = self._stack
        body: dict = {
            "prompt": prompt,
            "output_format": "png",
            "sample_params": {
                "sample_method": stack.sd.sampling_method,
                "sample_steps": steps,
                "guidance": {"txt_cfg": stack.sd.cfg_scale},
            },
        }
        # width/height/seed as today
        if stack.family == "sdxl":
            body["negative_prompt"] = (
                stack.sd.negative_prompt if negative_prompt is None else negative_prompt
            )
            if stack.sd.clip_skip is not None:
                body["clip_skip"] = stack.sd.clip_skip
            lora_items = [
                {"path": Path(item.file).name, "multiplier": item.strength}
                for item in stack.always_loras
            ]
            lora_items.extend({"path": spec.name, "multiplier": spec.strength} for spec in loras)
            body["lora"] = lora_items
            if images:
                body["init_image"] = _png_b64(images[0])
                body["strength"] = 0.75 if strength is None else strength
        elif images:
            body["ref_images"] = [_png_b64(im) for im in images]
        # existing poll loop unchanged
```

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_sd_client.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/sd_client.py tests/test_sd_client.py
git commit -m "feat: SdClient sampling and sdxl img2img body"
```

---

### Task 4: Engine holds Stack; skip pup on SDXL

**Files:**
- Modify: `src/flux3/engine.py`
- Modify: `tests/fake_engine.py`
- Modify: `tests/test_engine.py`
- Modify: `tests/test_fake_engine.py` if it constructs FakeEngine and checks attributes

- [ ] **Step 1: Write the failing tests**

In every `GGUFEngine` unit test that sets `_ready` / `_pup` / `_sd` without `load()`, set `engine._stack = load_stack("flux-3-klein")` so Klein tests keep passing after `_run` reads `family`.

Add:

```python
def test_sdxl_generate_skips_pup_and_passes_user_prompt():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("cyberrealistic-xl-v10-dmd2")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    result = engine.generate("a fox", width=1024, height=1024, seed=4, steps=8)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "a fox"
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["prompt"] == "a fox"
    assert kwargs["images"] is None


def test_sdxl_edit_sends_images_and_strength():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("cyberrealistic-xl-v10-dmd2")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.generate.return_value = tiny_png_bytes()
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    result = engine.edit("fix", [img], width=None, height=None, seed=None, steps=8, strength=0.4)
    engine._pup.upsample.assert_not_called()
    assert result.revised_prompt == "fix"
    kwargs = engine._sd.generate.call_args.kwargs
    assert kwargs["images"] == [img]
    assert kwargs["strength"] == 0.4


def test_sdxl_caption_still_calls_pup():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("cyberrealistic-xl-v10-dmd2")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "a caption"
    img = Image.new("RGB", (8, 8), (1, 2, 3))
    assert engine.caption("what is this", [img]) == "a caption"
    engine._pup.upsample.assert_called_once()
```

Klein `test_generate_upsamples_then_img_gen_and_releases_lock` must still call pup.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py::test_sdxl_generate_skips_pup_and_passes_user_prompt -v`

Expected: FAIL — pup still called / `strength` unexpected.

- [ ] **Step 3: Implement**

`Engine` protocol: add `stack: Stack`. `generate` / `edit` gain `negative_prompt: str | None = None`; `edit` gains `strength: float | None = None`.

`GGUFEngine.__init__`: `self._stack: Stack | None = None`. `_load_unlocked`: after success `self._stack = stack` (keep `self.stack_id = stack.id`). Public property:

```python
@property
def stack(self) -> Stack:
    if self._stack is None:
        raise ServerError("model is still loading", status_code=503)
    return self._stack
```

`SdClient(children.sd_url, stack=stack)`.

`_run(..., negative_prompt=None, strength=None)`:

```python
family = self._stack.family if self._stack is not None else "klein"
resolve_loras(loras)
clean = strip_lora_tags(prompt)
if family == "sdxl":
    caption = clean
    png = sd.generate(
        prompt=clean,
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        images=images,
        loras=loras,
        negative_prompt=negative_prompt,
        strength=strength,
    )
else:
    caption = pup.upsample(clean, images=images)
    png = sd.generate(
        prompt=append_lora_tags(caption, loras),
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        images=images,
    )
```

`generate` / `edit` pass the new kwargs into `_run`.

`FakeEngine.__init__`: `self.stack = load_stack(MODEL_ID)`. `switch`: set `stack_id`; `try: self.stack = load_stack(stack_id) except InvalidRequestError: pass`. Record `negative_prompt` / `strength` on generate/edit call dicts.

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py tests/test_fake_engine.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/engine.py tests/fake_engine.py tests/test_engine.py tests/test_fake_engine.py
git commit -m "feat: keep live Stack and skip pup on sdxl generate"
```

---

### Task 5: Request limits, negative_prompt, strength, API

**Files:**
- Modify: `src/flux3/schemas.py`
- Modify: `src/flux3/api.py`
- Modify: `src/flux3/jobs.py`
- Modify: `tests/test_schemas.py`
- Modify: `tests/test_api.py`

- [ ] **Step 1: Write the failing tests**

`tests/test_schemas.py` — change `parse_image_request` callers that need explicit limits to pass `limits=load_stack("flux-3-klein").limits, family="klein"` **or** keep constants as fallback only when `limits` is omitted (do not omit in API). Prefer required `limits` + `family` kwargs so tests are explicit.

Update `test_generate_defaults` to pass Klein limits (steps 16). Add:

```python
from flux3.stack import load_stack


def test_steps_follow_stack_limits():
    sdxl = load_stack("cyberrealistic-xl-v10-dmd2")
    req = parse_image_request(
        {"prompt": "x"},
        default_size=sdxl.limits.default_size,
        model_id=sdxl.id,
        limits=sdxl.limits,
        family="sdxl",
    )
    assert req.steps == 8
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "steps": 16},
            default_size=sdxl.limits.default_size,
            model_id=sdxl.id,
            limits=sdxl.limits,
            family="sdxl",
        )
    assert exc.value.param == "steps"


def test_negative_prompt_and_strength_sdxl_only():
    klein = load_stack("flux-3-klein")
    sdxl = load_stack("cyberrealistic-xl-v10-dmd2")
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "negative_prompt": "blurry"},
            default_size=klein.limits.default_size,
            model_id=klein.id,
            limits=klein.limits,
            family="klein",
        )
    assert exc.value.param == "negative_prompt"
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "strength": 0.4},
            default_size=klein.limits.default_size,
            model_id=klein.id,
            limits=klein.limits,
            family="klein",
            allow_strength=True,
        )
    assert exc.value.param == "strength"
    req = parse_image_request(
        {"prompt": "x", "negative_prompt": "blurry", "strength": 0.4},
        default_size=None,
        model_id=sdxl.id,
        limits=sdxl.limits,
        family="sdxl",
        allow_strength=True,
    )
    assert req.negative_prompt == "blurry"
    assert req.strength == 0.4
    with pytest.raises(InvalidRequestError) as exc:
        parse_image_request(
            {"prompt": "x", "strength": 0.4},
            default_size=sdxl.limits.default_size,
            model_id=sdxl.id,
            limits=sdxl.limits,
            family="sdxl",
            allow_strength=False,
        )
    assert exc.value.param == "strength"
```

`tests/test_api.py`:

- In `test_models_lists_every_stack_with_loaded_flag`, assert each row has `family` in `{"klein", "sdxl"}` and the klein row is `"klein"`.
- Add `test_sdxl_edit_rejects_two_images` that `engine.switch("cyberrealistic-xl-v10-dmd2")` (real toml) then POST two images → 400.
- Add `test_klein_rejects_negative_prompt` POST generate with `negative_prompt` → 400.

- [ ] **Step 2: Run tests to verify they fail**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_schemas.py::test_steps_follow_stack_limits tests/test_api.py::test_models_lists_every_stack_with_loaded_flag -v`

Expected: FAIL — unexpected kwargs / missing `family`.

- [ ] **Step 3: Implement**

`ImageRequest` gains `negative_prompt: str | None = None`, `strength: float | None = None`.

`parse_image_request(..., limits: StackLimits, family: str, allow_strength: bool = False)`:

- steps default `limits.default_steps`; range `limits.min_steps`–`limits.max_steps`
- `negative_prompt` present on klein → 400; on sdxl must be str (empty ok); omit → None (SdClient fills toml default)
- `strength` present when not `allow_strength` → 400; on klein → 400; must be int/float 0–1 inclusive
- `default_size` argument stays as today (API generate passes `limits.default_size`)

`api.py`:

```python
limits = engine.stack.limits
family = engine.stack.family
req = parse_image_request(
    payload,
    default_size=limits.default_size,  # generate
    model_id=_stack_id(engine),
    limits=limits,
    family=family,
)
```

Edits: `default_size=None`, `allow_strength=True`; image count cap `limits.max_edit_images` (replace `MAX_EDIT_IMAGES` on the edits route only). Captions keep `MAX_EDIT_IMAGES` from constants (HTTP captions unchanged).

`GET /v1/models` each row: `"family": stack.family`.

Form edits: also read `negative_prompt` and `strength` into payload.

`Job` + `enqueue`: `negative_prompt: str | None = None`, `strength: float | None = None`. `_execute` passes them to `engine.generate` / `engine.edit`.

CLI `parse_image_request` in `cli.py` (both generate and edit) passes Klein constants so local `--size` stays `1024x1024` as spec'd. The server re-validates with the loaded stack. Do not add CLI `--negative-prompt`.

```python
from flux3.stack import StackLimits

_CLI_LIMITS = StackLimits(
    min_steps=MIN_STEPS,
    max_steps=MAX_STEPS,
    default_steps=DEFAULT_STEPS,
    default_size=DEFAULT_SIZE,
    max_edit_images=MAX_EDIT_IMAGES,
)
req = parse_image_request(
    body,
    default_size=DEFAULT_SIZE,  # generate; None on edit
    limits=_CLI_LIMITS,
    family="klein",
)
```

Update every `parse_image_request(...)` in `tests/test_schemas.py` to pass `limits=load_stack("flux-3-klein").limits, family="klein"` (the existing default-steps=16 tests stay valid).

- [ ] **Step 4: Run tests**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_schemas.py tests/test_api.py tests/test_cli.py tests/test_jobs.py -v`

Expected: PASS. If `tests/test_cli.py` fails on `parse_image_request` arity, add `limits=_CLI_LIMITS, family="klein"` at `src/flux3/cli.py` generate (~234) and edit (~286) as in Step 3.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/schemas.py src/flux3/api.py src/flux3/jobs.py src/flux3/cli.py tests/test_schemas.py tests/test_api.py
git commit -m "feat: stack limits and sdxl negative_prompt/strength"
```

---

### Task 6: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document the second stack**

Add under stacks / models:

- `family` on `GET /v1/models`
- `flux3 stack cyberrealistic-xl-v10-dmd2`
- SDXL is txt2img + img2img (one image, `strength`) + captions; no pup upsample
- DMD2 LoRA is always on; CC-BY-NC-4.0
- LoRA dir also holds the downloaded DMD2 file

Do not add a studio picker. Do not claim CLI `--size` follows the stack.

- [ ] **Step 2: Run the full suite**

Run: `/home/kwai/pods/flux3/.venv/bin/python -m pytest`

Expected: previously ~207 passed / 2 deselected, plus new tests.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: CyberRealistic XL v10 DMD2 stack"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `family` required; mix-keys parse error | 1 |
| Shipped Klein + SDXL tomls | 1 |
| Engine holds `Stack` | 4 |
| Models listing `family` | 5 |
| Klein VAE shortcut only for klein | 2 |
| SDXL `--model` checkpoint; llama caption VL | 2 |
| `always_loras` into `loras/` | 2 |
| Klein pup + `ref_images` + prompt-tag LoRAs | 3, 4 |
| SDXL skip pup; `revised_prompt` = user prompt | 4 |
| SDXL `init_image` + `strength`; max 1 edit image | 3, 4, 5 |
| Caption uses pup on both | 4 |
| Structured `lora` + LCM/CFG/clip_skip/negative | 3 |
| Limits from loaded stack | 5 |
| `negative_prompt` / `strength` 400 on Klein | 5 |
| CLI `--size` stays 1024x1024; no studio picker | 5, 6 |
| FakeEngine tests, no GPU | 1–5 |
