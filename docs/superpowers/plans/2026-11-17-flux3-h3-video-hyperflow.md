# HyperFlow H3 Flash Video Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ship family `h3v` stack `hyperflow-h3-flash-fl2va` and `POST /v1/videos/generations` (4-step T2VA, two-pass latent hires, default 226 frames) returning a WebM job.

**Architecture:** Parse `h3v` toml (DiT + TE + video VAE + audio VAE). sd-server `--audio-vae` + `--sigmas hyperflow-h3-flash-4`. `SdClient.video` posts `/sdcpp/v1/vid_gen` with hires bicubic 864×480 → 1216×672. JobStore `kind=video`. Image generate/edit 400 on this stack.

**Tech Stack:** FastAPI, existing JobStore FIFO, sd.cpp `vid_gen`, pytest, FakeEngine. No GPU in tests.

**Spec:** `docs/superpowers/specs/2026-11-17-flux3-h3-video-hyperflow-design.md`

Do not `uv sync`. Do not stop GPU serve unless asked. Do not add a studio Video tab, Ref2VA, first/last frame, or `flux3 video` CLI. Do not commit leftover `.gitignore` / `.hf-cache`. Implement in a git worktree off main (`.worktrees/h3-video`, branch `feat/h3-video`).

Pytest: `/home/kwai/pods/flux3/.venv/bin/python -m pytest`

Flash-4 sigmas (both passes): `[1.0, 0.962575853, 0.755781889, 0.312497854, 0.0]`

---

## File structure

- Create: `stacks/hyperflow-h3-flash-fl2va.toml`
- Create: `src/flux3/video.py` — frame align, size ×32, flash-4 sigmas constant
- Modify: `src/flux3/stack.py` — family `h3v`, audio VAE, hires, frame limits
- Modify: `src/flux3/weights.py` — download audio VAE
- Modify: `src/flux3/supervisor.py` — `--audio-vae`, `--vae-tiling` for `h3v`
- Modify: `src/flux3/sd_client.py` — `video()`
- Modify: `src/flux3/engine.py` — `VideoResult`, `Engine.video`, 400 image on `h3v`
- Modify: `src/flux3/jobs.py` — `kind=video`, `video_payload`, `frames`
- Modify: `src/flux3/schemas.py` — `parse_video_request`
- Modify: `src/flux3/api.py` — video POST, `/video`, skip JPEG rewrite
- Modify: `tests/fake_engine.py` — `video()`
- Modify: tests listed per task
- Modify: `README.md`

---

### Task 1: Catalog + stack parser

**Files:**
- Create: `stacks/hyperflow-h3-flash-fl2va.toml`
- Modify: `src/flux3/stack.py`
- Modify: `tests/test_stack.py`
- Modify: `tests/test_api.py` (family set includes `h3v`)

- [ ] **Step 1: Write `stacks/hyperflow-h3-flash-fl2va.toml`**

Exact body from the spec (id `hyperflow-h3-flash-fl2va`, family `h3v`, DiT `VideoRebirthAI/hyperflow-h3-flash` `fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf`, TE Unsloth Q4, Comfy-Org video+audio VAEs, euler, cfg 1, offload, max_vram 12, sigmas `hyperflow-h3-flash-4`, hires Latent (bicubic) 1216×672, steps 4/4/4, default_size `864x480`, max_edit_images 0, min_frames 5, max_frames 362, default_frames 226). Copy pup block from `stacks/minimax-h3-image-ad-q4.toml`.

- [ ] **Step 2: Write failing tests in `tests/test_stack.py`**

```python
def test_load_shipped_h3v_hyperflow():
    stack = load_stack("hyperflow-h3-flash-fl2va")
    assert stack.id == "hyperflow-h3-flash-fl2va"
    assert stack.family == "h3v"
    assert stack.weights.dit_file.endswith("minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf")
    assert stack.weights.audio_vae_file == "vae/minimax_h3_audio_vae_fp32.safetensors"
    assert stack.sd.sigmas == "hyperflow-h3-flash-4"
    assert stack.sd.hires_upscaler == "Latent (bicubic)"
    assert stack.sd.hires_width == 1216
    assert stack.sd.hires_height == 672
    assert stack.limits.default_frames == 226
    assert stack.limits.min_frames == 5
    assert stack.limits.max_frames == 362
    assert stack.limits.max_edit_images == 0
    assert stack.limits.default_steps == 4
    form = stack_form(stack)
    assert form["negative_prompt"] is None
    assert form["strength"] is None
    assert form["default_size"] == "864x480"


def test_h3_with_audio_vae_is_mix_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "minimax-h3-image-ad-q4.toml"
    text = src.read_text()
    text = text.replace(
        'family = "h3"',
        'family = "h3"\n',
        1,
    )
    text = text.replace(
        'vae_file = "vae/minimax_h3_image_vae_fp16.safetensors"',
        'vae_file = "vae/minimax_h3_image_vae_fp16.safetensors"\naudio_vae_repo = "Comfy-Org/MiniMax-H3"\naudio_vae_file = "vae/minimax_h3_audio_vae_fp32.safetensors"',
        1,
    )
    (tmp_path / "minimax-h3-image-ad-q4.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("minimax-h3-image-ad-q4")
    assert "audio_vae" in exc.value.message


def test_h3v_without_audio_vae_is_parse_error(tmp_path, monkeypatch):
    src = Path(__file__).resolve().parents[1] / "stacks" / "hyperflow-h3-flash-fl2va.toml"
    text = src.read_text()
    for line in (
        "audio_vae_repo = ",
        "audio_vae_file = ",
        "hires_upscaler = ",
        "hires_width = ",
        "hires_height = ",
        "min_frames = ",
        "max_frames = ",
        "default_frames = ",
    ):
        text = "\n".join(row for row in text.splitlines() if not row.startswith(line)) + "\n"
    (tmp_path / "hyperflow-h3-flash-fl2va.toml").write_text(text)
    monkeypatch.setattr("flux3.stack.stacks_dir", lambda: tmp_path)
    with pytest.raises(InvalidRequestError) as exc:
        load_stack("hyperflow-h3-flash-fl2va")
    assert exc.value.param in {"weights.audio_vae_repo", "weights.audio_vae_file"}
```

Add `"hyperflow-h3-flash-fl2va"` to `test_list_stacks_includes_sdxl`.

In `tests/test_api.py` `test_models_lists_every_stack_with_loaded_flag` change:

```python
assert row["family"] in {"klein", "sdxl", "h3", "h3v"}
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py::test_load_shipped_h3v_hyperflow tests/test_stack.py::test_h3_with_audio_vae_is_mix_error tests/test_stack.py::test_h3v_without_audio_vae_is_parse_error tests/test_stack.py::test_list_stacks_includes_sdxl -v
```

Expected: FAIL (unknown family `h3v` or missing fields).

- [ ] **Step 4: Implement parser**

`src/flux3/stack.py`:

- `_FAMILIES = {"klein", "sdxl", "h3", "h3v"}`
- Error text: `"family must be klein, sdxl, h3, or h3v"`
- `StackWeights.audio_vae_repo: str | None = None`, `audio_vae_file: str | None = None`
- `StackSd.hires_upscaler: str = ""`, `hires_width: int | None = None`, `hires_height: int | None = None`
- `StackLimits.min_frames: int | None = None`, `max_frames: int | None = None`, `default_frames: int | None = None`
- `_H3_MIX_WEIGHTS` stays checkpoint keys. Add `_H3_AUDIO_KEYS = ("audio_vae_repo", "audio_vae_file")`.
- Change `if family in {"klein", "h3"}:` to `if family in {"klein", "h3", "h3v"}:`.
- After building `stack_weights` for that branch: if `family != "h3v"`, `_forbid_keys(weights, _H3_AUDIO_KEYS, family=family, prefix="weights.")`. If `family == "h3v"`, set `audio_vae_repo` / `audio_vae_file` via `_need`.
- `always_loras` / `embeddings`: parse for `h3` and `h3v`.
- For `h3v` only, `_need` `sd.hires_upscaler` (str), `sd.hires_width` (int), `sd.hires_height` (int), `limits.min_frames`, `limits.max_frames`, `limits.default_frames`. Pass them into `StackSd` / `StackLimits`. Image families leave those None/"".
- `stack_form` still `supported = stack.family == "sdxl"` (h3v negative/strength stay None).

- [ ] **Step 5: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_stack.py tests/test_api.py::test_models_lists_every_stack_with_loaded_flag tests/test_api.py::test_models_form_follows_each_stack -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add stacks/hyperflow-h3-flash-fl2va.toml src/flux3/stack.py tests/test_stack.py tests/test_api.py
git commit -m "feat: h3v HyperFlow stack catalog"
```

---

### Task 2: Frame grid + video size

**Files:**
- Create: `src/flux3/video.py`
- Create: `tests/test_video.py`

- [ ] **Step 1: Write failing tests `tests/test_video.py`**

```python
import pytest

from flux3.errors import InvalidRequestError
from flux3.video import FLASH_4_SIGMAS, align_video_frames, parse_video_size


def test_align_default_226_stays():
    assert align_video_frames(226, min_frames=5, max_frames=362) == 226


def test_align_216_to_226():
    assert align_video_frames(216, min_frames=5, max_frames=362) == 226


def test_align_5_stays():
    assert align_video_frames(5, min_frames=5, max_frames=362) == 5


def test_frames_below_min_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        align_video_frames(4, min_frames=5, max_frames=362)
    assert exc.value.param == "video_frames"


def test_frames_above_max_is_400():
    with pytest.raises(InvalidRequestError) as exc:
        align_video_frames(363, min_frames=5, max_frames=362)
    assert exc.value.param == "video_frames"


def test_parse_video_size_multiple_of_32():
    assert parse_video_size("864x480") == (864, 480)


def test_parse_video_size_rejects_16_grid():
    with pytest.raises(InvalidRequestError) as exc:
        parse_video_size("1024x1024")
    assert exc.value.param == "size"


def test_flash_4_sigmas_length():
    assert FLASH_4_SIGMAS[0] == 1.0
    assert FLASH_4_SIGMAS[-1] == 0.0
    assert len(FLASH_4_SIGMAS) == 5
```

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_video.py -v
```

Expected: FAIL (`flux3.video` missing).

- [ ] **Step 3: Implement `src/flux3/video.py`**

```python
from __future__ import annotations

import math
import re

from flux3.errors import InvalidRequestError

FLASH_4_SIGMAS = [1.0, 0.962575853, 0.755781889, 0.312497854, 0.0]
_SIZE = re.compile(r"^(\d+)x(\d+)$")
_MIN_DIM = 64
_DIM_MULTIPLE = 32


def align_video_frames(n: int, *, min_frames: int, max_frames: int) -> int:
    if n < min_frames or n > max_frames:
        raise InvalidRequestError(
            f"video_frames must be between {min_frames} and {max_frames}",
            param="video_frames",
        )
    aligned = 17 * math.ceil((n - 5) / 17) + 5
    if aligned > max_frames:
        raise InvalidRequestError(
            f"video_frames must be between {min_frames} and {max_frames}",
            param="video_frames",
        )
    return int(aligned)


def parse_video_size(value: str) -> tuple[int, int]:
    match = _SIZE.fullmatch(value.strip())
    if not match:
        raise InvalidRequestError(
            "size must be WIDTHxHEIGHT, for example 864x480",
            param="size",
        )
    width, height = int(match.group(1)), int(match.group(2))
    if width < _MIN_DIM or height < _MIN_DIM:
        raise InvalidRequestError(
            f"width and height must be at least {_MIN_DIM}",
            param="size",
        )
    if width % _DIM_MULTIPLE or height % _DIM_MULTIPLE:
        raise InvalidRequestError(
            f"width and height must be a multiple of {_DIM_MULTIPLE}",
            param="size",
        )
    return width, height
```

- [ ] **Step 4: Run tests**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_video.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/video.py tests/test_video.py
git commit -m "feat: H3 video frame grid and 32px size"
```

---

### Task 3: Download audio VAE

**Files:**
- Modify: `src/flux3/weights.py`
- Modify: `tests/test_weights.py`

- [ ] **Step 1: Failing test**

```python
def test_h3v_downloads_audio_vae():
    stack = load_stack("hyperflow-h3-flash-fl2va")
    calls = []

    def fake_hub(repo_id, filename, **kwargs):
        calls.append((repo_id, filename))
        return f"/cache/{filename.split('/')[-1]}"

    with (
        patch("flux3.weights.hf_hub_download", side_effect=fake_hub),
        patch("flux3.weights._local_klein_vae", return_value="/klein/ae.safetensors"),
    ):
        paths = download_weights(stack)
    assert paths.dit.endswith("minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf") or "minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf" in paths.dit
    assert paths.vae.endswith("minimax_h3_video_vae_fp16.safetensors") or "minimax_h3_video_vae_fp16.safetensors" in paths.vae
    assert paths.audio_vae.endswith("minimax_h3_audio_vae_fp32.safetensors") or "minimax_h3_audio_vae_fp32.safetensors" in paths.audio_vae
    assert (stack.weights.audio_vae_repo, stack.weights.audio_vae_file) in calls
    assert not any(repo == HF_KLEIN_ID for repo, _ in calls)
```

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_weights.py::test_h3v_downloads_audio_vae -v
```

Expected: FAIL (`audio_vae` missing or `h3v` treated as klein).

- [ ] **Step 3: Implement**

`WeightPaths.audio_vae: str = ""`.

In `download_weights`, handle `h3v` like `h3` plus:

```python
    if stack.family == "h3v":
        assert w.te_repo and w.te_file and w.dit_repo and w.dit_file
        assert w.vae_repo and w.vae_file and w.audio_vae_repo and w.audio_vae_file
        return WeightPaths(
            pup=pup, mmproj=mmproj, prompts=prompts,
            te=_hub(w.te_repo, w.te_file),
            dit=_hub(w.dit_repo, w.dit_file),
            vae=_hub(w.vae_repo, w.vae_file),
            audio_vae=_hub(w.audio_vae_repo, w.audio_vae_file),
        )
```

Keep existing `h3` branch unchanged (no audio_vae fetch).

- [ ] **Step 4: Run**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_weights.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/weights.py tests/test_weights.py
git commit -m "feat: download H3 video audio VAE"
```

---

### Task 4: Supervisor `--audio-vae`

**Files:**
- Modify: `src/flux3/supervisor.py`
- Modify: `tests/test_supervisor.py`

- [ ] **Step 1: Failing test** (copy the `test_h3_start_uses_trio_offload_and_sigmas` fake_popen pattern)

```python
def test_h3v_start_uses_audio_vae_sigmas_and_tiling():
    stack = load_stack("hyperflow-h3-flash-fl2va")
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

    h3v_weights = WeightPaths(
        pup="/w/pup.gguf",
        mmproj="/w/mmproj.gguf",
        prompts="/w/system_prompts.json",
        te="/w/te.gguf",
        dit="/w/dit.gguf",
        vae="/w/video_vae.safetensors",
        audio_vae="/w/audio_vae.safetensors",
    )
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
        children = start_children(stack, h3v_weights, ready_timeout_s=1.0, poll_s=0.01)
    _llama_argv, sd_argv = pops
    assert "--diffusion-model" in sd_argv and "/w/dit.gguf" in sd_argv
    assert "--audio-vae" in sd_argv and sd_argv[sd_argv.index("--audio-vae") + 1] == "/w/audio_vae.safetensors"
    assert "--sigmas" in sd_argv and sd_argv[sd_argv.index("--sigmas") + 1] == "hyperflow-h3-flash-4"
    assert "--vae-tiling" in sd_argv
    assert "--offload-to-cpu" in sd_argv
    assert "--force-sdxl-vae-conv-scale" not in sd_argv
    children.stop()
```

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_supervisor.py::test_h3v_start_uses_audio_vae_sigmas_and_tiling -v
```

Expected: FAIL (`--audio-vae` missing).

- [ ] **Step 3: Implement**

After the trio `else` branch in `start_children`, if `stack.family == "h3v"`:

```python
        sd_cmd.extend(["--audio-vae", weights.audio_vae, "--vae-tiling"])
```

`--sigmas` already comes from `stack.sd.sigmas`. Existing klein/h3 tests must still lack `--audio-vae`.

- [ ] **Step 4: Run**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_supervisor.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/supervisor.py tests/test_supervisor.py
git commit -m "feat: sd-server audio-vae for h3v"
```

---

### Task 5: `SdClient.video`

**Files:**
- Modify: `src/flux3/sd_client.py`
- Modify: `tests/test_sd_client.py`

- [ ] **Step 1: Failing test**

```python
def test_video_posts_vid_gen_hires_and_polls():
    posts = []
    webm = b"webm-fixture"
    b64 = base64.b64encode(webm).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/sdcpp/v1/vid_gen"):
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "vjob", "status": "queued"})
        if request.method == "GET" and "/sdcpp/v1/jobs/vjob" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "id": "vjob",
                    "status": "completed",
                    "result": {
                        "output_format": "webm",
                        "fps": 24,
                        "frame_count": 226,
                        "b64_json": b64,
                    },
                },
            )
        return httpx.Response(404)

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("hyperflow-h3-flash-fl2va"),
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:9"),
        poll_s=0.01,
    )
    blob, fps, frames = client.video(
        prompt="a fox trots through snow",
        width=864,
        height=480,
        seed=None,
        steps=4,
        frames=226,
    )
    assert blob == webm
    assert fps == 24
    assert frames == 226
    body = posts[0]
    assert body["prompt"] == "a fox trots through snow"
    assert body["width"] == 864
    assert body["height"] == 480
    assert body["video_frames"] == 226
    assert body["fps"] == 24
    assert body["output_format"] == "webm"
    assert "seed" not in body
    assert body["sample_params"]["sample_steps"] == 4
    assert body["sample_params"]["sample_method"] == "euler"
    assert body["sample_params"]["custom_sigmas"] == [
        1.0, 0.962575853, 0.755781889, 0.312497854, 0.0,
    ]
    assert body["hires"]["enabled"] is True
    assert body["hires"]["upscaler"] == "Latent (bicubic)"
    assert body["hires"]["target_width"] == 1216
    assert body["hires"]["target_height"] == 672
    assert body["hires"]["steps"] == 4
    assert body["hires"]["custom_sigmas"] == body["sample_params"]["custom_sigmas"]
    assert "init_image" not in body
    assert "ref_images" not in body
```

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_sd_client.py::test_video_posts_vid_gen_hires_and_polls -v
```

Expected: FAIL (`video` missing).

- [ ] **Step 3: Implement `SdClient.video`**

Return type `tuple[bytes, int, int]` `(webm, fps, frame_count)`.

Post `/sdcpp/v1/vid_gen` with the JSON from the spec. Import `FLASH_4_SIGMAS` from `flux3.video`. Use `stack.sd` for method, cfg, hires fields. Include `seed` only if not None. Poll like `generate` but read `payload["result"]["b64_json"]` (strip `data:` prefix), `fps`, `frame_count`. Default `timeout_s` for this method: if `self._timeout_s` is the image 600, pass `timeout_s: float | None = None` and use `1800.0` when None.

Do not change `generate()` / `img_gen`.

- [ ] **Step 4: Run**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_sd_client.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/sd_client.py tests/test_sd_client.py
git commit -m "feat: sd-server vid_gen client with latent hires"
```

---

### Task 6: Engine.video + family 400s

**Files:**
- Modify: `src/flux3/engine.py`
- Modify: `tests/fake_engine.py`
- Modify: `tests/test_engine.py`

- [ ] **Step 1: Failing tests in `tests/test_engine.py`**

Reuse the inline GGUFEngine ready setup from `test_janku_generate_prepends_lazypos`.

```python
from flux3.engine import VideoResult
from flux3.errors import InvalidRequestError


def test_h3v_video_skips_pup_and_calls_sd_video():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("hyperflow-h3-flash-fl2va")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    engine._sd.video.return_value = (b"webm-fixture", 24, 226)
    result = engine.video(
        "a fox trots through snow",
        width=864,
        height=480,
        seed=None,
        steps=4,
        frames=226,
    )
    engine._pup.upsample.assert_not_called()
    engine._sd.video.assert_called_once()
    kwargs = engine._sd.video.call_args.kwargs
    assert kwargs["prompt"] == "a fox trots through snow"
    assert kwargs["width"] == 864
    assert kwargs["height"] == 480
    assert kwargs["frames"] == 226
    assert result.webm == b"webm-fixture"
    assert result.width == 1216
    assert result.height == 672
    assert result.fps == 24
    assert result.frame_count == 226
    assert result.revised_prompt == "a fox trots through snow"


def test_h3v_generate_is_family_400():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("hyperflow-h3-flash-fl2va")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._sd = MagicMock()
    with pytest.raises(InvalidRequestError) as exc:
        engine.generate("x", width=864, height=480, seed=None, steps=4)
    assert exc.value.param == "family"


def test_h3v_caption_still_calls_pup():
    engine = GGUFEngine()
    engine._ready = True
    engine._stack = load_stack("hyperflow-h3-flash-fl2va")
    engine._children = MagicMock(alive=MagicMock(return_value=True))
    engine._pup = MagicMock()
    engine._pup.upsample.return_value = "caption: x"
    engine._sd = MagicMock()
    img = _png_image()
    text = engine.caption("what is this", [img])
    assert text == "caption: x"
    engine._pup.upsample.assert_called_once()
```

Use the existing `_png_image` helper in `test_engine.py`.

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py::test_h3v_video_skips_pup_and_calls_sd_video tests/test_engine.py::test_h3v_generate_is_family_400 tests/test_engine.py::test_h3v_caption_still_calls_pup -v
```

Expected: FAIL (`video` / `VideoResult` missing).

- [ ] **Step 3: Implement**

```python
@dataclass(frozen=True)
class VideoResult:
    webm: bytes
    revised_prompt: str
    width: int
    height: int
    fps: int
    frame_count: int
```

Protocol + `GGUFEngine.video(...)`. Under `_lock`, 503 if children dead. If family != `h3v`, raise `InvalidRequestError("video generate is not supported on this stack", param="family")`. Call `sd.video(...)`. Result width/height are `stack.sd.hires_width/height`. `revised_prompt` is the user prompt. Skip pup.

At the start of `_run`, if family == `h3v`:

```python
raise InvalidRequestError("image generate is not supported on this stack", param="family")
```

(`edit` also goes through `_run`.)

FakeEngine:

```python
def _webm_bytes() -> bytes:
    return b"webm-fixture"

class FakeEngine:
    def __init__(...):
        self.video_calls: list[dict] = []
        ...

    def video(self, prompt, *, width, height, seed, steps, frames) -> VideoResult:
        self.video_calls.append({...})
        stack = self.stack
        return VideoResult(
            webm=_webm_bytes(),
            revised_prompt=prompt,
            width=stack.sd.hires_width or width,
            height=stack.sd.hires_height or height,
            fps=24,
            frame_count=frames,
        )
```

`LoadingEngine.video` → 503. `BoomEngine.video` → 500. `FakeEngine.generate` / `edit`: if `self.stack.family == "h3v"`, raise the same `InvalidRequestError` as GGUFEngine.

- [ ] **Step 4: Run**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_engine.py tests/test_fake_engine.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/engine.py tests/fake_engine.py tests/test_engine.py
git commit -m "feat: engine.video for HyperFlow h3v"
```

---

### Task 7: JobStore video kind

**Files:**
- Modify: `src/flux3/jobs.py`
- Modify: `tests/test_jobs.py`

- [ ] **Step 1: Failing test**

```python
from flux3.jobs import JobStore, video_payload
from flux3.engine import VideoResult


def test_video_job_succeeds_without_jpeg():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    store = _store()
    store.start_worker(engine)
    job = store.enqueue(
        kind="video",
        prompt="fox",
        width=864,
        height=480,
        seed=None,
        steps=4,
        loras=(),
        frames=226,
    )
    deadline = time.time() + 2
    while time.time() < deadline:
        got = store.get(job.id)
        if got and got.status == "succeeded":
            break
        time.sleep(0.01)
    assert got.status == "succeeded"
    assert got.result["output_format"] == "webm"
    assert got.result["size"] == "1216x672"
    assert got.result["frame_count"] == 226
    assert engine.video_calls[0]["frames"] == 226
    store.stop()
```

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py::test_video_job_succeeds_without_jpeg -v
```

Expected: FAIL (`frames` unexpected or kind treated as edit).

- [ ] **Step 3: Implement**

`Job.frames: int | None = None`. `enqueue(..., frames: int | None = None)`.

```python
def video_payload(result: VideoResult, *, created: int | None = None) -> dict:
    return {
        "created": int(time.time()) if created is None else created,
        "data": [
            {
                "b64_json": base64.b64encode(result.webm).decode("ascii"),
                "revised_prompt": result.revised_prompt,
            }
        ],
        "size": f"{result.width}x{result.height}",
        "output_format": "webm",
        "mime_type": "video/webm",
        "fps": result.fps,
        "frame_count": result.frame_count,
    }
```

In `_execute`:

```python
            if job.kind == "video":
                assert job.width is not None and job.height is not None
                assert job.frames is not None
                result_v = engine.video(
                    job.prompt,
                    width=job.width,
                    height=job.height,
                    seed=job.seed,
                    steps=job.steps,
                    frames=job.frames,
                )
                payload = video_payload(result_v)
            elif job.kind == "generate":
                ...
            else:
                ...
```

- [ ] **Step 4: Run**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_jobs.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/jobs.py tests/test_jobs.py
git commit -m "feat: job queue kind=video"
```

---

### Task 8: HTTP video route

**Files:**
- Modify: `src/flux3/schemas.py`
- Modify: `src/flux3/api.py`
- Modify: `tests/test_api.py`
- Modify: `tests/test_schemas.py`

- [ ] **Step 1: Failing HTTP tests in `tests/test_api.py`**

Need `_wait_job` already in this file.

```python
def test_video_generate_returns_webm_job():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "a fox trots through snow"},
    )
    assert response.status_code == 202
    job = response.json()
    assert job["kind"] == "video"
    done = _wait_job(client, job["id"])
    assert done["status"] == "succeeded"
    body = done["result"]
    assert body["output_format"] == "webm"
    assert body["mime_type"] == "video/webm"
    assert body["size"] == "1216x672"
    assert body["frame_count"] == 226
    raw = client.get(f"/v1/jobs/{job['id']}/video")
    assert raw.status_code == 200
    assert raw.content == b"webm-fixture"
    assert "webm" in raw.headers["content-type"]
    jpeg = client.get(f"/v1/jobs/{job['id']}/jpeg")
    assert jpeg.status_code == 409
    png = client.get(f"/v1/jobs/{job['id']}/png")
    assert png.status_code == 409


def test_video_aligns_216_frames():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox", "video_frames": 216},
    )
    done = _wait_job(client, response.json()["id"])
    assert done["status"] == "succeeded"
    assert engine.video_calls[0]["frames"] == 226


def test_video_rejects_4_frames():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox", "video_frames": 4},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "video_frames"


def test_video_on_klein_is_400():
    client = TestClient(create_app(FakeEngine()))
    response = client.post(
        "/v1/videos/generations",
        json={"prompt": "fox"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "family"


def test_image_generate_on_h3v_is_400():
    engine = FakeEngine()
    engine.switch("hyperflow-h3-flash-fl2va")
    client = TestClient(create_app(engine))
    response = client.post(
        "/v1/images/generations",
        json={"prompt": "fox"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "family"
```

Also a schema unit test in `tests/test_schemas.py` for `parse_video_request` default size/frames and steps≠4 → 400 `steps`.

- [ ] **Step 2: Run to fail**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py::test_video_generate_returns_webm_job tests/test_api.py::test_video_aligns_216_frames tests/test_api.py::test_video_rejects_4_frames tests/test_api.py::test_video_on_klein_is_400 tests/test_api.py::test_image_generate_on_h3v_is_400 -v
```

Expected: FAIL (404 route).

- [ ] **Step 3: Implement parse + routes**

`parse_video_request` in `schemas.py` (new dataclass `VideoRequest`: prompt, width, height, seed, steps, frames):

- prompt required
- family must be `h3v` else 400 `family` `"video generate is not supported on this stack"`
- `mask` / `negative_prompt` / `strength` / `lora` if present → 400 those params
- steps: omit → `limits.default_steps`; if sent and not in [min_steps, max_steps] → 400 `steps`
- size: omit → `limits.default_size`; `parse_video_size`
- video_frames: omit → `limits.default_frames`; else `_as_int` then `align_video_frames`
- seed optional

`api.py`:

- `generations` / `edits`: if `family == "h3v"` raise 400 `family` (`image generate is not supported on this stack` / `image edit is not supported on this stack`) **before** parse.
- New `POST /v1/videos/generations`: `_require_ready`; `parse_video_request`; `store.enqueue(kind="video", ..., frames=req.frames)`.
- `_job_response`: if `job.kind == "video"` return `job.result` as-is (no `_jpeg_result`).
- `_png_from_job`: if `job.kind == "video"` raise 409 `"job has no image"`.
- `GET /v1/jobs/{id}/video`: 404 missing; 409 if not succeeded video; else decode `b64_json` and return `Response(..., media_type="video/webm", headers=Content-Disposition attachment `{stem}.webm`)`.

- [ ] **Step 4: Run**

```bash
/home/kwai/pods/flux3/.venv/bin/python -m pytest tests/test_api.py tests/test_schemas.py tests/test_jobs.py tests/test_engine.py tests/test_video.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/flux3/schemas.py src/flux3/api.py tests/test_api.py tests/test_schemas.py
git commit -m "feat: POST /v1/videos/generations"
```

---

### Task 9: README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document**

In the env table, family list becomes `klein`, `sdxl`, `h3`, or `h3v`.

Add `flux3 stack hyperflow-h3-flash-fl2va` next to the other stack examples.

After the H3 Image paragraphs, add: HyperFlow H3 Flash (`hyperflow-h3-flash-fl2va`, family `h3v`) is 4-step T2VA with two-pass latent bicubic 864×480 → 1216×672, default 226 frames (~9.4 s at 24 fps). Image generate/edit 400 while loaded. Captions still pup. MiniMax-H3 Community License.

In API section, a curl for `/v1/videos/generations` + poll + `curl -o fox.webm "$TS:3333$JOB/video"`.

Do not rewrite the whole README.

- [ ] **Step 2: Commit**

```bash
git add README.md
git commit -m "docs: HyperFlow H3 Flash video API"
```

---

## Spec coverage

| Spec | Task |
|---|---|
| `h3v` toml + parse + mix errors | 1 |
| frame grid + ×32 size | 2 |
| audio VAE download | 3 |
| `--audio-vae` `--vae-tiling` `--sigmas hyperflow-h3-flash-4` | 4 |
| `vid_gen` + hires bicubic + flash-4 sigmas | 5 |
| skip pup; image 400 on h3v; caption pup | 6 |
| job `kind=video` webm payload | 7 |
| POST `/v1/videos/generations`, `/video`, jpeg 409, 216→226, 4 frames 400, klein video 400 | 8 |
| README | 9 |

Non-goals left out: studio Video tab, Ref2VA, first/last frame, learned upscaler, `flux3 video` CLI, `uv sync`.
