from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from flux3.errors import ServerError
from flux3.lora import embedding_dir, hires_upscaler_dir, lora_dir, models_dir
from flux3.stack import MayaStack, Stack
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


def _stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        proc.wait()


def _raise_if_exited(name: str, proc: subprocess.Popen) -> None:
    code = proc.poll()
    if code is not None:
        raise ServerError(f"{name} exited before ready (exit {code})", status_code=503)


@dataclass
class ChildServers:
    llama: subprocess.Popen | None
    sd: subprocess.Popen | None
    llama_url: str
    sd_url: str
    comfy: subprocess.Popen | None = None
    comfy_url: str = ""
    maya: subprocess.Popen | None = None
    maya_url: str = ""

    def stop(self) -> None:
        if self.maya is not None:
            try:
                _stop_proc(self.maya)
            finally:
                # Also reap the engine and vision worker on abnormal server exit.
                try:
                    os.killpg(self.maya.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for proc in (self.llama, self.sd, self.comfy):
            if proc is not None:
                _stop_proc(proc)

    def alive(self) -> bool:
        if self.maya is not None:
            return self.maya.poll() is None
        if self.comfy is not None:
            return self.comfy.poll() is None
        return (
            self.llama is not None
            and self.sd is not None
            and self.llama.poll() is None
            and self.sd.poll() is None
        )


def _wait_http(
    url: str,
    ok,
    *,
    timeout_s: float,
    poll_s: float,
    name: str,
    procs: tuple[tuple[str, subprocess.Popen], ...] = (),
) -> None:
    deadline = time.monotonic() + timeout_s
    last = "not contacted"
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() <= deadline:
            for proc_name, proc in procs:
                _raise_if_exited(proc_name, proc)
            try:
                response = client.get(url)
                if ok(response):
                    for proc_name, proc in procs:
                        _raise_if_exited(proc_name, proc)
                    return
                last = f"HTTP {response.status_code} {response.text[:200]}"
            except ServerError:
                raise
            except Exception as exc:
                last = str(exc)
            time.sleep(poll_s)
    raise ServerError(f"{name} did not become ready: {last}", status_code=503)


def start_children(
    stack: Stack,
    weights: WeightPaths,
    *,
    ready_timeout_s: float = 600.0,
    poll_s: float = 1.0,
) -> ChildServers:
    if stack.family == "h3v-comfy":
        return _start_comfy(stack, ready_timeout_s=ready_timeout_s, poll_s=poll_s)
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
        "-ngl", str(stack.llama.ngl),
        "-c", str(stack.llama.ctx),
    ]
    if not stack.llama.mmproj_offload:
        llama_cmd.append("--no-mmproj-offload")
    lora_path = lora_dir()
    lora_path.mkdir(parents=True, exist_ok=True)
    embd_path = embedding_dir()
    embd_path.mkdir(parents=True, exist_ok=True)
    sd_cmd = [
        sd_bin,
        "--listen-ip", sd_host,
        "--listen-port", str(sd_port),
    ]
    if stack.family == "sdxl":
        sd_cmd.extend([
            "--model", weights.checkpoint,
        ])
    else:
        sd_cmd.extend([
            "--diffusion-model", weights.dit,
            "--llm", weights.te,
            "--vae", weights.vae,
        ])
        if stack.family in {"h3", "qwen"} and weights.te_vision:
            sd_cmd.extend(["--llm_vision", weights.te_vision])
        if stack.family == "h3v-sdcpp":
            hires_path = hires_upscaler_dir()
            hires_path.mkdir(parents=True, exist_ok=True)
            sd_cmd.extend([
                "--audio-vae", weights.audio_vae,
                "--hires-upscalers-dir", str(hires_path),
            ])
    sd_cmd.extend([
        "--cfg-scale", str(stack.sd.cfg_scale),
        "--sampling-method", stack.sd.sampling_method,
        "--lora-model-dir", str(lora_path),
        "--embd-dir", str(embd_path),
    ])
    if stack.sd.offload_to_cpu:
        sd_cmd.append("--offload-to-cpu")
    if stack.sd.max_vram is not None:
        sd_cmd.extend(["--max-vram", str(stack.sd.max_vram)])
    if stack.sd.sigmas:
        sd_cmd.extend(["--sigmas", stack.sd.sigmas])
    if stack.sd.model_args:
        sd_cmd.extend(["--model-args", stack.sd.model_args])
    if stack.sd.scheduler:
        sd_cmd.extend(["--scheduler", stack.sd.scheduler])
    if stack.sd.vae_tiling:
        sd_cmd.append("--vae-tiling")
    if stack.sd.vae_tile_size:
        sd_cmd.extend(["--vae-tile-size", stack.sd.vae_tile_size])
    if stack.sd.vae_tile_overlap is not None:
        sd_cmd.extend(["--vae-tile-overlap", str(stack.sd.vae_tile_overlap)])
    if stack.sd.force_sdxl_vae_conv_scale:
        sd_cmd.append("--force-sdxl-vae-conv-scale")
    if stack.sd.backend:
        sd_cmd.extend(["--backend", stack.sd.backend])
    if stack.sd.diffusion_fa:
        sd_cmd.append("--diffusion-fa")
    llama = subprocess.Popen(llama_cmd)
    try:
        sd = subprocess.Popen(sd_cmd)
    except Exception:
        _stop_proc(llama)
        raise
    children = ChildServers(
        llama=llama,
        sd=sd,
        llama_url=f"http://{llama_host}:{llama_port}",
        sd_url=f"http://{sd_host}:{sd_port}",
    )
    procs = (("llama-server", llama), ("sd-server", sd))
    try:
        _wait_http(
            f"{children.llama_url}/health",
            lambda r: r.status_code == 200,
            timeout_s=ready_timeout_s,
            poll_s=poll_s,
            name="llama-server",
            procs=procs,
        )
        _wait_http(
            f"{children.sd_url}/sdcpp/v1/models/status",
            lambda r: r.status_code == 200 and r.json().get("state") == "ready",
            timeout_s=ready_timeout_s,
            poll_s=poll_s,
            name="sd-server",
            procs=procs,
        )
        for proc_name, proc in procs:
            _raise_if_exited(proc_name, proc)
    except Exception:
        children.stop()
        raise
    return children


def start_maya(stack: MayaStack, *, ready_timeout_s: float = 90, poll_s: float = 0.25) -> ChildServers:
    if stack.engine == "basalt":
        return start_basalt(stack, ready_timeout_s=ready_timeout_s, poll_s=poll_s)
    if stack.engine == "llama":
        return start_llama_chat(stack, ready_timeout_s=ready_timeout_s, poll_s=poll_s)
    root = Path(os.environ.get("FLUX3_MAYA_ROOT") or repo_root() / "vendor/maya-inkling-mini").resolve()
    model = (models_dir() / stack.model).resolve()
    mmproj = (models_dir() / stack.mmproj).resolve()
    python = root / ".venv/bin/python"
    server = root / "serve/server.py"
    engine = root / "build/maya-ik2"
    vision = root / "build-vision/bin/maya-vision"
    tokenizer = root / "ik2/tokenizer"
    for path in (model, mmproj, python, server, engine, vision, tokenizer):
        if not path.exists():
            raise ServerError(f"Maya asset missing at {path}; see docs/maya-inkling.md", status_code=503)
    state = root / ".flux3-logs"
    state.mkdir(exist_ok=True)
    config = state / "flux3-maya.json"
    config.write_text(json.dumps({
        "exe": str(engine),
        "args": ["--model", str(model), "--max-context", str(stack.context)],
        "env": {"IK2_KV": "fp8", "IK2_GATE_TILE": "64", "IK2_GATE_BF16": "1",
                "IK2_Q8_UNROLL": "1", "IK2_BATCH_PREFILL": "1"},
        "log": str(state / "flux3-maya.log"),
        "tokenizer": str(tokenizer), "model_name": stack.id,
        "vision": {"exe": str(vision), "mmproj": str(mmproj), "model": str(model),
                   "gpu": False, "resident": True},
    }))
    port = free_localhost_port()
    proc = subprocess.Popen(
        [str(python), str(Path(__file__).with_name("maya_server.py")), "--engine", "maya", "--config", str(config),
         "--host", "127.0.0.1", "--port", str(port), "--api-key", ""],
        cwd=root, start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    children = ChildServers(None, None, "", "", maya=proc, maya_url=url)
    try:
        _wait_http(f"{url}/health", lambda r: r.status_code == 200 and r.json().get("model") == stack.id,
                   timeout_s=ready_timeout_s, poll_s=poll_s, name="Maya", procs=(("Maya", proc),))
    except BaseException:
        children.stop()
        raise
    return children


def start_basalt(stack: MayaStack, *, ready_timeout_s=90, poll_s=0.25) -> ChildServers:
    root = Path(os.environ.get("FLUX3_BASALT_ROOT") or repo_root() / "vendor/basalt-rtx40").resolve()
    dist = Path(os.environ.get("FLUX3_BASALT_DIST") or repo_root() / "vendor/basalt-rtx40-dist/basalt-rtx40-v0.3.2-linux-x64").resolve()
    binary, python = dist / "bin/basalt", root / ".venv/bin/python"
    model = (models_dir() / stack.model).resolve()
    settings = stack.basalt
    profile = dist / "data/profiles" / settings.expert_profile
    assets = [binary, python, model, profile]
    if settings.vision == "cpu":
        assets.append(dist / "bin/basalt-vision")
    for path in assets:
        if not path.is_file():
            raise ServerError(f"Basalt asset missing at {path}; see docs/basalt-stack.md", status_code=503)
    state = root / ".flux3-logs"
    state.mkdir(exist_ok=True)
    port = free_localhost_port()
    config = state / "flux3-basalt.json"
    engine: dict[str, int | str | bool] = {"vram-reserve-mib": 1024, "expert-profile": str(profile)}
    if settings.resident_experts:
        engine["resident-experts"] = True
    if settings.ple_io is not None:
        engine["ple-io"] = settings.ple_io
    config.write_text(json.dumps({
        "version": 2,
        "models": [{"model": str(model), "alias": stack.id, "gpu": "0", "max-context": stack.context,
                    "kv": "int8", "vision": settings.vision, "idle-unload": 300}],
        "engine": engine,
        "server": {"host": "127.0.0.1", "port": port},
    }))
    proc = subprocess.Popen(
        [str(binary), "serve", "--config", str(config), "--python", str(python)],
        cwd=dist, start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    children = ChildServers(None, None, "", "", maya=proc, maya_url=url)
    try:
        _wait_http(f"{url}/health", lambda r: r.status_code == 200 and r.json().get("loaded") is True,
                   timeout_s=max(ready_timeout_s, 300), poll_s=poll_s, name="Basalt", procs=(("Basalt", proc),))
    except BaseException:
        children.stop()
        raise
    return children


def start_llama_chat(stack: MayaStack, *, ready_timeout_s=90, poll_s=0.25) -> ChildServers:
    root = Path(repo_root() / "vendor/llama.cpp").resolve()
    binary = Path(os.environ.get("FLUX3_CHAT_LLAMA_BIN") or root / "build/bin/llama-server").resolve()
    model = (models_dir() / stack.model).resolve()
    vision = (models_dir() / stack.mmproj).resolve()
    for path in (binary, model, vision):
        if not path.is_file():
            raise ServerError(f"llama.cpp asset missing at {path}; see docs/qwen4.md", status_code=503)
    port = free_localhost_port()
    proc = subprocess.Popen(
        [str(binary), "--model", str(model), "--mmproj", str(vision),
         "--alias", stack.id, "--load-mode", "mmap", "--lazy-mode", "on",
         "--n-gpu-layers", "99", "--no-mmproj-offload", "--parallel", "1",
         "--cache-type-k", "q4_0", "--cache-type-v", "q4_0", "--flash-attn", "on",
         "--ctx-size", str(stack.context), "--host", "127.0.0.1", "--port", str(port)],
        cwd=root, start_new_session=True,
    )
    url = f"http://127.0.0.1:{port}"
    children = ChildServers(None, None, "", "", maya=proc, maya_url=url)
    try:
        _wait_http(f"{url}/health", lambda r: r.status_code == 200,
                   timeout_s=max(ready_timeout_s, 300), poll_s=poll_s, name="llama.cpp", procs=(("llama.cpp", proc),))
    except BaseException:
        children.stop()
        raise
    return children


def _comfy_python() -> str:
    override = os.environ.get("FLUX3_COMFY_PYTHON")
    if override:
        return override
    root = Path(os.environ.get("FLUX3_COMFY_ROOT") or (repo_root() / "vendor" / "comfyui"))
    venv = root / ".venv" / "bin" / "python"
    if venv.is_file():
        return str(venv)
    return "python3"


def _start_comfy(stack: Stack, *, ready_timeout_s: float, poll_s: float) -> ChildServers:
    root = Path(os.environ.get("FLUX3_COMFY_ROOT") or (repo_root() / "vendor" / "comfyui"))
    main = root / "main.py"
    if not main.is_file():
        raise ServerError(
            f"ComfyUI not found at {root}; run scripts/setup-comfy.sh",
            status_code=503,
        )
    models_dir().mkdir(parents=True, exist_ok=True)
    host = os.environ.get("FLUX3_COMFY_HOST", "127.0.0.1")
    port = free_localhost_port()
    cmd = [
        _comfy_python(),
        str(main),
        "--listen",
        host,
        "--port",
        str(port),
        "--disable-auto-launch",
    ]
    input_dir = os.environ.get("FLUX3_COMFY_INPUT_DIR")
    if input_dir:
        cmd.extend(["--input-directory", input_dir])
    output_dir = os.environ.get("FLUX3_COMFY_OUTPUT_DIR")
    if output_dir:
        cmd.extend(["--output-directory", output_dir])
    proc = subprocess.Popen(cmd, cwd=str(root))
    url = f"http://{host}:{port}"
    children = ChildServers(
        llama=None,
        sd=None,
        llama_url="",
        sd_url="",
        comfy=proc,
        comfy_url=url,
    )
    try:
        _wait_http(
            f"{url}/system_stats",
            lambda r: r.status_code == 200,
            timeout_s=ready_timeout_s,
            poll_s=poll_s,
            name="comfyui",
            procs=(("comfyui", proc),),
        )
    except Exception:
        children.stop()
        raise
    return children
