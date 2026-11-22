from __future__ import annotations

import os
import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from flux3.errors import ServerError
from flux3.lora import embedding_dir, hires_upscaler_dir, lora_dir, models_dir
from flux3.stack import Stack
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

    def stop(self) -> None:
        for proc in (self.llama, self.sd, self.comfy):
            if proc is not None:
                _stop_proc(proc)

    def alive(self) -> bool:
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
        if stack.family == "qwen" and weights.te_vision:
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
