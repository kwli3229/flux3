import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from flux3.errors import ServerError
from flux3.stack import load_stack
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

SDXL_WEIGHTS = WeightPaths(
    pup="/w/pup.gguf",
    mmproj="/w/mmproj.gguf",
    prompts="/w/system_prompts.json",
    te="",
    dit="",
    vae="",
    checkpoint="/w/xl.safetensors",
)

KLEIN = load_stack("flux-3-klein")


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
        children = start_children(KLEIN, WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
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
    assert "--lora-model-dir" in sd_argv
    assert "--vae-tiling" in sd_argv
    assert sd_argv[sd_argv.index("--vae-tile-size") + 1] == "512x512"
    assert sd_argv[sd_argv.index("--vae-tile-overlap") + 1] == "0.5"
    assert "--force-sdxl-vae-conv-scale" not in sd_argv
    assert "--backend" not in sd_argv
    assert "--diffusion-fa" not in sd_argv
    assert "--audio-vae" not in sd_argv
    idx = sd_argv.index("--lora-model-dir")
    assert Path(sd_argv[idx + 1]).name == "loras" or Path(sd_argv[idx + 1]).exists()
    assert children.llama_url == "http://127.0.0.1:41001"
    assert children.sd_url == "http://127.0.0.1:41002"
    assert "-ngl" in llama_argv and str(KLEIN.llama.ngl) in llama_argv
    assert "-c" in llama_argv and str(KLEIN.llama.ctx) in llama_argv
    assert "--cfg-scale" in sd_argv and str(KLEIN.sd.cfg_scale) in sd_argv
    assert "--sampling-method" in sd_argv and KLEIN.sd.sampling_method in sd_argv
    children.stop()


def test_sd_argv_uses_flux3_lora_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path / "custom"))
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
        children = start_children(KLEIN, WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    _llama_argv, sd_argv = pops
    custom = str(tmp_path / "custom")
    assert "--lora-model-dir" in sd_argv
    assert custom in sd_argv
    assert sd_argv[sd_argv.index("--lora-model-dir") + 1] == custom
    assert (tmp_path / "custom").is_dir()
    children.stop()


def test_missing_binary_is_503():
    with patch("flux3.supervisor._binary", side_effect=ServerError("missing", status_code=503)):
        with pytest.raises(ServerError, match="missing"):
            start_children(KLEIN, WEIGHTS, ready_timeout_s=0.1)


def test_child_exit_during_wait_is_503():
    llama_proc = MagicMock()
    sd_proc = MagicMock()
    llama_proc.pid = 1
    sd_proc.pid = 2
    llama_polls = {"n": 0}

    def llama_poll():
        llama_polls["n"] += 1
        return None if llama_polls["n"] < 2 else 1

    llama_proc.poll.side_effect = llama_poll
    sd_proc.poll.return_value = None

    def fake_popen(argv, **kwargs):
        if argv[0] == "/bin/llama-server":
            return llama_proc
        return sd_proc

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    real_client = httpx.Client
    t0 = time.monotonic()
    with (
        patch("flux3.supervisor.subprocess.Popen", side_effect=fake_popen),
        patch("flux3.supervisor.free_localhost_port", side_effect=[41001, 41002]),
        patch("flux3.supervisor._binary", side_effect=lambda name, env: f"/bin/{name}"),
        patch(
            "flux3.supervisor.httpx.Client",
            side_effect=lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
        ),
    ):
        with pytest.raises(ServerError, match=r"llama-server.*exit 1") as excinfo:
            start_children(KLEIN, WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    assert excinfo.value.status_code == 503
    assert time.monotonic() - t0 < 0.5
    sd_proc.terminate.assert_called()


def test_sd_spawn_failure_stops_llama():
    llama_proc = MagicMock()
    llama_proc.poll.return_value = None
    llama_proc.pid = 1

    def fake_popen(argv, **kwargs):
        if argv[0] == "/bin/llama-server":
            return llama_proc
        raise PermissionError("sd-server")

    with (
        patch("flux3.supervisor.subprocess.Popen", side_effect=fake_popen),
        patch("flux3.supervisor.free_localhost_port", side_effect=[41001, 41002]),
        patch("flux3.supervisor._binary", side_effect=lambda name, env: f"/bin/{name}"),
    ):
        with pytest.raises(PermissionError, match="sd-server"):
            start_children(KLEIN, WEIGHTS, ready_timeout_s=0.1)
    llama_proc.terminate.assert_called()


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
        patch("flux3.supervisor.httpx.Client",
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


@pytest.mark.parametrize("cpu_helper", [False, True], ids=["gpu-helper", "cpu-helper"])
def test_h3_start_uses_trio_offload_and_sigmas(cpu_helper):
    from dataclasses import replace

    stack = load_stack("minimax-h3-image-heretic-q4")
    if cpu_helper:
        stack = replace(stack, llama=replace(stack.llama, ngl=0, mmproj_offload=False))
    assert stack.weights.te_file == "Qwen3-VL-32B-Ultra-Heretic-H3-L0-49-Q4_K_M.gguf"
    assert stack.weights.te_vision_file == "Qwen3-VL-32B-Ultra-Heretic-H3-mmproj-f16.gguf"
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
        children = start_children(stack, replace(WEIGHTS, te_vision="/w/h3-vision.gguf"), ready_timeout_s=1.0, poll_s=0.01)
    llama_argv, sd_argv = pops
    assert sd_argv[sd_argv.index("--llm_vision") + 1] == "/w/h3-vision.gguf"
    assert "--diffusion-model" in sd_argv and "/w/dit.gguf" in sd_argv
    assert "--llm" in sd_argv and "/w/te.gguf" in sd_argv
    assert "--vae" in sd_argv and "/w/ae.safetensors" in sd_argv
    assert "--offload-to-cpu" in sd_argv
    assert "--max-vram" in sd_argv and sd_argv[sd_argv.index("--max-vram") + 1] == "12"
    assert "--diffusion-fa" in sd_argv
    assert llama_argv[llama_argv.index("-ngl") + 1] == ("0" if cpu_helper else "99")
    assert ("--no-mmproj-offload" in llama_argv) is cpu_helper
    assert "--sigmas" in sd_argv and sd_argv[sd_argv.index("--sigmas") + 1] == "minimax-h3-image"
    assert "--vae-tiling" not in sd_argv
    assert "--force-sdxl-vae-conv-scale" not in sd_argv
    assert "--audio-vae" not in sd_argv
    children.stop()


def test_qwen_start_uses_llm_vision_and_model_args():
    stack = load_stack("qwen-image-21-turbo-uncensored")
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
    weights = WeightPaths(
        pup="/w/pup.gguf",
        mmproj="/w/mmproj.gguf",
        prompts="/w/system_prompts.json",
        te="/w/te.gguf",
        dit="/w/dit.gguf",
        vae="/w/ae.safetensors",
        te_vision="/w/mmproj-vision.gguf",
    )
    with (
        patch("flux3.supervisor.subprocess.Popen", side_effect=fake_popen),
        patch("flux3.supervisor.free_localhost_port", side_effect=[41001, 41002]),
        patch("flux3.supervisor._binary", side_effect=lambda name, env: f"/bin/{name}"),
        patch(
            "flux3.supervisor.httpx.Client",
            side_effect=lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
        ),
    ):
        children = start_children(stack, weights, ready_timeout_s=1.0, poll_s=0.01)
    llama_argv, sd_argv = pops
    assert sd_argv[sd_argv.index("--cfg-scale") + 1] == "1.0"
    assert sd_argv[sd_argv.index("--sampling-method") + 1] == "euler"
    assert "--sigmas" in sd_argv and sd_argv[sd_argv.index("--sigmas") + 1] == "qwen-image-2.1-turbo"
    assert "--llm_vision" in sd_argv and sd_argv[sd_argv.index("--llm_vision") + 1] == "/w/mmproj-vision.gguf"
    assert "--vae-tiling" in sd_argv
    assert sd_argv[sd_argv.index("--vae-tile-size") + 1] == "256x256"
    assert sd_argv[sd_argv.index("--vae-tile-overlap") + 1] == "0.5"
    assert "--model-args" in sd_argv
    assert sd_argv[sd_argv.index("--model-args") + 1] == "qwen_image_2_1_prefix_cache=true"
    children.stop()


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
    assert sd_argv[sd_argv.index("--vae-tile-size") + 1] == "256x256"
    assert sd_argv[sd_argv.index("--vae-tile-overlap") + 1] == "0.5"
    assert "--offload-to-cpu" in sd_argv
    assert "--hires-upscalers-dir" in sd_argv
    assert "--backend" in sd_argv
    assert sd_argv[sd_argv.index("--backend") + 1] == "all=cuda"
    assert "--diffusion-fa" in sd_argv
    assert "--force-sdxl-vae-conv-scale" not in sd_argv
    children.stop()


def test_comfy_start_spawns_main_py_only(tmp_path, monkeypatch):
    stack = load_stack("10eros-max-turbo-beta7")
    comfy_root = tmp_path / "h3v-comfy"
    comfy_root.mkdir()
    (comfy_root / "main.py").write_text("# comfy\n")
    monkeypatch.setenv("FLUX3_COMFY_ROOT", str(comfy_root))
    pops = []

    def fake_popen(argv, **kwargs):
        pops.append(argv)
        proc = MagicMock()
        proc.poll.return_value = None
        proc.pid = 1
        return proc

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {}})
        return httpx.Response(404)

    real_client = httpx.Client
    with (
        patch("flux3.supervisor.subprocess.Popen", side_effect=fake_popen),
        patch("flux3.supervisor.free_localhost_port", return_value=8188),
        patch(
            "flux3.supervisor.httpx.Client",
            side_effect=lambda *args, **kwargs: real_client(transport=httpx.MockTransport(handler)),
        ),
    ):
        children = start_children(stack, WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    assert len(pops) == 1
    argv = pops[0]
    assert str(comfy_root / "main.py") in argv
    assert "--listen" in argv and argv[argv.index("--listen") + 1] == "127.0.0.1"
    assert "--port" in argv and argv[argv.index("--port") + 1] == "8188"
    assert children.llama is None and children.sd is None
    assert children.comfy_url == "http://127.0.0.1:8188"
    children.stop()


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
    assert "--force-sdxl-vae-conv-scale" in sd_argv
    assert "--vae-tiling" in sd_argv
    assert sd_argv[sd_argv.index("--vae-tile-size") + 1] == "256x256"
    assert sd_argv[sd_argv.index("--vae-tile-overlap") + 1] == "0.5"
    children.stop()


def test_sd_argv_uses_flux3_embd_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUX3_EMBD_DIR", str(tmp_path / "embeds"))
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
        children = start_children(KLEIN, WEIGHTS, ready_timeout_s=1.0, poll_s=0.01)
    _llama_argv, sd_argv = pops
    custom = str(tmp_path / "embeds")
    assert "--embd-dir" in sd_argv
    assert sd_argv[sd_argv.index("--embd-dir") + 1] == custom
    assert (tmp_path / "embeds").is_dir()
    children.stop()

