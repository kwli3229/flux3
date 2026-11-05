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
