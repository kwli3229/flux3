import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from flux3.comfy_client import ComfyClient
from flux3.comfy_dependencies import comfy_dependencies
from flux3.source import SourceStore, workflow_sha256
from flux3.stack import load_stack


@pytest.fixture
def replay_fixture(tmp_path, monkeypatch):
    root = tmp_path / "comfy"
    root.mkdir()
    monkeypatch.setenv("FLUX3_COMFY_ROOT", str(root))
    monkeypatch.setenv("FLUX3_SOURCE_DIR", str(tmp_path / "sources"))
    custom = root / "custom_nodes"
    custom.mkdir()
    files = {
        "model": root / "model.safetensors",
        "lora": root / "style.safetensors",
        "sidecar": root / "model.safetensors.quantization.json",
        "core": root / "main.py",
        "custom": custom / "node.py",
    }
    for name, path in files.items():
        path.write_bytes(name.encode())
    slots = {
        ("diffusion_models", "model.safetensors"): files["model"],
        ("loras", "style.safetensors"): files["lora"],
    }

    def probe(command, *, input, **kwargs):
        return SimpleNamespace(stdout=json.dumps({
            "python": "3.12.0",
            "comfyui": "0.45.0",
            "models": [str(slots[tuple(ref)]) for ref in json.loads(input)],
            "custom_nodes": [str(custom)],
        }))

    monkeypatch.setattr("flux3.comfy_dependencies.subprocess.run", probe)
    original = tmp_path / "original.png"
    original.write_bytes(b"original upload bytes")
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": files["model"].name}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": files["lora"].name}},
        "3": {"class_type": "LoadImage", "inputs": {"image": original.name}},
        "4": {"class_type": "Other", "inputs": {"image": original.name}},
        "5": {"class_type": "Other", "inputs": {"image": ["3", 0]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": ["3", 0]}},
    }
    stack = load_stack("10eros-max-turbo-beta7")
    store = SourceStore()
    source_id = store.create(
        workflow=graph,
        inputs=[(original.name, original.read_bytes())],
        metadata={"dependencies": {
            "stack_id": stack.id,
            "workflow_sha256": workflow_sha256(graph),
            **comfy_dependencies(graph, root),
        }},
        mp4=b"original MP4",
    )
    original.unlink()
    return stack, source_id, store.root / source_id / "manifest.json", files


def test_replay_submission_restores_deleted_upload(replay_fixture):
    stack, source_id, manifest, _ = replay_fixture
    requests = []

    def handler(request):
        requests.append(request.url.path)
        if request.url.path == "/upload/image":
            assert b"original upload bytes" in request.read()
            return httpx.Response(200, json={"name": "restored.png"})
        graph = json.loads(request.read())["prompt"]
        assert graph["3"]["inputs"]["image"] == "restored.png"
        assert graph["4"]["inputs"]["image"] == "original.png"
        assert graph["5"]["inputs"]["image"] == ["3", 0]
        assert graph["6"]["inputs"]["image"] == ["3", 0]
        return httpx.Response(200, json={"prompt_id": "replay-prompt"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = ComfyClient("http://127.0.0.1:8188", stack, http=http)
        assert client.replay_submission(source_id) == "replay-prompt"
    assert requests == ["/upload/image", "/prompt"]
    assert json.loads(manifest.read_text())["workflow"]["3"]["inputs"]["image"] == "original.png"


@pytest.mark.parametrize("changed", ["workflow", "model", "lora", "sidecar", "core", "custom", "missing"])
def test_replay_rejects_changed_dependencies_before_http(replay_fixture, changed):
    stack, source_id, manifest, files = replay_fixture
    if changed == "workflow":
        record = json.loads(manifest.read_text())
        record["workflow"]["4"]["inputs"]["image"] = "different.png"
        manifest.write_text(json.dumps(record))
    elif changed == "missing":
        files["sidecar"].unlink()
    else:
        path = files[changed]
        path.write_bytes(path.read_bytes().upper())  # Same size replacement.

    def handler(request):
        pytest.fail(f"replay made an HTTP request before validation: {request.url}")

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = ComfyClient("http://127.0.0.1:8188", stack, http=http)
        with pytest.raises(ValueError, match="workflow hash|dependencies changed"):
            client.replay_submission(source_id)
