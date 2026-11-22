from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest


def test_nested_h3_latent_round_trip_fresh_comfy_process(tmp_path, monkeypatch):
    comfy_python = os.environ.get("FLUX3_COMFY_PYTHON")
    if not comfy_python:
        root = os.environ.get("FLUX3_COMFY_ROOT")
        comfy_python = str(Path(root) / ".venv/bin/python") if root else None
    if not comfy_python or not Path(comfy_python).exists():
        pytest.skip("Comfy Python not configured")
    repo = Path(__file__).parents[1]
    code = r'''
import os, torch
from pathlib import Path
from comfy.nested_tensor import NestedTensor
from scripts.comfy_flux3_checkpoint import Flux3SaveLatent
from flux3.checkpoints import publish_shot, reconstruct_checkpoint
root = Path(os.environ["FLUX3_CHECKPOINT_DIR"])
video = torch.tensor([[1.25, 2.5]], dtype=torch.float16)
audio = torch.tensor([[-3.0, 4.0, 5.5]], dtype=torch.float32)
latent = {"samples": NestedTensor([video, audio])}
node = Flux3SaveLatent()
a = node.save(latent, "stage1")["ui"]["flux3_checkpoints"][0]["filename"]
b = node.save(latent, "refined")["ui"]["flux3_checkpoints"][0]["filename"]
shot = publish_shot({"stage1": a, "refined": b}, {"test": True}, root)
value = reconstruct_checkpoint(shot, root)
assert torch.equal(value["stage1"]["samples"].tensors[0], video)
assert torch.equal(value["refined"]["samples"].tensors[1], audio)
'''
    env = {**os.environ, "FLUX3_CHECKPOINT_DIR": str(tmp_path),
           "PYTHONPATH": os.pathsep.join((str(repo), str(repo / "src"), os.environ.get("PYTHONPATH", "")))}
    subprocess.run([comfy_python, "-c", code], check=True, env=env)
