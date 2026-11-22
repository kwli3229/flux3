"""Durable, content-addressed shot source packages."""
from __future__ import annotations
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

def source_root() -> Path:
    return Path(os.environ.get("FLUX3_SOURCE_DIR", "~/.cache/flux3/sources")).expanduser()

def _safe(value: str) -> bool:
    return bool(re.fullmatch(r"src_[0-9a-f]{32}", value))

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def workflow_sha256(workflow: dict[str, Any]) -> str:
    return sha256(json.dumps(workflow, sort_keys=True).encode())

class SourceStore:
    """Write, validate, and restore immutable source manifests and inputs."""
    def __init__(self, root: Path | None = None):
        self.root = root or source_root()

    def create(self, *, workflow: dict[str, Any], inputs: list[tuple[str, bytes]], metadata: dict[str, Any], mp4: bytes | None = None) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        source_id = "src_" + uuid4().hex
        directory = self.root / source_id
        directory.mkdir(mode=0o700)
        records = []
        for original, data in inputs:
            digest = sha256(data)
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", f"{digest[:16]}-{Path(original).name or 'input.bin'}")
            (directory / name).write_bytes(data)
            records.append({"name": original, "stored_name": name, "sha256": digest, "size": len(data)})
        manifest = {"version": 1, "source_id": source_id, "workflow": workflow, "inputs": records, "metadata": metadata, "reproducibility": {"inputs_reproducible": True, "bit_identical_output": False}}
        if mp4 is not None:
            out = "output-" + sha256(mp4)[:16] + ".mp4"
            (directory / out).write_bytes(mp4)
            manifest["output"] = {"stored_name": out, "sha256": sha256(mp4), "size": len(mp4)}
        tmp = directory / ".manifest.tmp"
        tmp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
        os.replace(tmp, directory / "manifest.json")
        return source_id

    def load(self, source_id: str) -> dict[str, Any]:
        if not _safe(source_id):
            raise FileNotFoundError(source_id)
        directory = self.root / source_id
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest.get("source_id") != source_id:
            raise ValueError("source id mismatch")
        missing = []
        for item in manifest.get("inputs", []):
            path = directory / item["stored_name"]
            if not path.is_file() or sha256(path.read_bytes()) != item["sha256"]:
                missing.append(item["name"])
        output = manifest.get("output")
        if output:
            path = directory / output["stored_name"]
            if not path.is_file() or sha256(path.read_bytes()) != output["sha256"]:
                missing.append("original MP4")
        if missing:
            raise FileNotFoundError("missing or mismatched source inputs: " + ", ".join(missing))
        return manifest

    def replay(self, source_id: str, *, expected_dependencies: dict[str, Any] | None = None) -> dict[str, Any]:
        manifest = self.load(source_id)
        dependencies = manifest.get("metadata", {}).get("dependencies", {})
        if expected_dependencies:
            mismatched = {k: (dependencies.get(k), v) for k, v in expected_dependencies.items() if dependencies.get(k) != v}
            if mismatched:
                raise ValueError(f"source dependencies missing or mismatched: {mismatched}")
        directory = self.root / source_id
        restored = {item["name"]: (directory / item["stored_name"]).read_bytes() for item in manifest.get("inputs", [])}
        return {**manifest, "replay": {"workflow": manifest["workflow"], "inputs": restored}}

def replay_source(source_id: str, root: Path | None = None, *, expected_dependencies: dict[str, Any] | None = None) -> dict[str, Any]:
            return SourceStore(root).replay(source_id, expected_dependencies=expected_dependencies)
