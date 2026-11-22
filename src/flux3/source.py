"""Durable, content-addressed shot source packages.

Packages live in FLUX3_SOURCE_DIR (outside the repository) and contain only
replay inputs/metadata; model weights remain shared runtime assets.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4


def source_root() -> Path:
    return Path(os.environ.get("FLUX3_SOURCE_DIR", "~/.cache/flux3/sources")).expanduser()


def _safe(value: str) -> bool:
    return bool(re.fullmatch(r"src_[0-9a-f]{32}", value))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class SourceStore:
    """Write and validate immutable source manifests and uploaded inputs."""

    def __init__(self, root: Path | None = None):
        self.root = root or source_root()

    def create(self, *, workflow: dict[str, Any], inputs: list[tuple[str, bytes]],
               metadata: dict[str, Any], mp4: bytes | None = None) -> str:
        self.root.mkdir(parents=True, exist_ok=True)
        source_id = "src_" + uuid4().hex
        directory = self.root / source_id
        directory.mkdir(mode=0o700)
        records = []
        for original, data in inputs:
            digest = sha256(data)
            name = f"{digest[:16]}-{Path(original).name or 'input.bin'}"
            name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
            (directory / name).write_bytes(data)
            records.append({"name": original, "stored_name": name, "sha256": digest, "size": len(data)})
        manifest = {"version": 1, "source_id": source_id,
                    "workflow": workflow, "inputs": records,
                    "metadata": metadata, "reproducibility": {
                        "inputs_reproducible": True,
                        "bit_identical_output": False,
                    }}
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
        if missing:
            raise FileNotFoundError("missing or mismatched source inputs: " + ", ".join(missing))
        return manifest


def replay_source(source_id: str, root: Path | None = None) -> dict[str, Any]:
    """Load a source package and validate every input; never substitutes files."""
    return SourceStore(root).load(source_id)
