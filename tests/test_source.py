import json

import pytest

from flux3.source import SourceStore, replay_source


def test_source_store_hashes_inputs_and_detects_deletion(tmp_path):
    store = SourceStore(tmp_path)
    source_id = store.create(
        workflow={"1": {"class_type": "Generated", "inputs": {"seed": 7}}},
        inputs=[("../ref image.png", b"image-bytes")],
        metadata={"stack": "10Eros", "seed": 7},
        mp4=b"mp4",
    )
    manifest = replay_source(source_id, tmp_path)
    assert manifest["source_id"] == source_id
    assert manifest["inputs"][0]["sha256"]
    assert manifest["reproducibility"]["bit_identical_output"] is False
    path = tmp_path / source_id / manifest["inputs"][0]["stored_name"]
    path.unlink()
    with pytest.raises(FileNotFoundError, match="missing or mismatched"):
        replay_source(source_id, tmp_path)


def test_source_rejects_unsafe_id(tmp_path):
    with pytest.raises(FileNotFoundError):
        replay_source("../../etc/passwd", tmp_path)
