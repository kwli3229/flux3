from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

from flux3.comfy_client import ComfyClient, load_workflow, patch_workflow, _output_file
from flux3.lora import LoraSpec
from flux3.stack import load_stack


def test_patch_workflow_sets_prompt_size_frames_steps():
    path = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.json"
    graph = patch_workflow(
        load_workflow(path),
        prompt="a fox",
        width=640,
        height=352,
        frames=56,
        steps=8,
        seed=7,
        refiner_steps=3,
    )
    node = graph["131"]["inputs"]
    assert node["prompt"] == "a fox"
    assert node["width"] == 320
    assert node["height"] == 192
    assert graph["127"]["inputs"]["unet_name"].endswith("activation_learned_HQ.safetensors")
    assert graph["129"]["inputs"]["noise_seed"] == 7
    assert abs(graph["133"]["inputs"]["value"] - 56 / 24) < 1e-3
    assert graph["124"]["inputs"]["steps"] == 8
    assert graph["167"]["inputs"]["steps"] == 3
    assert graph["164"]["inputs"]["width"] == 640
    assert graph["164"]["inputs"]["height"] == 352
    assert graph["160"]["inputs"]["width"] == 640
    assert graph["160"]["inputs"]["height"] == 352
    assert graph["173"]["inputs"]["model"] == ["127", 0]
    assert graph["128"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    assert graph["160"]["inputs"]["offload_model"] is True
    assert graph["162"]["inputs"]["tile_size_mode"] == "specific_size"
    assert graph["162"]["inputs"]["upscale_width"] == 640
    assert graph["162"]["inputs"]["upscale_height"] == 352
    assert graph["162"]["inputs"]["tile_width"] == 384
    assert graph["162"]["inputs"]["tile_height"] == 352


@pytest.mark.parametrize("preset_index", [0, 1])
def test_patch_workflow_applies_video_style_model_only(preset_index):
    stack = load_stack("10eros-max-turbo-beta7")
    workflow = load_workflow(stack.workflow_path())
    params = dict(prompt="seedreamstyle. A fox in snow", width=960, height=544,
                  frames=5, steps=6, seed=7)
    name = stack.comfy.loras[preset_index].file
    base = patch_workflow(workflow, **params)
    assert patch_workflow(workflow, **params, loras=(LoraSpec(name, 0),)) == base
    styled = patch_workflow(workflow, **params, loras=(LoraSpec(name, 0.75),))
    lora_id, = styled.keys() - base.keys()
    assert styled[lora_id] == {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": ["127", 0], "lora_name": name, "strength_model": 0.75},
    }
    assert styled["173"]["inputs"]["model"] == [lora_id, 0]
    assert workflow["173"]["inputs"]["model"] == ["127", 0]
    assert {key for key in base if styled[key] != base[key]} == {"173"}


def test_patch_workflow_uses_size_as_final_and_halves_stage1():
    path = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.json"
    graph = patch_workflow(
        load_workflow(path),
        prompt="a fox",
        width=1920,
        height=1088,
        frames=56,
        steps=8,
        seed=7,
    )
    assert graph["131"]["inputs"]["width"] == 960
    assert graph["131"]["inputs"]["height"] == 544
    assert graph["164"]["inputs"]["width"] == 1920
    assert graph["164"]["inputs"]["height"] == 1088
    assert graph["160"]["inputs"]["width"] == 1920
    assert graph["160"]["inputs"]["height"] == 1088
    assert graph["162"]["inputs"]["upscale_width"] == 1920
    assert graph["162"]["inputs"]["upscale_height"] == 1088
    assert graph["162"]["inputs"]["tile_width"] == 1024
    assert graph["162"]["inputs"]["tile_height"] == 1088
    assert graph["162"]["inputs"]["spatial_w_overlap"] == 128
    assert graph["162"]["inputs"]["fade_width"] == 64
    assert graph["162"]["inputs"]["masked_area_noise"] == 0.08
    assert graph["162"]["inputs"]["grid_cols"] == 2
    assert graph["162"]["inputs"]["grid_rows"] == 1
    assert "first_frame" not in graph["131"]["inputs"]
    assert "last_frame" not in graph["131"]["inputs"]


def test_patch_workflow_wires_first_last_load_image():
    path = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.json"
    graph = patch_workflow(
        load_workflow(path),
        prompt="a fox",
        width=1920,
        height=1088,
        frames=56,
        steps=8,
        seed=7,
        first_frame_name="first.png",
        last_frame_name="last.png",
    )
    first = graph["131"]["inputs"]["first_frame"]
    last = graph["131"]["inputs"]["last_frame"]
    assert first[1] == 0 and last[1] == 0
    assert graph[first[0]]["class_type"] == "LoadImage"
    assert graph[first[0]]["inputs"]["image"] == "first.png"
    assert graph[last[0]]["class_type"] == "LoadImage"
    assert graph[last[0]]["inputs"]["image"] == "last.png"
    assert "first_frame" not in graph["164"]["inputs"]


def test_patch_workflow_reference_swaps_cond_and_wires_pictures():
    path = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.json"
    graph = patch_workflow(
        load_workflow(path),
        prompt="a girl dances",
        width=1920,
        height=1088,
        frames=56,
        steps=8,
        seed=7,
        mode="reference",
        ref_image_names=["a.png", "b.png"],
        ref_image_size="match",
    )
    assert graph["131"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert graph["164"]["class_type"] == "MiniMaxH3ReferenceToVideo"
    assert "<Picture 1>" in graph["131"]["inputs"]["prompt"]
    assert "<Picture 2>" in graph["131"]["inputs"]["prompt"]
    assert graph["131"]["inputs"]["ref_image_size"] == "match"
    assert "distilled_adapter" not in graph["131"]["inputs"]
    pic0 = graph["131"]["inputs"]["ref_images.ref_image_0"]
    pic1 = graph["131"]["inputs"]["ref_images.ref_image_1"]
    assert "ref_image_0" not in graph["131"]["inputs"]
    assert graph[pic0[0]]["inputs"]["image"] == "a.png"
    assert graph[pic1[0]]["inputs"]["image"] == "b.png"
    assert graph["164"]["inputs"]["ref_images.ref_image_0"] == pic0
    assert graph["164"]["inputs"]["ref_images.ref_image_1"] == pic1


def test_patch_workflow_3x2_tiles():
    path = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.json"
    graph = patch_workflow(
        load_workflow(path),
        prompt="a fox",
        width=1920,
        height=1088,
        frames=56,
        steps=8,
        seed=7,
        tile_cols=3,
        tile_rows=2,
        tile_overlap=128,
        tile_fade=64,
        masked_area_noise=0.08,
    )
    split = graph["162"]["inputs"]
    assert split["grid_cols"] == 3
    assert split["grid_rows"] == 2
    assert split["tile_width"] == 736
    assert split["tile_height"] == 608
    assert split["spatial_w_overlap"] == 128
    assert split["spatial_h_overlap"] == 128
    assert split["fade_width"] == 64
    assert split["fade_height"] == 64
    assert split["masked_area_noise"] == 0.08


def test_comfy_client_posts_prompt_and_reads_history(tmp_path, monkeypatch):
    monkeypatch.setenv("FLUX3_SOURCE_DIR", str(tmp_path / "sources"))
    monkeypatch.setattr("flux3.comfy_client.comfy_dependencies", lambda graph, root: {})
    video = tmp_path / "out.mp4"
    video.write_bytes(b"\x00\x00\x00\x18ftypisom")
    stack = load_stack("10eros-max-turbo-beta7")
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/prompt"):
            posts.append(request)
            return httpx.Response(200, json={"prompt_id": "p1"})
        if request.url.path.endswith("/history/p1"):
            return httpx.Response(
                200,
                json={
                    "p1": {
                        "status": {"status_str": "success", "completed": True},
                        "outputs": {
                            "9": {
                                "gifs": [
                                    {
                                        "filename": "out.mp4",
                                        "fullpath": str(video),
                                    }
                                ]
                            }
                        },
                    }
                },
            )
        return httpx.Response(404)

    client = ComfyClient(
        "http://127.0.0.1:9",
        stack,
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:9"),
        poll_s=0.01,
    )
    with patch("flux3.comfy_client.mp4_first_frame_jpeg", return_value=b"jpeg"):
        mp4, poster, fps, frames, checkpoint_id = client.video(
            "fox", width=640, height=352, seed=None, steps=8, frames=56
        )
    assert mp4 == video.read_bytes()
    assert poster == b"jpeg"
    assert fps == 24
    assert frames == 56
    assert checkpoint_id is None  # No checkpoint nodes in the mocked history.
    assert posts


def test_output_file_resolves_filename_under_comfy_output(tmp_path, monkeypatch):
    video = tmp_path / "video"
    video.mkdir()
    dest = video / "MiniMax_H3_UltimateUpscale_00001_.mp4"
    dest.write_bytes(b"mp4")
    monkeypatch.setenv("FLUX3_COMFY_ROOT", str(tmp_path.parent / "unused"))
    monkeypatch.setattr("flux3.comfy_client._comfy_output_dir", lambda: tmp_path)
    path = _output_file(
        {
            "outputs": {
                "155": {
                    "images": [
                        {
                            "filename": "MiniMax_H3_Original_00001_.mp4",
                            "subfolder": "video",
                            "type": "output",
                        }
                    ]
                },
                "92": {
                    "images": [
                        {
                            "filename": dest.name,
                            "subfolder": "video",
                            "type": "output",
                        }
                    ]
                },
            }
        }
    )
    assert path == dest
