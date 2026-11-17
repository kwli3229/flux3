from pathlib import Path
from unittest.mock import patch

import httpx

from flux3.comfy_client import ComfyClient, load_workflow, patch_workflow, _output_file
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
    )
    node = graph["131"]["inputs"]
    assert node["prompt"] == "a fox"
    assert node["width"] == 640
    assert node["height"] == 352
    assert graph["127"]["inputs"]["unet_name"].endswith("activation_learned_HQ.safetensors")
    assert graph["129"]["inputs"]["noise_seed"] == 7
    assert abs(graph["133"]["inputs"]["value"] - 56 / 24) < 1e-3
    assert graph["124"]["inputs"]["steps"] == 8
    assert graph["167"]["inputs"]["steps"] == 6
    assert graph["164"]["inputs"]["width"] == 1280
    assert graph["164"]["inputs"]["height"] == 704
    assert graph["160"]["inputs"]["width"] == 1280
    assert graph["160"]["inputs"]["height"] == 704
    assert graph["173"]["inputs"]["model"] == ["127", 0]
    assert graph["128"]["inputs"]["clip_name"] == "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    assert graph["160"]["inputs"]["offload_model"] is True
    assert graph["162"]["inputs"]["tile_size_mode"] == "specific_size"
    assert graph["162"]["inputs"]["upscale_width"] == 1280
    assert graph["162"]["inputs"]["upscale_height"] == 704


def test_patch_workflow_doubles_stage2_to_1080p_pair():
    path = Path(__file__).resolve().parents[1] / "stacks" / "10eros-max-turbo-beta7.json"
    graph = patch_workflow(
        load_workflow(path),
        prompt="a fox",
        width=960,
        height=544,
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


def test_comfy_client_posts_prompt_and_reads_history(tmp_path):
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
        mp4, poster, fps, frames = client.video(
            "fox", width=640, height=352, seed=None, steps=8, frames=56
        )
    assert mp4 == video.read_bytes()
    assert poster == b"jpeg"
    assert fps == 24
    assert frames == 56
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
