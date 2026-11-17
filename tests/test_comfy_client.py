from pathlib import Path
from unittest.mock import patch

import httpx

from flux3.comfy_client import ComfyClient, load_workflow, patch_workflow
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
    assert graph["1"]["inputs"]["text"] == "a fox"
    assert graph["3"]["inputs"]["width"] == 640
    assert graph["3"]["inputs"]["height"] == 352
    assert graph["3"]["inputs"]["frames"] == 56
    assert graph["4"]["inputs"]["steps"] == 8
    assert graph["4"]["inputs"]["seed"] == 7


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
