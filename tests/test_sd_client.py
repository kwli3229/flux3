import base64
import json
from io import BytesIO

import httpx
from PIL import Image

from flux3.sd_client import SdClient
from tests.fake_engine import tiny_png_bytes

PNG_B64 = base64.b64encode(tiny_png_bytes()).decode("ascii")


def test_generate_posts_img_gen_and_polls():
    posts = []
    gets = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/sdcpp/v1/img_gen"):
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job1", "status": "queued"})
        if request.method == "GET" and "/sdcpp/v1/jobs/job1" in str(request.url):
            gets.append(True)
            return httpx.Response(
                200,
                json={
                    "id": "job1",
                    "status": "completed",
                    "result": {
                        "output_format": "png",
                        "images": [{"index": 0, "b64_json": PNG_B64}],
                    },
                },
            )
        return httpx.Response(404)

    client = SdClient(
        "http://127.0.0.1:9",
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:9"),
        poll_s=0.01,
    )
    png = client.generate(
        prompt="caption",
        width=1024,
        height=1024,
        seed=4,
        steps=16,
        images=None,
    )
    assert png == tiny_png_bytes()
    body = posts[0]
    assert body["prompt"] == "caption"
    assert body["width"] == 1024
    assert body["height"] == 1024
    assert body["seed"] == 4
    assert body["sample_params"]["sample_method"] == "euler"
    assert body["sample_params"]["sample_steps"] == 16
    assert body["sample_params"]["guidance"]["txt_cfg"] == 1.0
    assert "ref_images" not in body or body["ref_images"] in (None, [])
    assert gets


def test_edit_sends_ref_images_and_omits_size():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={
                "id": "job2",
                "status": "completed",
                "result": {"images": [{"b64_json": PNG_B64}]},
            },
        )

    client = SdClient(
        "http://127.0.0.1:9",
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    client.generate(
        prompt="edit caption",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
    )
    body = posts[0]
    assert "width" not in body
    assert "height" not in body
    assert "seed" not in body
    assert len(body["ref_images"]) == 1
    raw = body["ref_images"][0]
    if "," in raw:
        raw = raw.split(",", 1)[1]
    Image.open(BytesIO(base64.b64decode(raw)))
