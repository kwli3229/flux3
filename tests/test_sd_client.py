import base64
import json
from io import BytesIO

from unittest.mock import patch

import httpx
from PIL import Image

from flux3.lora import LoraSpec
from flux3.sd_client import SdClient
from flux3.stack import load_stack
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
        stack=load_stack("flux-3-klein"),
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
    assert "lora" not in body or body["lora"] in (None, [])


def test_qwen_sends_euler_turbo_sigmas():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "jobq", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "jobq", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("qwen-image-21-turbo-uncensored"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    client.generate(
        prompt="a mug",
        width=1024,
        height=1024,
        seed=1,
        steps=8,
        images=None,
    )
    body = posts[0]
    assert body["sample_params"]["sample_method"] == "euler"
    assert body["sample_params"]["sample_steps"] == 8
    assert "negative_prompt" not in body or body["negative_prompt"] in (None, "")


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
        stack=load_stack("flux-3-klein"),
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


def test_klein_generate_omits_structured_lora_and_sdxl_fields():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job1", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job1", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("flux-3-klein"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    client.generate(
        prompt="a fox",
        width=1024,
        height=1024,
        seed=4,
        steps=16,
        images=None,
        loras=(LoraSpec("film", 0.6),),
        negative_prompt="blurry",
        strength=0.4,
    )
    body = posts[0]
    assert body["prompt"] == "a fox"
    assert body["sample_params"]["sample_method"] == "euler"
    assert body["sample_params"]["guidance"]["txt_cfg"] == 1.0
    assert "lora" not in body
    assert "clip_skip" not in body
    assert "negative_prompt" not in body
    assert "init_image" not in body
    assert "strength" not in body


def test_sdxl_generate_sends_lcm_structured_lora_and_negative(tmp_path, monkeypatch):
    (tmp_path / "film.safetensors").write_bytes(b"x")
    monkeypatch.setenv("FLUX3_LORA_DIR", str(tmp_path))
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job1", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job1", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    client = SdClient(
        "http://127.0.0.1:9",
        stack=stack,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    client.generate(
        prompt="a fox",
        width=1024,
        height=1024,
        seed=4,
        steps=8,
        images=None,
        loras=(LoraSpec("film", 0.6),),
        negative_prompt=None,
        strength=None,
    )
    body = posts[0]
    assert body["prompt"] == "a fox"
    assert body["negative_prompt"] == stack.sd.negative_prompt
    assert body["clip_skip"] == 2
    assert body["sample_params"]["sample_method"] == "lcm"
    assert body["sample_params"]["sample_steps"] == 8
    assert body["sample_params"]["guidance"]["txt_cfg"] == 1.5
    assert "ref_images" not in body or body["ref_images"] in (None, [])
    assert body["lora"][0]["path"] == "dmd2_sdxl_4step_lora_fp16.safetensors"
    assert body["lora"][0]["multiplier"] == 0.7
    assert body["lora"][1]["path"] == "film.safetensors"
    assert body["lora"][1]["multiplier"] == 0.6


def test_sdxl_edit_sends_init_image_and_strength():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    client = SdClient(
        "http://127.0.0.1:9",
        stack=stack,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    client.generate(
        prompt="edit",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
        loras=(),
        negative_prompt="blurry",
        strength=0.4,
    )
    body = posts[0]
    assert "ref_images" not in body or body["ref_images"] in (None, [])
    assert body["init_image"]
    assert body["strength"] == 0.4
    assert body["negative_prompt"] == "blurry"


def test_sdxl_edit_uses_stack_default_strength():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    stack = load_stack("cyberrealistic-xl-v10-dmd2")
    client = SdClient(
        "http://127.0.0.1:9",
        stack=stack,
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    client.generate(
        prompt="edit",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
        loras=(),
        negative_prompt=None,
        strength=None,
    )
    assert posts[0]["strength"] == 0.3


def test_mask_sends_init_image_for_klein_and_keeps_ref_images():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("flux-3-klein"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    extra = Image.new("RGB", (32, 32), (1, 2, 3))
    mask = Image.new("RGB", (64, 48), (255, 255, 255))
    client.generate(
        prompt="edit caption",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img, extra],
        mask=mask,
        inpainting_mask_invert=True,
    )
    body = posts[0]
    assert body["init_image"]
    assert "mask" not in body
    assert "inpainting_mask_invert" not in body
    assert body["mask_image"]
    raw = body["mask_image"]
    if "," in raw:
        raw = raw.split(",", 1)[1]
    decoded = Image.open(BytesIO(base64.b64decode(raw)))
    assert decoded.mode == "L"
    assert decoded.getpixel((0, 0)) == 0
    assert body["strength"] == 1.0
    assert len(body["ref_images"]) == 2


def test_sdxl_mask_keeps_init_image_and_omits_ref_images():
    posts = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "job2", "status": "queued"})
        return httpx.Response(
            200,
            json={"id": "job2", "status": "completed", "result": {"images": [{"b64_json": PNG_B64}]}},
        )

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("cyberrealistic-xl-v10-dmd2"),
        http=httpx.Client(transport=httpx.MockTransport(handler)),
        poll_s=0.01,
    )
    img = Image.new("RGB", (64, 48), (9, 8, 7))
    mask = Image.new("RGB", (64, 48), (255, 255, 255))
    client.generate(
        prompt="edit",
        width=None,
        height=None,
        seed=None,
        steps=8,
        images=[img],
        mask=mask,
        inpainting_mask_invert=False,
        strength=0.4,
    )
    body = posts[0]
    assert body["init_image"]
    assert "mask" not in body
    assert "inpainting_mask_invert" not in body
    assert body["mask_image"]
    raw = body["mask_image"]
    if "," in raw:
        raw = raw.split(",", 1)[1]
    decoded = Image.open(BytesIO(base64.b64decode(raw)))
    assert decoded.mode == "L"
    assert decoded.getpixel((0, 0)) == 255
    assert body["strength"] == 0.4
    assert "ref_images" not in body or body["ref_images"] in (None, [])


def test_video_posts_vid_gen_hires_and_polls():
    posts = []
    webm = b"webm-fixture"
    b64 = base64.b64encode(webm).decode("ascii")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/sdcpp/v1/vid_gen"):
            posts.append(json.loads(request.content))
            return httpx.Response(200, json={"id": "vjob", "status": "queued"})
        if request.method == "GET" and "/sdcpp/v1/jobs/vjob" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "id": "vjob",
                    "status": "completed",
                    "result": {
                        "output_format": "avi",
                        "fps": 24,
                        "frame_count": 226,
                        "b64_json": b64,
                    },
                },
            )
        return httpx.Response(404)

    client = SdClient(
        "http://127.0.0.1:9",
        stack=load_stack("hyperflow-h3-flash-fl2va"),
        http=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://127.0.0.1:9"),
        poll_s=0.01,
    )
    with (
        patch("flux3.sd_client.avi_to_mp4", return_value=b"mp4-fixture") as conv,
        patch("flux3.sd_client.mp4_first_frame_jpeg", return_value=b"poster-jpeg") as poster,
    ):
        blob, poster_bytes, fps, frames = client.video(
            prompt="a fox trots through snow",
            width=864,
            height=480,
            seed=None,
            steps=4,
            frames=226,
        )
    assert blob == b"mp4-fixture"
    assert poster_bytes == b"poster-jpeg"
    conv.assert_called_once_with(webm)
    poster.assert_called_once_with(b"mp4-fixture")
    assert fps == 24
    assert frames == 226
    body = posts[0]
    assert body["prompt"] == "a fox trots through snow"
    assert body["width"] == 864
    assert body["height"] == 480
    assert body["video_frames"] == 226
    assert body["fps"] == 24
    assert body["output_format"] == "avi"
    assert "seed" not in body
    assert body["sample_params"]["sample_steps"] == 4
    assert body["sample_params"]["sample_method"] == "euler"
    assert body["sample_params"]["custom_sigmas"] == [
        1.0, 0.962575853, 0.755781889, 0.312497854, 0.0,
    ]
    assert body["hires"]["enabled"] is True
    assert body["hires"]["upscaler"] == "h3-latent-upscaler-3d"
    assert body["hires"]["target_width"] == 1312
    assert body["hires"]["target_height"] == 736
    assert body["hires"]["steps"] == 4
    assert body["hires"]["custom_sigmas"] == body["sample_params"]["custom_sigmas"]
    assert "init_image" not in body
    assert "ref_images" not in body
